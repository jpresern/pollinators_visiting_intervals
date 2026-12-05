"""Does visit duration level off with the time since the previous visit (flower recharge)?

Models I5-I7 (manuscript Table I, Results "Visit duration does not level off", Fig. 2).
All keep the data, covariates and random intercepts of Model I2 and change only the
interval term (D = previous interval, s):
    I2  b * log(D)                            log-linear
    I5  interval deciles                      shape without a functional form
    I6  b * (1 - exp(-D / tau))               exponential recharge, time constant tau
    I7  b / (1 + exp(-(D - D0) / w))          Boltzmann (sigmoid) recharge: a lag before refilling,
                                              midpoint D0, width w
    linear  b * D                             no saturation (the limit tau -> infinity), reference
tau is profiled over a 1-D grid, D0 and w over a 2-D grid. All models are fitted by ML so that
log-likelihoods and AIC are comparable; the 95% profile-likelihood CI of tau / D0 are the grid
values within 1.92 log-likelihood units of the maximum (for D0, maximised over w).

Usage: python src/analysis_recharge.py [--data XLSX] [--sheet apple] [--outdir results]
"""

__author__ = "jpresern"

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
import matplotlib.pyplot as plt

import analysis_intervals as ia
from analysis_durations import INK, MUTED, GRID, SURF, BLUE, parse_args, pct_unit, style

matplotlib.use("Agg")

GRID_TAU = np.geomspace(5, 30000, 61)        # tau, s
GRID_D0 = np.geomspace(10, 30000, 41)        # Boltzmann midpoint, s
GRID_W = np.geomspace(5, 1e6, 36)            # Boltzmann width, s (large w -> linear in D)


def exponential(D, tau):
    return 1 - np.exp(-D / tau)


def boltzmann(D, d0, w):
    return 1 / (1 + np.exp(-np.clip((D - d0) / w, -50, 50)))


def fit_ml(rhs, d):
    """Model I2 random effects (observation / flower / bout), fitted by ML."""
    with warnings.catch_warnings():       # 1,500+ fits: keep convergence chatter off the screen
        warnings.simplefilter("ignore")
        return smf.mixedlm(f"log_dur ~ {rhs}", d, groups=d["observation"], re_formula="1",
                           vc_formula={"flower": "0 + C(flower_ID)", "visit": "0 + C(visit_ID)"}
                           ).fit(reml=False, method=["lbfgs", "powell"])


def profile(d):
    """Fit I6 for every tau and I7 for every (D0, w) on the grids."""
    D = d["previous interval"]
    jobs = [("I6", "tau", t, np.nan, exponential(D, t)) for t in GRID_TAU]
    jobs += [("I7", "D0", d0, w, boltzmann(D, d0, w)) for d0 in GRID_D0 for w in GRID_W]
    rows = []
    for name, sym, v, w, g in jobs:
        m = fit_ml(f"g + {ia.COV}", d.assign(g=g))
        lo, hi = m.conf_int().loc["g"]
        rows.append({"model": name, "parameter": sym, "value_s": v, "width_s": w, "llf": m.llf,
                     "beta": m.params["g"], "beta_lo": lo, "beta_hi": hi, "p": m.pvalues["g"]})
    return pd.DataFrame(rows)


def profile_curve(q):
    """Profile log-likelihood over value_s (for I7 maximised over the width)."""
    return q.loc[q.groupby("value_s").llf.idxmax()].sort_values("value_s")


def best_and_ci(q, grid):
    """Maximum-likelihood grid value and its 95% profile CI (NaN / inf: open at the grid end)."""
    best = q.loc[q.llf.idxmax()]
    inside = profile_curve(q).pipe(lambda c: c[c.llf >= best.llf - 1.92]).value_s
    lo = inside.min() if inside.min() > grid[0] else np.nan
    hi = inside.max() if inside.max() < grid[-1] else np.inf
    return best, lo, hi


def deciles(d):
    """Model I5: adjusted effect of each interval decile vs the shortest one."""
    dd = d.assign(dec=pd.qcut(d["previous interval"], 10, labels=False))
    m = fit_ml(f"C(dec) + {ia.COV}", dd)
    edges = pd.qcut(d["previous interval"], 10, retbins=True)[1]
    ci = m.conf_int()
    t = [f"C(dec)[T.{i}]" for i in range(1, 10)]
    return m, pd.DataFrame({
        "decile": range(1, 11), "from_s": edges[:-1], "to_s": edges[1:],
        "median_s": dd.groupby("dec")["previous interval"].median().to_numpy(),
        "pct": [0.0] + [pct_unit(m.params[x]) for x in t],
        "pct_lo": [0.0] + [pct_unit(ci.loc[x, 0]) for x in t],
        "pct_hi": [0.0] + [pct_unit(ci.loc[x, 1]) for x in t],
        "p": [np.nan] + [m.pvalues[x] for x in t]})


def analyse(df, outdir, subject="honeybee"):
    """Prints the results, writes the csv files and Figure 2; returns the comparison table."""
    d = ia.prepare(df, subject)
    iv = d["previous interval"]
    print(f"{subject}: {len(d)} records, {d.visit_ID.nunique()} bouts | previous interval median "
          f"{iv.median():.0f} s, max {iv.max():.0f} s | > 30 min: {(iv > 1800).sum()}, "
          f"> 1 h: {(iv > 3600).sum()}, > 2 h: {(iv > 7200).sum()}")

    fits = {"null": (fit_ml(ia.COV, d), 0),
            "I2 log-linear": (fit_ml(f"log_int + {ia.COV}", d), 1),
            "linear in interval": (fit_ml(f"int_h + {ia.COV}", d.assign(int_h=iv / 3600)), 1)}
    m5, dec = deciles(d)
    prof = profile(d)

    comp = [{"model": k, "llf": m.llf, "extra_par": k_} for k, (m, k_) in fits.items()]
    comp.append({"model": "I5 deciles", "llf": m5.llf, "extra_par": 9})
    b6, lo6, hi6 = best_and_ci(prof[prof.model == "I6"], GRID_TAU)
    b7, lo7, hi7 = best_and_ci(prof[prof.model == "I7"], GRID_D0)
    comp.append({"model": "I6 exponential", "llf": b6.llf, "extra_par": 2,
                 "tau_s": b6.value_s, "tau_lo_s": lo6, "tau_hi_s": hi6})
    comp.append({"model": "I7 Boltzmann", "llf": b7.llf, "extra_par": 3,
                 "D0_s": b7.value_s, "D0_lo_s": lo7, "D0_hi_s": hi7, "width_s": b7.width_s})
    comp = pd.DataFrame(comp)
    comp["AIC"] = -2 * comp.llf + 2 * comp.extra_par      # relative to the null model's parameters
    comp["dAIC"] = comp.AIC - comp.AIC.min()

    print("\nModel comparison (ML; AIC counts only the parameters added to the null model)")
    print(comp[["model", "llf", "extra_par", "AIC", "dAIC"]].round(2).to_string(index=False))
    print(f"I6: tau = {b6.value_s:.0f} s ({b6.value_s / 60:.1f} min), 95% profile CI {lo6:.0f} – {hi6:.0f} s; "
          f"full recharge vs D -> 0: {pct_unit(b6.beta):+.1f}% "
          f"[{pct_unit(b6.beta_lo):+.1f}, {pct_unit(b6.beta_hi):+.1f}], p = {b6.p:.2g}")
    print(f"I6: half of the maximum effect after tau ln 2 = {b6.value_s * np.log(2) / 60:.1f} min "
          f"(lower bound {lo6 * np.log(2) / 60:.1f} min)")
    c7 = profile_curve(prof[prof.model == "I7"])
    flat = c7[c7.llf >= b7.llf - 0.5].value_s
    print(f"I7: D0 = {b7.value_s:.0f} s ({b7.value_s / 60:.1f} min), width {b7.width_s:.0f} s, 95% profile CI "
          f"of D0 {lo7:.0f} – {hi7:.0f} s; profile within 0.5 log-likelihood units of the maximum for "
          f"D0 {flat.min():.0f} – {flat.max():.0f} s; share of the maximum effect reached at the longest "
          f"interval {100 * boltzmann(iv.max(), b7.value_s, b7.width_s):.0f}%")
    print("\nModel I5, adjusted interval deciles vs decile 1:")
    for r in dec.itertuples():
        print(f"  {r.decile:2d}  {r.from_s:6.0f} – {r.to_s:5.0f} s  {r.pct:+6.1f}% "
              f"[{r.pct_lo:+.1f}, {r.pct_hi:+.1f}]" + ("" if np.isnan(r.p) else f"  p = {r.p:.2g}"))

    comp.to_csv(outdir / "recharge_model_comparison.csv", index=False)
    prof.to_csv(outdir / "recharge_profile.csv", index=False)
    dec.to_csv(outdir / "figure2_interval_deciles.csv", index=False)
    plot(d, dec, prof, fits["I2 log-linear"][0], b6, outdir / "figure2_recharge.png")
    return comp


def plot(d, dec, prof, m2, best, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5), facecolor=SURF)
    for ax in (a1, a2):
        style(ax)
        ax.grid(color=GRID, lw=0.8, zorder=0)

    # a: decile effects with the fitted curves, all relative to the median of the shortest decile
    x0 = dec.median_s.iloc[0]
    a1.errorbar(dec.median_s, dec.pct, yerr=[dec.pct - dec.pct_lo, dec.pct_hi - dec.pct],
                fmt="o", color=INK, ms=6, capsize=3, zorder=4, label="interval deciles (model I5)")
    xs = np.geomspace(d["previous interval"].min(), d["previous interval"].max(), 300)
    b = m2.params["log_int"]
    a1.plot(xs, 100 * (np.exp(b * np.log(xs / x0)) - 1), color=MUTED, lw=1.5, ls="--",
            label="log-linear (model I2)")
    a1.plot(xs, 100 * (np.exp(best.beta * (exponential(xs, best.value_s) - exponential(x0, best.value_s))) - 1),
            color=BLUE, lw=2, label=f"exponential recharge (model I6), τ = {best.value_s / 60:.0f} min")
    a1.set_xscale("log")
    a1.set_xlabel("Previous interval (s)", color=INK)
    a1.set_ylabel("Change in duration vs shortest decile (%)", color=INK)
    a1.legend(frameon=False, fontsize=9)
    a1.set_title("a", color=INK, loc="left", fontsize=13, fontweight="bold")

    # b: profile likelihoods of tau and of the Boltzmann midpoint D0
    for name, col, ls, lab in (("I6", BLUE, "-", "exponential, model I6 (τ)"),
                               ("I7", MUTED, "--", "Boltzmann, model I7 (midpoint Δ₀)")):
        q = profile_curve(prof[prof.model == name])
        a2.plot(q.value_s, q.llf - prof[prof.model == name].llf.max(), color=col, lw=2, ls=ls, label=lab)
    a2.axhline(-1.92, color=MUTED, lw=1, ls=":")
    a2.text(GRID_TAU[0], -1.8, "95% CI", color=MUTED, fontsize=9)
    a2.set_xscale("log")
    a2.set_ylim(-10, 0.5)
    a2.set_xlabel("Time constant τ / midpoint Δ₀ (s)", color=INK)
    a2.set_ylabel("Profile log-likelihood (relative to maximum)", color=INK)
    a2.legend(frameon=False, fontsize=9)
    a2.set_title("b", color=INK, loc="left", fontsize=13, fontweight="bold")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"-> {path}")


if __name__ == "__main__":
    args, df = parse_args(__doc__)
    analyse(df, args.outdir)
