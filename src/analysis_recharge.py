"""Does visit duration level off with the time since the previous visit (flower recharge)?

Models I5-I7 (manuscript Table 1, Results "Visit duration does not level off", Figure 2).
All keep the data, covariates and random intercepts of Model I2 and change only the
interval term (D = previous interval, s):
    I2  b * log(D)                       log-linear
    I5  interval deciles                 shape without a functional form
    I6  b * (1 - exp(-D / tau))          exponential recharge, time constant tau
    I7  b * D / (D + K)                  hyperbolic (Michaelis-Menten), half-saturation K
    linear  b * D                        no saturation (the limit tau -> infinity), reference
tau and K are profiled over a grid. All models are fitted by ML so that log-likelihoods
and AIC are comparable; the 95% profile-likelihood CI of tau / K are the grid values
within 1.92 log-likelihood units of the maximum.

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

GRID_S = np.geomspace(5, 30000, 61)          # candidate tau / K values, s
SATURATING = {"I6": ("tau", lambda D, s: 1 - np.exp(-D / s)),
              "I7": ("K", lambda D, s: D / (D + s))}


def fit_ml(rhs, d):
    """Model I2 random effects (observation / flower / bout), fitted by ML."""
    with warnings.catch_warnings():       # 120+ fits: keep convergence chatter off the screen
        warnings.simplefilter("ignore")
        return smf.mixedlm(f"log_dur ~ {rhs}", d, groups=d["observation"], re_formula="1",
                           vc_formula={"flower": "0 + C(flower_ID)", "visit": "0 + C(visit_ID)"}
                           ).fit(reml=False, method=["lbfgs", "powell"])


def profile(d):
    """Fit I6 and I7 for every grid value of tau / K."""
    rows = []
    for name, (sym, g) in SATURATING.items():
        for s in GRID_S:
            m = fit_ml(f"g + {ia.COV}", d.assign(g=g(d["previous interval"], s)))
            lo, hi = m.conf_int().loc["g"]
            rows.append({"model": name, "parameter": sym, "value_s": s, "llf": m.llf,
                         "beta": m.params["g"], "beta_lo": lo, "beta_hi": hi, "p": m.pvalues["g"]})
    return pd.DataFrame(rows)


def best_and_ci(q):
    """Maximum-likelihood grid value and its 95% profile CI (NaN / inf: open at the grid end)."""
    best = q.loc[q.llf.idxmax()]
    inside = q[q.llf >= best.llf - 1.92].value_s
    lo = inside.min() if inside.min() > GRID_S[0] else np.nan
    hi = inside.max() if inside.max() < GRID_S[-1] else np.inf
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
    summary = {}
    for name, (sym, _) in SATURATING.items():
        best, lo, hi = best_and_ci(prof[prof.model == name])
        summary[name] = (sym, best, lo, hi)
        comp.append({"model": f"{name} {'exponential' if name == 'I6' else 'hyperbolic'}",
                     "llf": best.llf, "extra_par": 2, sym + "_s": best.value_s,
                     sym + "_lo_s": lo, sym + "_hi_s": hi})
    comp = pd.DataFrame(comp)
    comp["AIC"] = -2 * comp.llf + 2 * comp.extra_par      # relative to the null model's parameters
    comp["dAIC"] = comp.AIC - comp.AIC.min()

    print("\nModel comparison (ML; AIC counts only the parameters added to the null model)")
    print(comp[["model", "llf", "extra_par", "AIC", "dAIC"]].round(2).to_string(index=False))
    for name, (sym, best, lo, hi) in summary.items():
        print(f"{name}: {sym} = {best.value_s:.0f} s ({best.value_s / 60:.1f} min), 95% profile CI "
              f"{lo:.0f} – {hi:.0f} s; full recharge vs D -> 0: {pct_unit(best.beta):+.1f}% "
              f"[{pct_unit(best.beta_lo):+.1f}, {pct_unit(best.beta_hi):+.1f}], p = {best.p:.2g}")
    sym, best, lo, hi = summary["I6"]
    print(f"I6: half of the maximum effect after tau ln 2 = {best.value_s * np.log(2) / 60:.1f} min "
          f"(lower bound {lo * np.log(2) / 60:.1f} min)")
    print("\nModel I5, adjusted interval deciles vs decile 1:")
    for r in dec.itertuples():
        print(f"  {r.decile:2d}  {r.from_s:6.0f} – {r.to_s:5.0f} s  {r.pct:+6.1f}% "
              f"[{r.pct_lo:+.1f}, {r.pct_hi:+.1f}]" + ("" if np.isnan(r.p) else f"  p = {r.p:.2g}"))

    comp.to_csv(outdir / "recharge_model_comparison.csv", index=False)
    prof.to_csv(outdir / "recharge_profile.csv", index=False)
    dec.to_csv(outdir / "figure2_interval_deciles.csv", index=False)
    plot(d, dec, prof, fits["I2 log-linear"][0], best, outdir / "figure2_recharge.png")
    return comp


def plot(d, dec, prof, m2, best, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5), facecolor=SURF)
    for ax in (a1, a2):
        style(ax)
        ax.grid(color=GRID, lw=0.8, zorder=0)

    # A: decile effects with the fitted curves, all relative to the median of the shortest decile
    x0 = dec.median_s.iloc[0]
    a1.errorbar(dec.median_s, dec.pct, yerr=[dec.pct - dec.pct_lo, dec.pct_hi - dec.pct],
                fmt="o", color=INK, ms=6, capsize=3, zorder=4, label="interval deciles (model I5)")
    xs = np.geomspace(d["previous interval"].min(), d["previous interval"].max(), 300)
    b = m2.params["log_int"]
    a1.plot(xs, 100 * (np.exp(b * np.log(xs / x0)) - 1), color=MUTED, lw=1.5, ls="--",
            label="log-linear (model I2)")
    g = SATURATING["I6"][1]
    a1.plot(xs, 100 * (np.exp(best.beta * (g(xs, best.value_s) - g(x0, best.value_s))) - 1),
            color=BLUE, lw=2, label=f"exponential recharge (model I6), τ = {best.value_s / 60:.0f} min")
    a1.set_xscale("log")
    a1.set_xlabel("Previous interval (s)", color=INK)
    a1.set_ylabel("Change in duration vs shortest decile (%)", color=INK)
    a1.legend(frameon=False, fontsize=9)
    a1.set_title("A", color=INK, loc="left", fontsize=13, fontweight="bold")

    # B: profile likelihoods of tau and K
    for name, col, lab in (("I6", BLUE, "exponential, model I6 (τ)"), ("I7", MUTED, "hyperbolic, model I7 (K)")):
        q = prof[prof.model == name]
        a2.plot(q.value_s, q.llf - q.llf.max(), color=col, lw=2, label=lab)
    a2.axhline(-1.92, color=MUTED, lw=1, ls=":")
    a2.text(GRID_S[0], -1.8, "95% CI", color=MUTED, fontsize=9)
    a2.set_xscale("log")
    a2.set_ylim(-10, 0.5)
    a2.set_xlabel("Time constant τ / half-saturation K (s)", color=INK)
    a2.set_ylabel("Profile log-likelihood (relative to maximum)", color=INK)
    a2.legend(frameon=False, fontsize=9)
    a2.set_title("B", color=INK, loc="left", fontsize=13, fontweight="bold")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"-> {path}")


if __name__ == "__main__":
    args, df = parse_args(__doc__)
    analyse(df, args.outdir)
