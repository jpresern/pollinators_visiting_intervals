"""Does the previous interval affect the current duration within a visit bout?

Models I1-I4 (manuscript Tables IV-V) and Fig. 1 (figure1_interval.png / .eps; panel b: Model I3).
A "visit" in the code is a visit bout (visit_ID).

Usage: python src/analysis_intervals.py [--data XLSX] [--sheet apple] [--subject honeybee]
"""

__author__ = "jpresern"

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt

from analysis_durations import (MIN_PAIRS, MM, J_INK, J_GREY, J_LIGHT, J_BLUE, JOURNAL_RC, check_positive,
                                format_vc, panel_label, parse_args, pct_doubling, pct_unit, save_figure)

matplotlib.use("Agg")

COVARS = ["Temp", "solar", "wind", "hour", "rank"]
COV = "Temp_z + solar_z + wind_z + hour_z + rank_z + C(sunshade) + log_prev_dur"
QUARTILES = ["Q1 shortest", "Q2", "Q3", "Q4 longest"]

# model formulas; all with random intercepts for observation / flower / bout
I_FORMULA = {"I1": "log_dur ~ log_int",
             "I2": f"log_dur ~ log_int + {COV}",
             "I3": f"log_dur ~ log_int_within + log_int_between + {COV}",
             "I4": f"log_dur ~ C(int_bin) + {COV}"}


def prepare(df, subject):
    """Records of one taxon that have a previous record in the same bout. No records are
    excluded other than first records of a bout and, in the models, missing covariates."""
    d = df[df["subject"] == subject].copy()
    d = d.sort_values(["visit_ID", "timestamp"])
    d["rank"] = d.groupby("visit_ID").cumcount() + 1          # position in bout
    d["hour"] = d["date_time"].dt.hour + d["date_time"].dt.minute / 60
    d = d.dropna(subset=["previous interval", "duration_n-1"])
    check_positive(d, ["duration", "previous interval", "duration_n-1"])
    d["log_dur"] = np.log(d["duration"])
    d["log_int"] = np.log(d["previous interval"])
    d["log_prev_dur"] = np.log(d["duration_n-1"])
    # within-/between-bout split of the interval
    d["log_int_between"] = d.groupby("visit_ID")["log_int"].transform("mean")
    d["log_int_within"] = d["log_int"] - d["log_int_between"]
    d["flower_ID"] = d["observation"] + "_" + d["observed"]
    d = d.dropna(subset=COVARS + ["sunshade"])
    for c in COVARS:
        d[c + "_z"] = (d[c] - d[c].mean()) / d[c].std()
    return d


def fit(formula, d):
    """LMM with random intercepts for observation, flower within observation and bout within
    flower. re_formula="1" is needed: with vc_formula alone statsmodels drops the observation intercept."""
    vc = {"flower": "0 + C(flower_ID)", "visit": "0 + C(visit_ID)"}
    return smf.mixedlm(formula, d, groups=d["observation"], re_formula="1",
                       vc_formula=vc).fit(reml=True)


def effect_row(m, term, label):
    b, p = m.params[term], m.pvalues[term]
    lo, hi = m.conf_int().loc[term]
    print(f"  {label:44s} {b:7.3f} [{lo:6.3f}, {hi:6.3f}]  p = {p:.3g}"
          f"   2x longer interval -> {pct_doubling(b):+.1f}% duration")


def analyse(df, subject="honeybee", plot_path=None):
    """Prints the results; returns the data and Models I1-I4."""

    d = prepare(df, subject)
    print(f"\n=== {subject}: {len(d)} records from {d['visit_ID'].nunique()} visits, "
          f"{d['observation'].nunique()} observations ===")
    if len(d) < MIN_PAIRS:
        print(f"Too few records (< {MIN_PAIRS}) for a meaningful analysis.")
        return None

    r = stats.spearmanr(d["previous interval"], d["duration"])
    print(f"Spearman rho (no adjustment) = {r.statistic:.3f}, p = {r.pvalue:.3g}")
    print("Correlation of log(previous interval) with covariates (Spearman):")
    print("  " + ", ".join(f"{c} {stats.spearmanr(d['log_int'], d[c]).statistic:+.2f}"
                           for c in COVARS + ["log_prev_dur"]))

    d["int_bin"] = pd.qcut(d["previous interval"], 4, labels=QUARTILES)   # for I4
    m = {name: fit(formula, d) for name, formula in I_FORMULA.items()}

    print("\nEffect of log(previous interval) on log(duration)  [slope, 95% CI]")
    effect_row(m["I1"], "log_int", "unadjusted")
    effect_row(m["I2"], "log_int", "adjusted for all covariates")
    effect_row(m["I3"], "log_int_within", "adjusted, within visit (same bee)")
    effect_row(m["I3"], "log_int_between", "adjusted, between visits")

    print("\nInterval quartiles (adjusted, relative to Q1):")
    edges = pd.qcut(d["previous interval"], 4).cat.categories
    for i, lab in enumerate(QUARTILES):
        rng = f"{edges[i].left:7.1f} – {edges[i].right:7.1f} s"
        if i == 0:
            print(f"  {lab:12s} {rng}  reference")
            continue
        t = f"C(int_bin)[T.{lab}]"
        (lo, hi), p = m["I4"].conf_int().loc[t], m["I4"].pvalues[t]
        print(f"  {lab:12s} {rng}  {pct_unit(m['I4'].params[t]):+6.1f}% "
              f"[{pct_unit(lo):+.1f}, {pct_unit(hi):+.1f}]  p = {p:.3g}")

    print("\nRandom-effect variances:")
    for name, model in m.items():
        print(f"  {name}: {format_vc(model)}")

    print("\nFull adjusted model (m2) – fixed effects:")
    print(m["I3"].summary().tables[1].round(3).to_string())

    if plot_path:
        plot(d, m["I3"], subject, plot_path)
    return {"data": d, **m}


# Figure 1 terms: (term, label, interval term?)
FIGURE_TERMS = [("log_int_within", "Previous interval ×2, within bout", True),
                ("log_int_between", "Previous interval ×2, between bouts", True),
                ("C(sunshade)[T.sun]", "Sun vs shade", False),
                ("log_prev_dur", "Previous duration ×2", False),
                ("Temp_z", "Temperature +1 SD", False),
                ("solar_z", "Solar radiation +1 SD", False),
                ("wind_z", "Wind speed +1 SD", False),
                ("hour_z", "Time of day +1 SD", False),
                ("rank_z", "Position in bout +1 SD", False)]


def plot(d, m, subject, path):
    """Fig. 1: a, duration vs previous interval; b, effects in Model I3. Writes path .png and .eps."""
    with plt.rc_context(JOURNAL_RC):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(174 * MM, 72 * MM), gridspec_kw={"width_ratios": [1, 1.05]})

        # a: visits (opaque light grey, EPS has no transparency) and medians per interval bin
        rng = np.random.default_rng(0)
        a1.scatter(d["previous interval"], d["duration"] + rng.uniform(-0.0125, 0.0125, len(d)),
                   s=5, color=J_LIGHT, lw=0, zorder=3)
        bins = np.geomspace(d["previous interval"].min(), d["previous interval"].max(), 11)
        g = d.groupby(pd.cut(d["previous interval"], bins), observed=True)
        mid = np.sqrt(bins[:-1] * bins[1:])[: len(g)]
        med = g["duration"].median().to_numpy()
        keep = g.size().to_numpy() >= 10
        a1.plot(mid[keep], med[keep], color=J_INK, lw=1.2, marker="o", ms=3.5, zorder=4)
        a1.set(xscale="log", yscale="log", xlabel="Previous interval (s)", ylabel="Current duration (s)")

        # b: effects in Model I3; squares = interval terms, circles = other terms; filled = p < 0.05
        ci = m.conf_int()
        ys = np.arange(len(FIGURE_TERMS))[::-1]
        for y, (t, lab, focus) in zip(ys, FIGURE_TERMS):
            f = pct_doubling if "log_" in t else pct_unit
            b, lo, hi = f(m.params[t]), f(ci.loc[t, 0]), f(ci.loc[t, 1])
            sig = m.pvalues[t] < 0.05
            col = J_BLUE if focus else J_INK
            a2.plot([lo, hi], [y, y], color=col, lw=1, zorder=3)
            a2.plot(b, y, "s" if focus else "o", ms=4.5, color=col if sig else "white",
                    markeredgecolor=col, mew=1, zorder=4)
        a2.axvline(0, color=J_GREY, lw=0.6, ls="--", zorder=2)
        a2.set_yticks(ys, [lab for _, lab, _ in FIGURE_TERMS])
        a2.set_xlabel("Change in current duration (%) with 95% CI")

        fig.tight_layout(w_pad=2, rect=(0, 0, 1, 0.95))
        panel_label(a1, "a")
        panel_label(a2, "b")
        save_figure(fig, path)


if __name__ == "__main__":
    args, df = parse_args(__doc__, subject=True)
    name = "figure1_interval" if args.subject == "honeybee" else f"{args.subject.replace(' ', '_')}_interval"
    analyse(df, args.subject, args.outdir / f"{name}.png")
