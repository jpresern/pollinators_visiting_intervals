# Changelog

All notable changes to this repository are listed here. Versions follow semantic versioning.

## [1.3.0] - 2026-12-05

### Changed
- Fig. 1 and Fig. 2 are drawn in the journal format (174 mm wide, Arial 8 pt, no titles, panels a and b,
  symbols and line styles that do not rely on colour, no transparency) and saved as `.png` (300 dpi,
  for the manuscript file) and `.eps` (vector, for upload).
- Fig. 1 is renamed from `honeybee_interval_analysis.png` to `figure1_interval.png` / `.eps`.
- Shared figure helpers (`JOURNAL_RC`, `panel_label`, `save_figure`) are in `analysis_durations.py`.
- All numerical outputs are unchanged.

## [1.2.0] - 2026-12-05

### Changed
- Model I7 is now a Boltzmann (sigmoid) recharge, 1 / (1 + exp(−(Δ − Δ₀)/w)), which allows a lag
  before the flower refills, instead of the hyperbolic Δ/(Δ + K). The midpoint Δ₀ and width w are
  profiled on a two-dimensional grid; the profile of Δ₀ replaces that of K in Fig. 2b.
- `recharge_model_comparison.csv` and `recharge_profile.csv` have the I7 columns `D0_*` and `width_s`
  instead of `K_*`; `figure2_recharge.png` panels are labelled a and b.
- Table and figure numbers in the README and `run_all.py` follow the manuscript (Table I-V, Fig. 1-2).
- All other outputs are unchanged.

## [1.1.0] - 2026-12-03

### Added
- `analysis_recharge.py`: does visit duration level off with the time since the previous visit?
  Models I5 (interval deciles), I6 (exponential recharge, time constant τ) and I7 (hyperbolic,
  half-saturation K), with the data, covariates and random effects of Model I2, fitted by ML and
  compared by AIC; τ and K estimated by profile likelihood; a model linear in the interval as a
  no-saturation reference. Writes Figure 2 (`figure2_recharge.png`), `figure2_interval_deciles.csv`,
  `recharge_model_comparison.csv` and `recharge_profile.csv`.
- PyCharm run configuration *analysis_recharge*.

### Changed
- `run_all.py` also runs the recharge analysis; its output is appended to `results_summary.txt`.
  All other outputs are unchanged.

## [1.0.1] - 2026-11-09

### Changed
- Analysis scripts simplified: shared command-line handling, plot styling and percentage
  conversions in one place (`analysis_durations.py`); model formulas defined once under their
  manuscript names (D1-D3, I1-I4); models returned under those names.
- All outputs in `results/` and all printed output are byte-for-byte identical to 1.0.0.

## [1.0.0] - 2026-11-09

First release, supporting the manuscript submission.

- `data/apple_flower_visits.xlsx`: scored honeybee and wild-pollinator visits to apple flowers
  (1,597 records, 2017-2018) with weather and visit-bout variables.
- `analysis_durations.py`: Models D1-D3, Spearman correlation and within-bout permutation test.
- `analysis_intervals.py`: Models I1-I4 with random intercepts for observation, flower and bout; Figure 1.
- `run_all.py`: writes Tables 2-5 and the Figure 1 effects to `results/`.
- `diagnostics.py`: normality checks of residuals and random effects.
- PyCharm run configurations for all four scripts (`.idea/runConfigurations/`).
- Licences: MIT for the code (`LICENSE`), CC BY 4.0 for the data (`data/LICENSE.md`).
- Results verified to match the manuscript with pandas 3.1.1, numpy 2.5.4, scipy 1.18.1 and
  statsmodels 0.15.0, and with the versions reported in the manuscript
  (pandas 2.3.3, numpy 2.4.2, scipy 1.17.0, statsmodels 0.14.6).
