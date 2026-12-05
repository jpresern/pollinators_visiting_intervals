# Honey bee visit duration on apple flowers: data and code

Data and analysis code for the manuscript *Video-recorded visit durations suggest that honey bees revisit apple flowers before they refill*
(Prešern J., Bevk D.; [journal, year, DOI to be added]).

Flower visits by honeybees and wild pollinators were video-recorded in an apple orchard
(Agricultural Institute of Slovenia, Lukovica; 2017 and 2018) and scored in BORIS.
The code tests whether the duration of a honeybee visit depends on the duration of the
preceding visit and on the time since the preceding visit (inter-visit interval),
using linear mixed models, and whether the duration levels off with the interval, as expected
if flowers refill between visits (recharge models with a profiled time constant).

## Contents

```
data/
  apple_flower_visits.xlsx          scored flower visits with weather and visit-bout variables
  LICENSE.md                        data licence (CC BY 4.0)
src/
  analysis_durations.py             previous duration -> current duration (Models D1-D3, Table III)
  analysis_intervals.py             previous interval -> current duration (Models I1-I4, Tables IV-V, Fig. 1)
  analysis_recharge.py              does duration level off with the interval? (Models I5-I7, Fig. 2)
  run_all.py                        reproduces all tables and figures in one run
  diagnostics.py                    normality checks of residuals and random effects (Q-Q plots)
results/                            output of run_all.py and diagnostics.py (regenerated on every run)
requirements.txt                    Python packages, versions used to verify the results
CHANGELOG.md                        version history
LICENSE                             code licence (MIT)
```

## Reproducing the results

Tested with Python 3.14.2.

```bash
pip install -r requirements.txt
python src/run_all.py
python src/diagnostics.py
```

The scripts can be started from any folder; all paths are relative to the repository folder.
Each script also accepts `--data`, `--sheet` and `--outdir` (see `--help`).

In PyCharm, open the repository folder and pick one of the shared run configurations
(`.idea/runConfigurations/`): *run_all*, *diagnostics*, *analysis_durations*, *analysis_intervals*
or *analysis_recharge*.
They use the project interpreter, which needs the packages in `requirements.txt`.

| Manuscript item | Produced by | Output file |
|---|---|---|
| Table II, records and bouts per taxon | `run_all.py` | `results/table2_pollinators.csv` |
| Table III, previous duration (D1-D3, Spearman, permutation test) | `run_all.py` | `results/table3_previous_duration.csv` |
| Table IV, previous interval (I1, I2, I4) | `run_all.py` | `results/table4_previous_interval.csv` |
| Table V, variance components | `run_all.py` | `results/table5_variance_components.csv` |
| Fig. 1, duration vs interval and effects in Model I3 | `run_all.py` | `results/figure1_model_I3_effects.csv`, `results/figure1_interval.png`, `.eps` |
| Table I models I5-I7, Results "Visit duration does not level off" | `run_all.py` | `results/recharge_model_comparison.csv` |
| Fig. 2a, adjusted interval deciles (I5) with fitted curves | `run_all.py` | `results/figure2_interval_deciles.csv`, `results/figure2_recharge.png`, `.eps` |
| Fig. 2b, profile likelihoods of τ (I6) and of the midpoint Δ₀ (I7) | `run_all.py` | `results/recharge_profile.csv`, `results/figure2_recharge.png`, `.eps` |
| Q-Q check (Methods), limitations (Discussion) | `diagnostics.py` | `results/model_diagnostics.png` |
| All numbers quoted in the text | `run_all.py` | `results/results_summary.txt` |

Fig. 1 and Fig. 2 are written in the journal format (174 mm wide, Arial 8 pt, no titles, panels a and b):
the `.png` (300 dpi) is for the manuscript file and the `.eps` (vector) for upload.

In the `.csv` files, `beta` is the model coefficient with its 95% Wald interval (`beta_lo`, `beta_hi`),
and `pct` is the corresponding percentage change in visit duration (`pct_lo`, `pct_hi`):
per doubling for log-transformed predictors, 100 × (2^β − 1); per 1 SD or sun vs shade for the others, 100 × (e^β − 1).

Models I5-I7 keep the data, covariates and random effects of Model I2 and are fitted by maximum
likelihood, so that log-likelihoods (`llf`) and AIC are comparable. The recharge time constant τ
(I6, 1 − exp(−Δ/τ)) is profiled over 61 values from 5 s to 30,000 s. Model I7 is a Boltzmann (sigmoid)
recharge, 1 / (1 + exp(−(Δ − Δ₀)/w)), which allows a lag before the flower refills; its midpoint Δ₀
(41 values, 10 s to 30,000 s) and width w (36 values, 5 s to 10⁶ s; a very wide sigmoid is linear in Δ)
are profiled on a two-dimensional grid. The 95% profile-likelihood intervals (`*_lo_s`, `*_hi_s`) are
the values within 1.92 log-likelihood units of the maximum (for Δ₀, maximised over w); an empty value
or `inf` means the interval is open at that end of the grid. In `recharge_profile.csv`, `value_s` is τ
or Δ₀ and `width_s` is w.

## Data

`data/apple_flower_visits.xlsx` (sheet `apple`) has one row per scored visit (record).

The file is the output of the preprocessing pipeline: BORIS project → paired arrival/departure
events → visit duration → weather interpolated to the visit time → visit bouts and neighbour variables.
Records shorter than one video frame (0.04 s at 25 frames s⁻¹) were excluded at the last step
(five records); each excluded record ended its bout. No other records are excluded.

| Column | Unit | Description |
|---|---|---|
| `timestamp` | s | time of the departure (STOP) event from the start of the video |
| `subject` | | visitor taxon: honeybee, bumblebee type 1-4, solitary bee, hoverfly, fly, bee-fly |
| `observed`, `flower` | | filmed flower within the observation (flower1 ... flower6); identical columns |
| `observation` | | recording session (continuous video acquisition) |
| `date_time`, `date`, `time` | local time | real time of the departure event |
| `sunshade` | | flower in direct sun (`sun`) or shade (`shade`) at the time of the visit |
| `flag` | | always `STOP`: each row is a completed visit |
| `duration` | s | time the visitor spent on the flower |
| `Temp` | °C | air temperature, interpolated from the 30-min weather records |
| `solar` | W m⁻² | global solar radiation, interpolated |
| `wind` | m s⁻¹ | wind speed, interpolated |
| `visit_ID` | | visit bout: successive visits of the same taxon to the same flower, `<observation>_<flower>_<n>` |
| `duration_n-1`, `duration_n+1` | s | duration of the preceding and following visit in the same bout |
| `previous interval` | s | start of this visit minus end of the preceding visit in the same bout |
| `next interval` | s | start of the following visit minus end of this visit in the same bout |
| `pollinated_plant` | | always `apple` |

Neighbour variables are empty (NaN) for the first and last visit of a bout. Nine records lack a
solar radiation value and eight a wind value; they are omitted from models using these covariates.

A visit bout may include more than one individual; bees were not marked.

## Licence

- **Code** (`src/`): MIT licence, see [`LICENSE`](LICENSE).
- **Data** (`data/`): Creative Commons Attribution 4.0 International (CC BY 4.0), see [`data/LICENSE.md`](data/LICENSE.md).

## Citation

If you use these data or code, please cite the article above and the archived data and code:

Prešern J., Bevk D. Honey bee visit duration on apple flowers: data and code. Zenodo. https://doi.org/10.5281/zenodo.24112864

This concept DOI always resolves to the latest version; each release also has its own version DOI (listed on the Zenodo record).
