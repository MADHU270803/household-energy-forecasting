# Probabilistic Day-Ahead Household Energy Forecasting and Anomaly Flagging

Forecast a household's electricity use for each hour of tomorrow, with an **uncertainty range**, and flag hours where actual use is unusually far outside that range.

Built on real smart-meter data (one French household, 2006-2010) with a strict, leakage-safe evaluation: time-ordered validation, honest baselines, and a test year that was used exactly once.

> **Scope:** this is a machine-learning study on a single household's historical data. It is not a production system and the results do not transfer to other homes without retraining.

## What it does

- Turns 2,075,259 minute-level readings into an hourly series, handling real missing data without inventing values.
- Builds 11 features that only use information available at **midnight** (the forecast origin).
- Trains quantile gradient-boosting models to predict the median plus 80% and 95% ranges.
- Compares against simple baselines, including the strongest one I could find.
- Flags "anomaly episodes": 2 or more consecutive hours outside the 95% range.

## Data

- **Individual Household Electric Power Consumption**, UCI Machine Learning Repository, id 235.
- Hebrail, G. & Berard, A. (2006). DOI: 10.24432/C58K54. Licence: CC BY 4.0.
- One house in Sceaux (near Paris), December 2006 to November 2010, one reading per minute.
- 25,979 minutes (about 1.25%) are missing, written as `?`. Missingness is whole-row (all sensors at once) and comes in 71 gaps, the longest about 5 days.
- After hourly aggregation: 34,589 hours, of which 438 (1.27%) are unknown.
- The raw data is **not** stored in this repo. `build_hourly.py` downloads it.

## Method

**Hourly table.** Each hour is the mean of its minutes. An hour needs at least 45 of 60 minutes, otherwise it is left unknown. Nothing is filled with zero or interpolated.

**Forecast origin.** The forecast for day D is made at 00:00 on day D, using only data up to 23:00 on day D-1.

**Features (11).** Hour and month as sin/cos, weekend flag, usage 24/48/168 hours earlier, mean of the previous day and previous week, and the last known hour.

**Splits.**

| Part | Period |
|---|---|
| Training / development | Dec 2006 to Dec 2009 |
| Walk-forward validation | four 3-month blocks of 2009, each trained only on earlier data |
| Final test | Jan to 26 Nov 2010, used once |

**Models.** Ridge, Random Forest, and HistGradientBoosting; the final model is HistGradientBoosting with quantile loss at 0.025, 0.10, 0.50, 0.90 and 0.975 (settings fixed: learning rate 0.05, 300 iterations, 31 leaves, no early stopping, seed 42).

**Baselines.** Same hour yesterday; same hour last week; mean of the same hour over the last 4 weeks; median of the same hour over the last 4 weeks.

## Results

All numbers below were produced by the scripts in this repo.

### Validation (2009, average of four blocks, MAE in kW, lower is better)

| Method | MAE |
|---|---|
| Same hour yesterday | 0.609 |
| Same hour last week | 0.566 |
| 4-week mean | 0.480 |
| 4-week median | 0.473 |
| Ridge | 0.505 |
| Random Forest | 0.459 |
| HistGradientBoosting (point forecast) | 0.455 |
| **HistGradientBoosting (median forecast)** | **0.431** |

### Final test (Jan to 26 Nov 2010)

7,918 hours in the period; 7,233 could be scored (685 had unknown values or unknown history).

| Method | MAE (kW) | RMSE (kW) | MASE |
|---|---|---|---|
| Same hour yesterday | 0.556 | 0.821 | 0.870 |
| Same hour last week | 0.577 | 0.832 | 0.902 |
| 4-week mean | 0.491 | 0.676 | 0.767 |
| 4-week median (added after seeing test results) | 0.490 | - | - |
| **Model (median forecast)** | **0.420** | **0.613** | **0.658** |

- Improvement over the 4-week median baseline: **14.2%** (95% day-block bootstrap range 11.5% to 17.0%). On 2009 validation the improvement was 8.8%.
- The 4-week median baseline was added **after** the test results were seen. It did not change the conclusion.

### Forecast ranges (test year)

| Range | Ideal coverage | Actual coverage | Average width |
|---|---|---|---|
| 80% | 0.80 | 0.815 | 1.38 kW |
| 95% | 0.95 | 0.962 | 2.16 kW |

The ranges are calibrated but wide: the 80% range is wider than this house's average use of about 1.09 kW.

### Anomaly flags

44 episodes of 2+ hours outside the 95% range in 2010, about 4.0 per 30 days (4.5 per 30 days on 2009 validation). There are **no ground-truth anomaly labels**, so no accuracy is reported.

## Experiments that shaped the project

- **Leakage experiment.** Same model and hours, scored two ways: a random shuffled split gave MAE 0.414 kW, walk-forward gave 0.432 kW. The shuffled split looked about 4% better (one run, one seed).
- **Feature ablation (validation MAE).** All features 0.431; no calendar features 0.474; no lag features 0.434; no origin summaries 0.436; calendar only 0.451; lags only 0.474. Calendar features carry most of the signal, and the lag features add little once the others are present.
- **Tuning.** 12 settings combinations gave 0.431 to 0.438. The best was only 0.16% better than the current settings, below the 1% threshold fixed beforehand, so the settings were kept.
- **Baseline fairness.** A median-based baseline was tested in case the mean-based one was unfairly weak for MAE; it was only slightly better and did not change the conclusion.

## Where the model struggles (2010 test)

- Error grows with usage: 0.149 kW in the lowest-usage quarter of hours, 0.586 kW in the highest.
- Weekends are harder than weekdays (MAE 0.503 vs 0.389 kW).
- Evening hours (19:00 to 22:00) have the largest errors.
- The gain over the baseline is uneven by month, from 5.8% (January) to 52.7% (August); July and August contribute roughly a third of the total gain.
- 6 of the 10 worst days are Sundays.

## Limitations

- One household, one country, 2006 to 2010. No weather, no French school-holiday information.
- The lowest forecast quantiles are slightly too low (1.4% of test values fell below the 2.5% line).
- Anomaly flags have no labels. Flags below the range can be triggered by tiny shortfalls near the house's idle level, and winter flags are noisier (2009 Jan-Mar showed a 7% outside rate against the 5% expected).
- About 8.7% of 2010 test hours could not be scored.
- The test covers one period (January to November 2010) only.

## Future work

Weather data; separate Sunday and school-holiday features; a minimum-size rule for below-range flags; a stronger calibration step for the lower quantiles.

## Reproduce

```
python -m pip install -r requirements.txt
python build_hourly.py          # download the data and build hourly.csv (1-3 minutes)
python test_features.py         # leakage tests
python models_cv.py             # validation comparison of baselines and models
python final_test.py            # one-time 2010 test; creates artifacts/ and results/
python error_analysis.py        # tables and figures from the saved test predictions
python test_predict.py          # inference matches evaluation
python demo_predict.py 2010-06-26
```

`final_test.py` refuses to run twice on purpose. The reference results from my own run are in `reference_results/`.

Tested with Python 3.10.11 on Windows 11, using the library versions in requirements.txt.

A fresh clone of this repository (Python 3.10.11, pinned versions) reproduced the reference results exactly.

## Files

| File | Purpose |
|---|---|
| `build_hourly.py` | download, clean, aggregate to hourly |
| `features.py` | leakage-safe feature builder |
| `baselines.py`, `stronger_baseline.py`, `median_baseline_check.py` | baselines |
| `models_cv.py`, `quantile_cv.py`, `tune.py`, `experiments.py` | validation work |
| `anomaly_validation.py` | anomaly rule on validation data |
| `final_test.py` | the one-time test |
| `error_analysis.py` | where the model fails |
| `predict.py`, `demo_predict.py` | forecast a chosen 2010 day |
| `test_features.py`, `test_predict.py` | tests |
| `eda.py` | exploratory graphs and summary table |
| `check_lags.py` | hand check that lag features pick the right hours |

## Acknowledgement

Data: Hebrail, G. & Berard, A. (2006), UCI Machine Learning Repository, CC BY 4.0.