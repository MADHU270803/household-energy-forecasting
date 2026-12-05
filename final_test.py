"""Stage 11: the ONE-TIME final test on 2010.

Everything is frozen before this runs: features, model settings, the
benchmark and the anomaly rule. Run it ONCE. The script refuses to run again
unless you delete results/final_test_results.json on purpose.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from features import FEATURE_COLUMNS, build_features

SEED = 42
QUANTILES = [0.025, 0.10, 0.50, 0.90, 0.975]   # low95, low80, median, high80, high95
TRAIN_END = "2009-12-31 23:00"
TEST_START = "2010-01-01"
N_BOOTSTRAP = 2000
MIN_RUN = 2

RESULTS_PATH = Path("results/final_test_results.json")
if RESULTS_PATH.exists():
    sys.exit("results/final_test_results.json already exists. The 2010 test data may be "
             "used only once. Delete that file on purpose only if you must re-run, and "
             "say so in your README.")
Path("results").mkdir(exist_ok=True)
Path("artifacts").mkdir(exist_ok=True)

start_time = time.time()
hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
feats = build_features(hourly)

# Strongest simple baseline: average of the same hour over the last 4 weeks
s = hourly["Global_active_power"]
weeks = pd.concat([s.shift(168 * k) for k in (1, 2, 3, 4)], axis=1)
feats["four_week_mean"] = weeks.mean(axis=1).where(weeks.notna().sum(axis=1) >= 3)

train = feats[feats.index <= pd.Timestamp(TRAIN_END)].dropna(subset=["target"])
test_all = feats[feats.index >= pd.Timestamp(TEST_START)]
scorable = (test_all["target"].notna() & test_all["lag_24"].notna()
            & test_all["lag_168"].notna() & test_all["four_week_mean"].notna())
test = test_all[scorable]
y = test["target"]

# MASE scale: how wrong "same hour last week" was on the TRAINING data
scale = float((train["target"] - train["lag_168"]).abs().mean())

# ---- Train the five quantile models on December 2006 - December 2009 ----
models = []
for q in QUANTILES:
    model = HistGradientBoostingRegressor(
        loss="quantile", quantile=q,
        max_iter=300, learning_rate=0.05, early_stopping=False, random_state=SEED,
    ).fit(train[FEATURE_COLUMNS], train["target"])
    models.append(model)
    print(f"trained quantile {q}")

preds = np.sort(np.column_stack([m.predict(test[FEATURE_COLUMNS]) for m in models]), axis=1)
low95, low80, median, high80, high95 = (preds[:, i] for i in range(5))

joblib.dump({
    "quantiles": QUANTILES, "models": models, "feature_columns": FEATURE_COLUMNS,
    "train_end": TRAIN_END, "seed": SEED,
    "sklearn_version": sklearn.__version__, "pandas_version": pd.__version__,
}, "artifacts/quantile_models.joblib")

# ---- Point-forecast metrics ----
methods = {
    "Naive: same hour yesterday": test["lag_24"].to_numpy(),
    "Naive: same hour last week": test["lag_168"].to_numpy(),
    "Average of same hour, last 4 weeks": test["four_week_mean"].to_numpy(),
    "MODEL: median forecast": median,
}
point = {}
for name, pred in methods.items():
    err = y.to_numpy() - pred
    point[name] = {"MAE_kW": float(np.mean(np.abs(err))),
                   "RMSE_kW": float(np.sqrt(np.mean(err ** 2))),
                   "MASE": float(np.mean(np.abs(err)) / scale)}
mae_base = point["Average of same hour, last 4 weeks"]["MAE_kW"]
for name in point:
    point[name]["improvement_vs_4wk_%"] = 100 * (1 - point[name]["MAE_kW"] / mae_base)

# ---- Interval metrics ----
yv = y.to_numpy()
def pinball(q, p):
    e = yv - p
    return float(np.mean(np.maximum(q * e, (q - 1) * e)))
intervals = {
    "80%_band_coverage": float(np.mean((yv >= low80) & (yv <= high80))),
    "80%_band_width_kW": float(np.mean(high80 - low80)),
    "95%_band_coverage": float(np.mean((yv >= low95) & (yv <= high95))),
    "95%_band_width_kW": float(np.mean(high95 - low95)),
    "share_below_quantile": {str(q): float(np.mean(yv < preds[:, j])) for j, q in enumerate(QUANTILES)},
    "pinball_loss": {str(q): pinball(q, preds[:, j]) for j, q in enumerate(QUANTILES)},
}

# ---- Day-block bootstrap: how sure are we about the improvement? ----
day = test.index.normalize()
model_abs = pd.Series(np.abs(yv - median), index=test.index).groupby(day).sum().to_numpy()
base_abs = pd.Series(np.abs(yv - test["four_week_mean"].to_numpy()), index=test.index).groupby(day).sum().to_numpy()
rng = np.random.default_rng(SEED)
n_days = len(model_abs)
gains = np.empty(N_BOOTSTRAP)
for b in range(N_BOOTSTRAP):
    pick = rng.integers(0, n_days, n_days)
    gains[b] = 100 * (1 - model_abs[pick].sum() / base_abs[pick].sum())
bootstrap = {"days": int(n_days), "improvement_%_low95": float(np.percentile(gains, 2.5)),
             "improvement_%_high95": float(np.percentile(gains, 97.5))}

# ---- Anomaly episodes (rule fixed on validation data) ----
outside = pd.Series(False, index=test_all.index)
outside.loc[test.index] = ((y.to_numpy() > high95) | (y.to_numpy() < low95))
run_id = (outside != outside.shift()).cumsum()
episodes = []
for _, group in outside.groupby(run_id):
    if group.iloc[0] and len(group) >= MIN_RUN:
        w = test.index[(test.index >= group.index[0]) & (test.index <= group.index[-1])]
        up = float(np.max(np.clip(y.loc[w].to_numpy() - pd.Series(high95, index=test.index).loc[w].to_numpy(), 0, None)))
        down = float(np.max(np.clip(pd.Series(low95, index=test.index).loc[w].to_numpy() - y.loc[w].to_numpy(), 0, None)))
        episodes.append({"start": str(group.index[0]), "end": str(group.index[-1]), "hours": int(len(group)),
                         "direction": "ABOVE" if up >= down else "BELOW", "peak_excess_kW": max(up, down)})
episodes.sort(key=lambda e: -e["peak_excess_kW"])
test_days = len(test_all) / 24
anomalies = {"episodes_2h+": len(episodes), "episodes_per_30_days": len(episodes) / test_days * 30,
             "outside_%": float(100 * outside.mean()), "top_episodes": episodes[:10]}

results = {
    "test_period": f"{test_all.index.min()} to {test_all.index.max()}",
    "hours_in_period": int(len(test_all)), "hours_scored": int(len(test)),
    "hours_dropped_unknown": int(len(test_all) - len(test)),
    "train_hours": int(len(train)), "mase_scale_kW": scale,
    "point_forecasts": point, "intervals": intervals,
    "bootstrap_improvement_vs_4wk": bootstrap, "anomalies": anomalies,
}
RESULTS_PATH.write_text(json.dumps(results, indent=2))

out = pd.DataFrame({"target": y, "q025": low95, "q10": low80, "q50": median, "q90": high80, "q975": high95,
                    "lag_24": test["lag_24"], "lag_168": test["lag_168"], "four_week_mean": test["four_week_mean"]})
out.to_csv("results/test_predictions.csv")

# ---- Print a readable summary ----
pd.set_option("display.width", 200)
print(f"\nTest period: {results['test_period']}")
print(f"Hours in period: {results['hours_in_period']} | scored: {results['hours_scored']} | "
      f"dropped (unknown values): {results['hours_dropped_unknown']}")
print("\nPoint forecasts on 2010 (lower MAE/RMSE/MASE is better):")
print(pd.DataFrame(point).T.round(3).to_string())
print(f"\nImprovement of MODEL over the 4-week average: "
      f"{point['MODEL: median forecast']['improvement_vs_4wk_%']:.1f} %  "
      f"(95% bootstrap range {bootstrap['improvement_%_low95']:.1f} % to {bootstrap['improvement_%_high95']:.1f} %, "
      f"resampling {n_days} days)")
print("\nIntervals:")
print(f"  80% band: coverage {intervals['80%_band_coverage']:.3f} (ideal 0.80), width {intervals['80%_band_width_kW']:.2f} kW")
print(f"  95% band: coverage {intervals['95%_band_coverage']:.3f} (ideal 0.95), width {intervals['95%_band_width_kW']:.2f} kW")
print("  share below each quantile (ideal 0.025 0.10 0.50 0.90 0.975):",
      [round(v, 3) for v in intervals["share_below_quantile"].values()])
print(f"\nAnomaly episodes (2h+ outside the 95% band): {anomalies['episodes_2h+']} "
      f"= {anomalies['episodes_per_30_days']:.1f} per 30 days")
print(f"\nSaved: artifacts/quantile_models.joblib, results/final_test_results.json, results/test_predictions.csv")
print(f"Total time: {time.time() - start_time:.0f} seconds")