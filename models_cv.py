"""Stage 6: compare simple baselines with three models using walk-forward validation.

Only the development period (up to 31 Dec 2009) is used here.
The 2010 test year is NOT touched.
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS, build_features

SEED = 42

FOLDS = {
    "fold1 Jan-Mar 2009": ("2009-01-01", "2009-03-31 23:00"),
    "fold2 Apr-Jun 2009": ("2009-04-01", "2009-06-30 23:00"),
    "fold3 Jul-Sep 2009": ("2009-07-01", "2009-09-30 23:00"),
    "fold4 Oct-Dec 2009": ("2009-10-01", "2009-12-31 23:00"),
}


def make_models():
    """Fresh, untrained models. The imputer lives INSIDE the pipeline so that it
    is fitted on training rows only (this prevents a subtle kind of leakage)."""
    return {
        "Ridge": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0)
        ),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=SEED
            ),
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, early_stopping=False, random_state=SEED
        ),
    }


hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
feats = build_features(hourly)

rows = []
start_time = time.time()
for fold_name, (start, end) in FOLDS.items():
    # Walk-forward: train on everything BEFORE the block, test on the block
    train = feats[feats.index < pd.Timestamp(start)].dropna(subset=["target"])
    block = feats[start:end]

    # Score every method on exactly the same hours (same rule as baselines.py)
    ok = block["target"].notna() & block["lag_24"].notna() & block["lag_168"].notna()
    block = block[ok]
    y_true = block["target"]

    predictions = {
        "Naive: same hour yesterday": block["lag_24"],
        "Naive: same hour last week": block["lag_168"],
    }
    for model_name, model in make_models().items():
        model.fit(train[FEATURE_COLUMNS], train["target"])
        predictions[model_name] = pd.Series(
            model.predict(block[FEATURE_COLUMNS]), index=block.index
        )

    for method, pred in predictions.items():
        err = y_true - pred
        rows.append({
            "fold": fold_name,
            "method": method,
            "hours_scored": len(block),
            "MAE_kW": float(err.abs().mean()),
            "RMSE_kW": float(np.sqrt((err ** 2).mean())),
        })
    print(f"{fold_name} done (trained on {len(train)} hours)")

results = pd.DataFrame(rows)
pd.set_option("display.width", 200)

print("\nHours scored per fold:")
print(results.drop_duplicates("fold")[["fold", "hours_scored"]].to_string(index=False))

for metric in ["MAE_kW", "RMSE_kW"]:
    table = results.pivot(index="method", columns="fold", values=metric)
    table["average"] = table.mean(axis=1)
    print(f"\n{metric} (lower is better):")
    print(table.sort_values("average").round(3).to_string())

baseline_mae = results[results["method"] == "Naive: same hour last week"]["MAE_kW"].mean()
print("\nImprovement in average MAE versus 'same hour last week':")
for method, group in results.groupby("method"):
    gain = 100 * (1 - group["MAE_kW"].mean() / baseline_mae)
    print(f"  {method:30s} {gain:6.1f} %")

print(f"\nTotal time: {time.time() - start_time:.0f} seconds")