"""Stage 9: a small, honest hyperparameter search (validation blocks only).

Rule decided BEFORE running: switch to new settings only if they lower the
average median-MAE by at least 1% versus the current settings. Otherwise keep
the current ones (simpler, and a tiny gain on 4 blocks may just be luck).

The 2010 test year is NOT touched.
"""
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import FEATURE_COLUMNS, build_features

SEED = 42
MIN_GAIN_PERCENT = 1.0

FOLDS = {
    "fold1 Jan-Mar 2009": ("2009-01-01", "2009-03-31 23:00"),
    "fold2 Apr-Jun 2009": ("2009-04-01", "2009-06-30 23:00"),
    "fold3 Jul-Sep 2009": ("2009-07-01", "2009-09-30 23:00"),
    "fold4 Oct-Dec 2009": ("2009-10-01", "2009-12-31 23:00"),
}

GRID = {
    "learning_rate": [0.03, 0.05, 0.10],
    "max_iter": [300, 600],
    "max_leaf_nodes": [15, 31],
}
CURRENT = {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31}

hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
feats = build_features(hourly)
scorable = feats["target"].notna() & feats["lag_24"].notna() & feats["lag_168"].notna()

# Prepare the train/validation pieces once
pieces = []
for start, end in FOLDS.values():
    train = feats[feats.index < pd.Timestamp(start)].dropna(subset=["target"])
    block = feats[start:end]
    pieces.append((train, block[scorable.loc[block.index]]))

combos = list(itertools.product(*GRID.values()))
rows = []
start_time = time.time()
for i, combo in enumerate(combos, start=1):
    params = dict(zip(GRID.keys(), combo))
    maes = []
    for train, block in pieces:
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.5, early_stopping=False,
            random_state=SEED, **params,
        ).fit(train[FEATURE_COLUMNS], train["target"])
        err = (block["target"] - model.predict(block[FEATURE_COLUMNS])).abs()
        maes.append(float(err.mean()))
    rows.append({**params, **{f"block{k}": m for k, m in enumerate(maes, 1)},
                 "average_MAE_kW": float(np.mean(maes))})
    print(f"{i}/{len(combos)} done ({time.time() - start_time:.0f} s)")

results = pd.DataFrame(rows).sort_values("average_MAE_kW").reset_index(drop=True)
pd.set_option("display.width", 220)
print("\nAll settings, best first (MAE in kW, lower is better):")
print(results.round(3).to_string())

is_current = np.ones(len(results), dtype=bool)
for key, value in CURRENT.items():
    is_current &= (results[key] == value).to_numpy()
current_mae = float(results.loc[is_current, "average_MAE_kW"].iloc[0])
best = results.iloc[0]
gain = 100 * (1 - best["average_MAE_kW"] / current_mae)

print(f"\nCurrent settings {CURRENT}: {current_mae:.3f} kW  (should be about 0.431)")
print(f"Best settings found: lr={best['learning_rate']}, max_iter={int(best['max_iter'])}, "
      f"max_leaf_nodes={int(best['max_leaf_nodes'])}: {best['average_MAE_kW']:.3f} kW")
print(f"Gain over current settings: {gain:.2f} %")
if gain >= MIN_GAIN_PERCENT:
    print(f"DECISION: gain is at least {MIN_GAIN_PERCENT}% -> switch to the best settings.")
else:
    print(f"DECISION: gain is below {MIN_GAIN_PERCENT}% -> KEEP the current settings.")