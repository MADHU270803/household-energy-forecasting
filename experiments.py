"""Stage 8: two experiments that teach you why the project is built this way.

A) Leakage experiment: random split vs walk-forward (honest) validation.
B) Ablation: what happens when a group of features is removed?

Only data before 2010 is used. The 2010 test year is NOT touched.
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from features import FEATURE_COLUMNS, build_features

SEED = 42

FOLDS = {
    "fold1 Jan-Mar 2009": ("2009-01-01", "2009-03-31 23:00"),
    "fold2 Apr-Jun 2009": ("2009-04-01", "2009-06-30 23:00"),
    "fold3 Jul-Sep 2009": ("2009-07-01", "2009-09-30 23:00"),
    "fold4 Oct-Dec 2009": ("2009-10-01", "2009-12-31 23:00"),
}

CALENDAR = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend"]
LAGS = ["lag_24", "lag_48", "lag_168"]
ORIGIN = ["prev_day_mean", "prev_week_mean", "last_obs"]


def make_median_model():
    """The same median (q=0.5) model used in Stage 7."""
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=0.5,
        max_iter=300, learning_rate=0.05, early_stopping=False, random_state=SEED,
    )


hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
feats = build_features(hourly)

# Same scoring rule as before: hours where the target and both lags are known
scorable = feats["target"].notna() & feats["lag_24"].notna() & feats["lag_168"].notna()


def walk_forward(columns):
    """Return (list of MAE per block, all absolute errors pooled together)."""
    block_maes, all_errors = [], []
    for start, end in FOLDS.values():
        train = feats[feats.index < pd.Timestamp(start)].dropna(subset=["target"])
        block = feats[start:end]
        block = block[scorable.loc[block.index]]
        model = make_median_model().fit(train[columns], train["target"])
        err = (block["target"] - model.predict(block[columns])).abs()
        block_maes.append(float(err.mean()))
        all_errors.append(err)
    return block_maes, float(pd.concat(all_errors).mean())


start_time = time.time()

# ---------------- A) Leakage experiment ----------------
print("A) LEAKAGE EXPERIMENT: same model, same features, same 2009 hours scored.")
print("   Only the way we split train and test is different.\n")

block_maes, wf_pooled = walk_forward(FEATURE_COLUMNS)

dev = feats[feats.index < "2010-01-01"].dropna(subset=["target"])
oof = pd.Series(np.nan, index=dev.index)
for train_idx, test_idx in KFold(n_splits=5, shuffle=True, random_state=SEED).split(dev):
    model = make_median_model().fit(dev.iloc[train_idx][FEATURE_COLUMNS], dev.iloc[train_idx]["target"])
    oof.iloc[test_idx] = model.predict(dev.iloc[test_idx][FEATURE_COLUMNS])

rows_2009 = dev[(dev.index.year == 2009) & scorable.loc[dev.index]]
random_mae = float((rows_2009["target"] - oof.loc[rows_2009.index]).abs().mean())

print(f"   Walk-forward (average of the 4 blocks): {np.mean(block_maes):.3f} kW   <- should match Stage 7's 0.431")
print(f"   Walk-forward (all 2009 hours pooled)  : {wf_pooled:.3f} kW")
print(f"   Random shuffled 5-fold (same hours)   : {random_mae:.3f} kW")
print(f"   Difference (random minus walk-forward): {random_mae - wf_pooled:+.3f} kW")

# ---------------- B) Ablation ----------------
print("\nB) ABLATION: walk-forward average MAE when feature groups are removed")
variants = {
    "all 11 features (reference)": FEATURE_COLUMNS,
    "no calendar features": LAGS + ORIGIN,
    "no lag features": CALENDAR + ORIGIN,
    "no origin summaries": CALENDAR + LAGS,
    "calendar only": CALENDAR,
    "lags only": LAGS,
}
rows = []
for name, cols in variants.items():
    maes, _ = walk_forward(cols)
    rows.append({"variant": name, "n_features": len(cols), "average_MAE_kW": np.mean(maes)})
ablation = pd.DataFrame(rows).set_index("variant")
reference = ablation.loc["all 11 features (reference)", "average_MAE_kW"]
ablation["change_vs_reference_%"] = 100 * (ablation["average_MAE_kW"] / reference - 1)
pd.set_option("display.width", 200)
print(ablation.round(3).to_string())

print(f"\nTotal time: {time.time() - start_time:.0f} seconds")