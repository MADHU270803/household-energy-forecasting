"""Stage 7: forecast ranges (quantile regression) with walk-forward validation.

Only the 2009 validation blocks are used. The 2010 test year is NOT touched.
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import FEATURE_COLUMNS, build_features

SEED = 42
QUANTILES = [0.025, 0.10, 0.50, 0.90, 0.975]   # low95, low80, median, high80, high95

FOLDS = {
    "fold1 Jan-Mar 2009": ("2009-01-01", "2009-03-31 23:00"),
    "fold2 Apr-Jun 2009": ("2009-04-01", "2009-06-30 23:00"),
    "fold3 Jul-Sep 2009": ("2009-07-01", "2009-09-30 23:00"),
    "fold4 Oct-Dec 2009": ("2009-10-01", "2009-12-31 23:00"),
}


def make_quantile_model(q):
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q,
        max_iter=300, learning_rate=0.05, early_stopping=False, random_state=SEED,
    )


def pinball_loss(y_true, y_pred, q):
    """Penalty that is bigger for missing on the 'expensive' side of quantile q."""
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1) * err)))


hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
feats = build_features(hourly)

summary_rows = []
below_rows = []
pinball_rows = []
start_time = time.time()

for fold_name, (start, end) in FOLDS.items():
    train = feats[feats.index < pd.Timestamp(start)].dropna(subset=["target"])
    block = feats[start:end]
    ok = block["target"].notna() & block["lag_24"].notna() & block["lag_168"].notna()
    block = block[ok]
    y = block["target"].to_numpy()

    # One model per quantile, then sort each row so the lines can never cross
    preds = np.column_stack([
        make_quantile_model(q).fit(train[FEATURE_COLUMNS], train["target"]).predict(block[FEATURE_COLUMNS])
        for q in QUANTILES
    ])
    preds = np.sort(preds, axis=1)

    low95, low80, median, high80, high95 = (preds[:, i] for i in range(5))
    summary_rows.append({
        "fold": fold_name,
        "median_MAE_kW": float(np.mean(np.abs(y - median))),
        "80%_band_coverage": float(np.mean((y >= low80) & (y <= high80))),
        "80%_band_width_kW": float(np.mean(high80 - low80)),
        "95%_band_coverage": float(np.mean((y >= low95) & (y <= high95))),
        "95%_band_width_kW": float(np.mean(high95 - low95)),
    })
    below_rows.append({"fold": fold_name, **{f"q={q}": float(np.mean(y < preds[:, j]))
                                             for j, q in enumerate(QUANTILES)}})
    pinball_rows.append({"fold": fold_name, **{f"q={q}": pinball_loss(y, preds[:, j], q)
                                               for j, q in enumerate(QUANTILES)}})
    print(f"{fold_name} done")

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)

summary = pd.DataFrame(summary_rows).set_index("fold")
summary.loc["average"] = summary.mean()
print("\n1) Median forecast error and how often the bands contain the real value")
print("   (ideal coverage: 0.80 for the 80% band, 0.95 for the 95% band)")
print(summary.round(3).to_string())

below = pd.DataFrame(below_rows).set_index("fold")
below.loc["average"] = below.mean()
print("\n2) Share of real values that fell BELOW each predicted quantile")
print("   (ideal: 0.025  0.100  0.500  0.900  0.975)")
print(below.round(3).to_string())

pinball = pd.DataFrame(pinball_rows).set_index("fold")
pinball.loc["average"] = pinball.mean()
print("\n3) Pinball loss per quantile (lower is better)")
print(pinball.round(3).to_string())

print(f"\nTotal time: {time.time() - start_time:.0f} seconds")