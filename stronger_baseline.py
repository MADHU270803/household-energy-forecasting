"""Stage 8b: is our benchmark too weak? Add a smarter simple baseline.

New baseline: the AVERAGE of the same hour over the last 4 weeks (need at
least 3 of the 4 weeks known). Averaging should cancel some of the noise
that "same hour last week" copies.

Only 2009 validation blocks are used. The 2010 test year is NOT touched.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import FEATURE_COLUMNS, build_features

SEED = 42
CALENDAR = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend"]

FOLDS = {
    "fold1 Jan-Mar 2009": ("2009-01-01", "2009-03-31 23:00"),
    "fold2 Apr-Jun 2009": ("2009-04-01", "2009-06-30 23:00"),
    "fold3 Jul-Sep 2009": ("2009-07-01", "2009-09-30 23:00"),
    "fold4 Oct-Dec 2009": ("2009-10-01", "2009-12-31 23:00"),
}


def make_median_model():
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=0.5,
        max_iter=300, learning_rate=0.05, early_stopping=False, random_state=SEED,
    )


hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
feats = build_features(hourly)

# Average of the same hour 1, 2, 3 and 4 weeks earlier (all known at the origin)
s = hourly["Global_active_power"]
weeks = pd.concat([s.shift(168 * k) for k in (1, 2, 3, 4)], axis=1)
feats["four_week_mean"] = weeks.mean(axis=1).where(weeks.notna().sum(axis=1) >= 3)

rows = []
for fold_name, (start, end) in FOLDS.items():
    train = feats[feats.index < pd.Timestamp(start)].dropna(subset=["target"])
    block = feats[start:end]
    ok = (block["target"].notna() & block["lag_24"].notna()
          & block["lag_168"].notna() & block["four_week_mean"].notna())
    block = block[ok]
    y = block["target"]

    predictions = {
        "Naive: same hour last week": block["lag_168"],
        "Average of same hour, last 4 weeks": block["four_week_mean"],
    }
    for name, cols in [("HGB median, all 11 features", FEATURE_COLUMNS),
                       ("HGB median, calendar only", CALENDAR)]:
        model = make_median_model().fit(train[cols], train["target"])
        predictions[name] = pd.Series(model.predict(block[cols]), index=block.index)

    for method, pred in predictions.items():
        rows.append({"fold": fold_name, "method": method,
                     "hours_scored": len(block), "MAE_kW": float((y - pred).abs().mean())})

results = pd.DataFrame(rows)
pd.set_option("display.width", 200)

print("Hours scored per fold (all methods use exactly the same hours):")
print(results.drop_duplicates("fold")[["fold", "hours_scored"]].to_string(index=False))

table = results.pivot(index="method", columns="fold", values="MAE_kW")
table["average"] = table.mean(axis=1)
print("\nMAE in kW (lower is better):")
print(table.sort_values("average").round(3).to_string())

last_week = table.loc["Naive: same hour last week", "average"]
print("\nAverage MAE compared with 'same hour last week':")
for method, value in table["average"].sort_values().items():
    print(f"  {method:38s} {100 * (1 - value / last_week):6.1f} % better")