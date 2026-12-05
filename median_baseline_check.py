"""Stage 12b: is our benchmark unfair to the baseline? (mean vs median)

MAE is minimised by the MEDIAN, but our best baseline averages (MEAN) the last
4 weeks. Spiky data makes a mean sit above the typical value. So here we add:
    "median of the same hour over the last 4 weeks".

Part 1 uses the 2009 validation blocks.
Part 2 uses the saved 2010 predictions. It is POST-HOC: it was added AFTER
seeing the 2010 results, and must be reported that way. No model is retrained
for Part 2 and nothing about the model changes.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import FEATURE_COLUMNS, build_features

SEED = 42
FOLDS = {
    "fold1 Jan-Mar 2009": ("2009-01-01", "2009-03-31 23:00"),
    "fold2 Apr-Jun 2009": ("2009-04-01", "2009-06-30 23:00"),
    "fold3 Jul-Sep 2009": ("2009-07-01", "2009-09-30 23:00"),
    "fold4 Oct-Dec 2009": ("2009-10-01", "2009-12-31 23:00"),
}

hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
feats = build_features(hourly)
s = hourly["Global_active_power"]
weeks = pd.concat([s.shift(168 * k) for k in (1, 2, 3, 4)], axis=1)
enough = weeks.notna().sum(axis=1) >= 3
feats["four_week_mean"] = weeks.mean(axis=1).where(enough)
feats["four_week_median"] = weeks.median(axis=1).where(enough)

# ---------------- Part 1: validation (2009) ----------------
rows = []
for name, (start, end) in FOLDS.items():
    train = feats[feats.index < pd.Timestamp(start)].dropna(subset=["target"])
    block = feats[start:end]
    ok = (block["target"].notna() & block["lag_24"].notna()
          & block["lag_168"].notna() & block["four_week_mean"].notna())
    block = block[ok]
    model = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.5, max_iter=300, learning_rate=0.05,
        early_stopping=False, random_state=SEED,
    ).fit(train[FEATURE_COLUMNS], train["target"])
    y = block["target"]
    for method, pred in [("4-week MEAN baseline", block["four_week_mean"]),
                         ("4-week MEDIAN baseline", block["four_week_median"]),
                         ("MODEL (median forecast)", pd.Series(model.predict(block[FEATURE_COLUMNS]), index=block.index))]:
        rows.append({"fold": name, "method": method, "MAE_kW": float((y - pred).abs().mean())})

val = pd.DataFrame(rows).pivot(index="method", columns="fold", values="MAE_kW")
val["average"] = val.mean(axis=1)
pd.set_option("display.width", 220)
print("PART 1 - VALIDATION 2009, MAE in kW (lower is better):")
print(val.sort_values("average").round(3).to_string())
base = val.loc["4-week MEDIAN baseline", "average"]
print(f"\n  Model vs MEDIAN baseline on validation: {100 * (1 - val.loc['MODEL (median forecast)', 'average'] / base):.1f} % better")

# ---------------- Part 2: test 2010, POST-HOC ----------------
pred = pd.read_csv("results/test_predictions.csv", index_col=0, parse_dates=True)
pred["four_week_median"] = feats["four_week_median"].reindex(pred.index)
pred = pred.dropna(subset=["four_week_median"])
y = pred["target"]
err = {
    "4-week MEAN baseline": (y - pred["four_week_mean"]).abs(),
    "4-week MEDIAN baseline": (y - pred["four_week_median"]).abs(),
    "MODEL (median forecast)": (y - pred["q50"]).abs(),
}
print("\nPART 2 - TEST 2010 (POST-HOC: added after seeing the 2010 results), MAE in kW:")
for name, e in err.items():
    print(f"  {name:26s} {e.mean():.3f}")
gain = 100 * (1 - err["MODEL (median forecast)"].mean() / err["4-week MEDIAN baseline"].mean())

day = pred.index.normalize()
m_sum = err["MODEL (median forecast)"].groupby(day).sum().to_numpy()
b_sum = err["4-week MEDIAN baseline"].groupby(day).sum().to_numpy()
rng = np.random.default_rng(SEED)
boot = [100 * (1 - m_sum[p].sum() / b_sum[p].sum())
        for p in (rng.integers(0, len(m_sum), len(m_sum)) for _ in range(2000))]
print(f"\n  Model vs MEDIAN baseline on 2010: {gain:.1f} % better "
      f"(95% bootstrap range {np.percentile(boot, 2.5):.1f} % to {np.percentile(boot, 97.5):.1f} %)")
print(f"  Hours scored: {len(pred)}")