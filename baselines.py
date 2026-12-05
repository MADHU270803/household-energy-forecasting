import numpy as np
import pandas as pd

hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
power = hourly["Global_active_power"]

# Predictions that are allowed at forecast time (midnight of the day).
# shift(24) = "24 rows earlier" = same hour yesterday. This is correct
# because our hourly table has no skipped hours (it came from resample).
naive_24 = power.shift(24)     # same hour yesterday
naive_168 = power.shift(168)   # same hour last week

# Four validation blocks inside 2009 (test year 2010 is NOT touched)
folds = {
    "fold1 Jan-Mar 2009": ("2009-01-01", "2009-03-31 23:00"),
    "fold2 Apr-Jun 2009": ("2009-04-01", "2009-06-30 23:00"),
    "fold3 Jul-Sep 2009": ("2009-07-01", "2009-09-30 23:00"),
    "fold4 Oct-Dec 2009": ("2009-10-01", "2009-12-31 23:00"),
}

rows = []
for name, (start, end) in folds.items():
    actual = power[start:end]
    p24 = naive_24[start:end]
    p168 = naive_168[start:end]
    # score both baselines on exactly the same hours, so the comparison is fair
    ok = actual.notna() & p24.notna() & p168.notna()
    for label, pred in [("same hour yesterday", p24), ("same hour last week", p168)]:
        err = actual[ok] - pred[ok]
        rows.append({
            "fold": name,
            "baseline": label,
            "hours_scored": int(ok.sum()),
            "MAE_kW": round(float(err.abs().mean()), 3),
            "RMSE_kW": round(float(np.sqrt((err ** 2).mean())), 3),
        })

print(pd.DataFrame(rows).to_string(index=False))
