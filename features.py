"""Build model features from the hourly table.

Forecast rule: the forecast for day D is made at 00:00 on day D, so it may
only use data up to 23:00 on day D-1 (we call that moment the "origin").
"""
import numpy as np
import pandas as pd

TARGET = "Global_active_power"
MIN_HOURS_DAY = 18     # need >= 18 known hours (of 24) to trust a 1-day average
MIN_HOURS_WEEK = 126   # need >= 126 known hours (of 168) for a 1-week average

FEATURE_COLUMNS = [
    "hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend",
    "lag_24", "lag_48", "lag_168",
    "prev_day_mean", "prev_week_mean", "last_obs",
]


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per hour: the target plus features that were known at the origin."""
    s = hourly[TARGET]
    idx = s.index
    out = pd.DataFrame(index=idx)
    out["target"] = s

    # 1. Calendar features (always known in advance)
    hour = idx.hour
    month = idx.month
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)
    out["is_weekend"] = (idx.dayofweek >= 5).astype(int)

    # 2. Lag features: same hour 1, 2 and 7 days earlier (always >= 24 hours back)
    out["lag_24"] = s.shift(24)
    out["lag_48"] = s.shift(48)
    out["lag_168"] = s.shift(168)

    # 3. Origin features: measured at 23:00 of the previous day and shared
    #    by all 24 hours of the day being forecast
    roll_day = s.rolling(24, min_periods=MIN_HOURS_DAY).mean()
    roll_week = s.rolling(168, min_periods=MIN_HOURS_WEEK).mean()
    origin = idx.normalize() - pd.Timedelta(hours=1)
    out["prev_day_mean"] = roll_day.reindex(origin).to_numpy()
    out["prev_week_mean"] = roll_week.reindex(origin).to_numpy()
    out["last_obs"] = s.reindex(origin).to_numpy()
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
    feats = build_features(hourly)
    print("shape:", feats.shape)
    print("\n% unknown (NaN) per column:")
    print((100 * feats.isna().mean()).round(2).to_string())
    print("\nOne example day (2009-06-10), first 3 hours:")
    print(feats.loc["2009-06-10 00:00":"2009-06-10 02:00"].round(3).T)