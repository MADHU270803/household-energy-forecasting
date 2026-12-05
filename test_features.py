"""Leakage tests. Run with:  python test_features.py

The series below is MADE UP and exists only to test the code.
It is not data and is never used for results.
"""
import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS, TARGET, build_features


def make_hourly(n_days=60, seed=0):
    idx = pd.date_range("2009-01-01", periods=24 * n_days, freq="h")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({TARGET: 1 + rng.random(len(idx))}, index=idx)


def erase_from(hourly, moment):
    """Return a copy where every value at or after `moment` is unknown."""
    copy = hourly.copy()
    copy.loc[copy.index >= moment, TARGET] = np.nan
    return copy


def day_rows(df, day):
    return df.loc[day: day + pd.Timedelta(hours=23), FEATURE_COLUMNS]


def test_features_of_day_D_ignore_day_D_and_later():
    hourly = make_hourly()
    day = pd.Timestamp("2009-02-10")
    full = build_features(hourly)
    censored = build_features(erase_from(hourly, day))
    pd.testing.assert_frame_equal(day_rows(full, day), day_rows(censored, day))


def test_the_test_can_fail():
    """Control: erasing the PREVIOUS day must change the features."""
    hourly = make_hourly()
    day = pd.Timestamp("2009-02-10")
    full = build_features(hourly)
    damaged = hourly.copy()
    damaged.loc[day - pd.Timedelta(hours=5): day - pd.Timedelta(hours=1), TARGET] = np.nan
    changed = build_features(damaged)
    assert not day_rows(full, day).equals(day_rows(changed, day))


def test_lag_values_are_correct():
    hourly = make_hourly()
    feats = build_features(hourly)
    t = pd.Timestamp("2009-02-10 14:00")
    s = hourly[TARGET]
    assert feats.loc[t, "lag_24"] == s[t - pd.Timedelta(hours=24)]
    assert feats.loc[t, "lag_168"] == s[t - pd.Timedelta(hours=168)]
    assert feats.loc[t, "last_obs"] == s[pd.Timestamp("2009-02-09 23:00")]


def test_origin_features_are_same_for_all_hours_of_a_day():
    feats = build_features(make_hourly())
    day = day_rows(feats, pd.Timestamp("2009-02-10"))
    assert day["prev_day_mean"].nunique() == 1
    assert day["last_obs"].nunique() == 1


if __name__ == "__main__":
    test_features_of_day_D_ignore_day_D_and_later()
    test_the_test_can_fail()
    test_lag_values_are_correct()
    test_origin_features_are_same_for_all_hours_of_a_day()
    print("All 4 tests passed")
