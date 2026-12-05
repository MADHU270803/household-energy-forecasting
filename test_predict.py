"""Tests for predict_day. Run with:  python test_predict.py"""
import numpy as np
import pandas as pd

from features import TARGET
from predict import COLUMNS, load_bundle, predict_day

hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
bundle = load_bundle()
DAY = pd.Timestamp("2010-06-26")


def test_shape_and_order():
    forecast, _ = predict_day(hourly, DAY, bundle)
    assert len(forecast) == 24
    values = forecast[COLUMNS].to_numpy()
    assert (np.diff(values, axis=1) >= 0).all(), "quantiles must never cross"


def test_ignores_the_day_itself_and_later():
    """Erasing the forecast day and everything after must not change the forecast."""
    erased = hourly.copy()
    erased.loc[erased.index >= DAY, TARGET] = np.nan
    a, _ = predict_day(hourly, DAY, bundle)
    b, _ = predict_day(erased, DAY, bundle)
    assert np.allclose(a[COLUMNS], b[COLUMNS])


def test_matches_the_saved_evaluation():
    """Inference must reproduce the numbers from final_test.py for the same hours."""
    saved = pd.read_csv("results/test_predictions.csv", index_col=0, parse_dates=True)
    forecast, _ = predict_day(hourly, DAY, bundle)
    both = forecast.index.intersection(saved.index)
    assert len(both) > 0
    assert np.allclose(forecast.loc[both, COLUMNS], saved.loc[both, COLUMNS], atol=1e-9)


def test_rejects_bad_dates():
    for bad in ["2006-12-20", "2011-03-01"]:
        try:
            predict_day(hourly, bad, bundle)
        except ValueError:
            continue
        raise AssertionError(f"{bad} should have been rejected")


if __name__ == "__main__":
    test_shape_and_order()
    test_ignores_the_day_itself_and_later()
    test_matches_the_saved_evaluation()
    test_rejects_bad_dates()
    print("All 4 tests passed")