"""Inference: a day-ahead forecast with uncertainty, using the saved models."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import TARGET, build_features

MODEL_PATH = Path("artifacts/quantile_models.joblib")
COLUMNS = ["q025", "q10", "q50", "q90", "q975"]   # low95, low80, median, high80, high95
MIN_RUN = 2                                        # anomaly = 2+ hours outside the 95% band


def load_bundle(path=MODEL_PATH):
    """Load the five trained models plus their metadata."""
    return joblib.load(path)


def predict_day(hourly, date, bundle):
    """Forecast the 24 hours of `date` using ONLY data up to 23:00 the day before.

    Returns (forecast table, info dict).
    """
    day = pd.Timestamp(date).normalize()
    origin_end = day - pd.Timedelta(hours=1)

    if day < hourly.index.min().normalize() + pd.Timedelta(days=8):
        raise ValueError("Not enough history: need at least 8 days of data before the forecast day.")
    if origin_end > hourly.index.max():
        raise ValueError(f"No history available: last data point is {hourly.index.max()}.")

    # The model sees the past only. The 24 hours to forecast are added as unknowns.
    history = hourly.loc[:origin_end, [TARGET]]
    day_index = pd.date_range(day, periods=24, freq="h")
    placeholder = pd.DataFrame({TARGET: np.nan}, index=day_index)
    extended = pd.concat([history, placeholder])

    # The SAME function used in training builds the features (no train/serve skew)
    features = build_features(extended).loc[day_index, bundle["feature_columns"]]
    predictions = np.column_stack([m.predict(features) for m in bundle["models"]])
    predictions = np.sort(predictions, axis=1)          # quantile lines must not cross

    forecast = pd.DataFrame(predictions, index=day_index, columns=COLUMNS)
    # For demos on past dates only. The model never used these values.
    forecast["actual"] = hourly[TARGET].reindex(day_index)
    known = forecast["actual"].notna()
    forecast["outside_95"] = known & ((forecast["actual"] > forecast["q975"])
                                      | (forecast["actual"] < forecast["q025"]))

    info = {
        "date": str(day.date()),
        "history_missing_hours_in_last_week": int(history[TARGET].iloc[-168:].isna().sum()),
        "actual_hours_unknown_that_day": int((~known).sum()),
        "model_trained_until": bundle["train_end"],
    }
    return forecast, info


def anomaly_episodes(forecast):
    """Runs of MIN_RUN or more consecutive hours outside the 95% band."""
    outside = forecast["outside_95"]
    run_id = (outside != outside.shift()).cumsum()
    episodes = []
    for _, group in outside.groupby(run_id):
        if group.iloc[0] and len(group) >= MIN_RUN:
            episodes.append((group.index[0], group.index[-1], len(group)))
    return episodes