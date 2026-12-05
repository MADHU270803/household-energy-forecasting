"""Forecast one day and draw it.   Usage:  python demo_predict.py 2010-06-26

Only dates in the 2010 test period are allowed, because the model never saw
them. Earlier dates would be in the training data and look unfairly good.
"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

from predict import anomaly_episodes, load_bundle, predict_day

DEMO_START = pd.Timestamp("2010-01-01")

if len(sys.argv) != 2:
    sys.exit("Usage: python demo_predict.py 2010-06-26")
try:
    date = pd.Timestamp(sys.argv[1]).normalize()
except ValueError:
    sys.exit(f"'{sys.argv[1]}' is not a valid date. Use the form 2010-06-26.")

hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
last_day = hourly.index.max().normalize()
if not (DEMO_START <= date <= last_day):
    sys.exit(f"Choose a date from {DEMO_START.date()} to {last_day.date()}. "
             "Earlier dates were used for training.")

forecast, info = predict_day(hourly, date, load_bundle())

pd.set_option("display.width", 200)
print(f"Forecast for {date.date()} ({date.day_name()}), in kW:")
print(forecast.round(2).to_string())
print("\nInfo:", info)
episodes = anomaly_episodes(forecast)
print("Anomaly episodes (2+ hours outside the 95% band):",
      [(str(a.time()), str(b.time()), n) for a, b, n in episodes] or "none")

hours = forecast.index.hour
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.fill_between(hours, forecast["q025"], forecast["q975"], alpha=0.2, label="95% band")
ax.fill_between(hours, forecast["q10"], forecast["q90"], alpha=0.35, label="80% band")
ax.plot(hours, forecast["q50"], label="median forecast")
ax.plot(hours, forecast["actual"], "k.-", label="actual")
out = forecast["outside_95"]
ax.plot(hours[out.to_numpy()], forecast["actual"][out], "rx", markersize=10, label="outside 95% band")
ax.set_title(f"Day-ahead forecast for {date.date()} ({date.day_name()})")
ax.set_xlabel("hour of day")
ax.set_ylabel("kW")
ax.legend(fontsize=8)
plt.tight_layout()
path = f"results/forecast_{date.date()}.png"
fig.savefig(path, dpi=130)
print("Saved", path)
plt.show()