import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
RAW_NAME = "household_power_consumption.txt"
MIN_MINUTES_PER_HOUR = 45
COLS = [
    "Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity",
    "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
]

# 1. Download and unzip (skipped if the file is already there)
os.makedirs("data", exist_ok=True)
raw_path = os.path.join("data", RAW_NAME)
if not os.path.exists(raw_path):
    print("Downloading... (about 1 minute)")
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as r, open("data/power.zip", "wb") as f:
        f.write(r.read())
    zipfile.ZipFile("data/power.zip").extractall("data")

# 2. Read everything as text first, then convert on purpose
df = pd.read_csv(raw_path, sep=";", dtype=str, na_filter=False)
print("rows, columns:", df.shape)

stamps = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
minute = df[COLS].apply(pd.to_numeric, errors="coerce")
minute.index = stamps
print("unknown values per column (each should be 25979):")
print(minute.isna().sum())

# 3. Average each hour, then apply the 45-minute rule
hour = pd.Timedelta(hours=1)
hourly = minute.resample(hour).mean()
minutes_present = minute["Global_active_power"].resample(hour).count()
hourly["minutes_present"] = minutes_present
hourly.loc[minutes_present < MIN_MINUTES_PER_HOUR, COLS] = np.nan

bad = int(hourly["Global_active_power"].isna().sum())
print("hourly rows:", len(hourly))
print("unknown hours:", bad, "=", round(100 * bad / len(hourly), 2), "%")

# 4. Save
hourly.to_csv("hourly.csv")
print("Saved hourly.csv")