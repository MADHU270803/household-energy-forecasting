import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", None)   # show every column
pd.set_option("display.width", 200)

hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
power = hourly["Global_active_power"]

# ---------- Figure 1: three graphs ----------
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# Graph 1: the whole history
power.plot(ax=axes[0], linewidth=0.4)
axes[0].set_title("Hourly power, whole period (blank stretches = unknown hours)")
axes[0].set_ylabel("kW")

# Graph 2: average power for each hour of the day
by_hour = power.groupby(power.index.hour).mean()
by_hour.plot(ax=axes[1], marker="o")
axes[1].set_title("Average power by hour of day")
axes[1].set_xlabel("hour (0-23)")
axes[1].set_ylabel("kW")

# Graph 3: average power for each month
by_month = power.groupby(power.index.month).mean()
by_month.plot(kind="bar", ax=axes[2])
axes[2].set_title("Average power by month (1 = January)")
axes[2].set_ylabel("kW")

plt.tight_layout()
fig.savefig("eda_figure1.png", dpi=120)

# ---------- Figure 2: three more graphs ----------
fig2, axes2 = plt.subplots(3, 1, figsize=(12, 10))

# Graph 4: weekdays vs weekends
is_weekend = power.index.dayofweek >= 5
for label, mask in [("weekday", ~is_weekend), ("weekend", is_weekend)]:
    sub = power[mask]
    sub.groupby(sub.index.hour).mean().plot(ax=axes2[0], marker="o", label=label)
axes2[0].legend()
axes2[0].set_title("Average power by hour: weekday vs weekend")
axes2[0].set_xlabel("hour (0-23)")
axes2[0].set_ylabel("kW")

# Graph 5: when are the unknown hours?
unknown_per_month = power.isna().groupby(power.index.to_period("M")).sum()
unknown_per_month.index = unknown_per_month.index.to_timestamp()
unknown_per_month.plot(ax=axes2[1])
axes2[1].set_title("Unknown hours per month")
axes2[1].set_ylabel("hours")

# Graph 6: how similar is power to power N hours earlier?
lags = range(1, 200)
acf = [power.autocorr(lag) for lag in lags]
axes2[2].plot(list(lags), acf)
axes2[2].axvline(24, linestyle="--")
axes2[2].axvline(168, linestyle="--")
axes2[2].set_title("Similarity to N hours earlier (dashed lines at 24 and 168)")
axes2[2].set_xlabel("N hours earlier")
axes2[2].set_ylabel("similarity (-1 to 1)")

plt.tight_layout()
fig2.savefig("eda_figure2.png", dpi=120)

# ---------- Numbers: look for impossible values ----------
cols = ["Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
print(hourly[cols].describe().round(2))

plt.show()   # opens the graph windows; close one to see the next