"""Stage 12: where does the model do well, and where does it fail?

Reads results/test_predictions.csv (saved by final_test.py). It trains nothing
and changes nothing: it only describes the 2010 results that already exist.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

df = pd.read_csv("results/test_predictions.csv", index_col=0, parse_dates=True)
df["err_model"] = (df["target"] - df["q50"]).abs()
df["err_base"] = (df["target"] - df["four_week_mean"]).abs()
df["in80"] = (df["target"] >= df["q10"]) & (df["target"] <= df["q90"])
df["in95"] = (df["target"] >= df["q025"]) & (df["target"] <= df["q975"])
df["hour"] = df.index.hour
df["month"] = df.index.month
df["day_type"] = np.where(df.index.dayofweek >= 5, "weekend", "weekday")
df["predicted_level"] = pd.qcut(df["q50"], 4, labels=["lowest 25%", "25-50%", "50-75%", "highest 25%"],
                                duplicates="drop")


def summarize(by):
    out = df.groupby(by, observed=True).agg(
        hours=("target", "size"), model_MAE=("err_model", "mean"),
        baseline_MAE=("err_base", "mean"), coverage_80=("in80", "mean"),
        coverage_95=("in95", "mean"))
    out["improvement_%"] = 100 * (1 - out["model_MAE"] / out["baseline_MAE"])
    return out.round(3)


print("MAE in kW. 'baseline' = average of the same hour over the last 4 weeks.")
print("Ideal coverage: 0.80 and 0.95.\n")
for title, by in [("BY DAY TYPE", "day_type"), ("BY PREDICTED USAGE LEVEL", "predicted_level"),
                  ("BY MONTH (1 = January)", "month"), ("BY HOUR OF DAY", "hour")]:
    print(f"--- {title} ---")
    print(summarize(by).to_string())
    print()

daily = df.groupby(df.index.normalize()).agg(
    hours=("target", "size"), MAE=("err_model", "mean"), mean_actual_kW=("target", "mean"))
full_days = daily[daily["hours"] == 24].copy()
full_days["weekday"] = full_days.index.day_name()
print("--- 10 WORST FULL DAYS (largest average error) ---")
print(full_days.sort_values("MAE", ascending=False).head(10).round(2).to_string())

# ---------------- Figures ----------------
# 1. A typical day and the worst day, with the forecast bands
typical_date = full_days["MAE"].sub(full_days["MAE"].median()).abs().idxmin()
worst_date = full_days["MAE"].idxmax()
fig1, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for ax, date, title in [(axes[0], typical_date, "A typical day"), (axes[1], worst_date, "The worst day")]:
    d = df.loc[str(date.date())]
    ax.fill_between(d["hour"], d["q025"], d["q975"], alpha=0.2, label="95% band")
    ax.fill_between(d["hour"], d["q10"], d["q90"], alpha=0.35, label="80% band")
    ax.plot(d["hour"], d["q50"], label="median forecast")
    ax.plot(d["hour"], d["target"], "k.-", label="actual")
    out = ~d["in95"]
    ax.plot(d["hour"][out], d["target"][out], "rx", markersize=10, label="outside 95% band")
    ax.set_title(f"{title}: {date.date()} ({date.day_name()})")
    ax.set_xlabel("hour of day")
axes[0].set_ylabel("kW")
axes[0].legend(fontsize=8)
plt.tight_layout()
fig1.savefig("results/fig_example_days.png", dpi=130)

# 2. Calibration: do the quantiles mean what they say?
fig2, ax = plt.subplots(figsize=(5, 5))
levels = [0.025, 0.10, 0.50, 0.90, 0.975]
shares = [(df["target"] < df[c]).mean() for c in ["q025", "q10", "q50", "q90", "q975"]]
ax.plot([0, 1], [0, 1], "k--", label="perfect")
ax.plot(levels, shares, "o-", label="model on 2010")
ax.set_xlabel("quantile level asked for")
ax.set_ylabel("share of actual values below it")
ax.set_title("Calibration on the 2010 test year")
ax.legend()
plt.tight_layout()
fig2.savefig("results/fig_calibration.png", dpi=130)

# 3. Error by hour: model vs baseline
fig3, ax = plt.subplots(figsize=(9, 4))
by_hour = summarize("hour")
ax.plot(by_hour.index, by_hour["baseline_MAE"], "o-", label="4-week average")
ax.plot(by_hour.index, by_hour["model_MAE"], "o-", label="model (median)")
ax.set_xlabel("hour of day")
ax.set_ylabel("MAE (kW)")
ax.set_title("Average error by hour of day, 2010")
ax.legend()
plt.tight_layout()
fig3.savefig("results/fig_error_by_hour.png", dpi=130)

print("\nSaved: results/fig_example_days.png, results/fig_calibration.png, results/fig_error_by_hour.png")
plt.show()