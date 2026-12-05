"""Stage 10: how often would the anomaly rule fire? (validation blocks only)

Rule (decided before looking): an hour is 'outside' if the real value is below
the 2.5% line or above the 97.5% line. An ANOMALY EPISODE is 2 or more
consecutive outside hours.

The 2010 test year is NOT touched. There are no true anomaly labels, so this
checks the firing rate and lets YOU inspect the episodes. It is not 'accuracy'.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import FEATURE_COLUMNS, build_features

SEED = 42
LOW_Q, HIGH_Q = 0.025, 0.975
MIN_RUN = 2

FOLDS = {
    "fold1 Jan-Mar 2009": ("2009-01-01", "2009-03-31 23:00"),
    "fold2 Apr-Jun 2009": ("2009-04-01", "2009-06-30 23:00"),
    "fold3 Jul-Sep 2009": ("2009-07-01", "2009-09-30 23:00"),
    "fold4 Oct-Dec 2009": ("2009-10-01", "2009-12-31 23:00"),
}


def fit_predict(q, train, rows):
    model = HistGradientBoostingRegressor(
        loss="quantile", quantile=q,
        max_iter=300, learning_rate=0.05, early_stopping=False, random_state=SEED,
    ).fit(train[FEATURE_COLUMNS], train["target"])
    return model.predict(rows[FEATURE_COLUMNS])


def find_episodes(outside, min_len):
    """Runs of consecutive True values that are at least min_len hours long."""
    run_id = (outside != outside.shift()).cumsum()
    episodes = []
    for _, group in outside.groupby(run_id):
        if group.iloc[0] and len(group) >= min_len:
            episodes.append((group.index[0], group.index[-1], len(group)))
    return episodes


hourly = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
feats = build_features(hourly)
scorable = feats["target"].notna() & feats["lag_24"].notna() & feats["lag_168"].notna()

summary_rows, episode_rows = [], []
for fold_name, (start, end) in FOLDS.items():
    train = feats[feats.index < pd.Timestamp(start)].dropna(subset=["target"])
    full_block = feats[start:end]
    block = full_block[scorable.loc[full_block.index]]
    y = block["target"]

    low = pd.Series(fit_predict(LOW_Q, train, block), index=block.index)
    high = pd.Series(fit_predict(HIGH_Q, train, block), index=block.index)
    low, high = np.minimum(low, high), np.maximum(low, high)

    above = y > high
    below = y < low
    # Hours we could not score count as "not outside", so they break a run
    outside = pd.Series(False, index=full_block.index)
    outside.loc[block.index] = (above | below).to_numpy()

    episodes = find_episodes(outside, MIN_RUN)
    flagged_hours = sum(e[2] for e in episodes)
    days = len(full_block) / 24
    summary_rows.append({
        "fold": fold_name,
        "hours_scored": len(block),
        "outside_%": 100 * outside.mean(),
        "single_hour_events": len(find_episodes(outside, 1)),
        "episodes_2h+": len(episodes),
        "flagged_hours": flagged_hours,
        "episodes_per_30_days": len(episodes) / days * 30,
    })
    for ep_start, ep_end, length in episodes:
        window = block.index[(block.index >= ep_start) & (block.index <= ep_end)]
        excess_above = (y.loc[window] - high.loc[window]).clip(lower=0)
        excess_below = (low.loc[window] - y.loc[window]).clip(lower=0)
        direction = "ABOVE" if excess_above.sum() >= excess_below.sum() else "BELOW"
        episode_rows.append({
            "start": ep_start, "end": ep_end, "hours": length, "direction": direction,
            "peak_excess_kW": float(max(excess_above.max(), excess_below.max())),
        })
    print(f"{fold_name} done")

pd.set_option("display.width", 220)
summary = pd.DataFrame(summary_rows).set_index("fold")
print("\nHow often does the rule fire? (an ideal 95% band is outside about 5% of hours)")
print(summary.round(2).to_string())

episodes_df = pd.DataFrame(episode_rows)
if len(episodes_df):
    print(f"\nTotal 2h+ episodes: {len(episodes_df)}   "
          f"(ABOVE: {(episodes_df.direction == 'ABOVE').sum()}, "
          f"BELOW: {(episodes_df.direction == 'BELOW').sum()})")
    print("\nThe 8 episodes with the largest miss (inspect these by eye):")
    print(episodes_df.sort_values("peak_excess_kW", ascending=False).head(8).round(2).to_string(index=False))