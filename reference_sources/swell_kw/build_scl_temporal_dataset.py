import pandas as pd
import numpy as np

FILE = "3 - Feature dataset/per sensor/D - Physiology features (HR_HRV_SCL - timestamp-corrected).csv"

df = pd.read_csv(FILE)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    format="%Y%m%dT%H%M%S%f"
)

df["SCL"] = pd.to_numeric(
    df["SCL"], errors="coerce"
).replace(999, np.nan)

df = df.sort_values(
    ["PP", "C", "timestamp"]
).reset_index(drop=True)

# Construct continuous episodes
g = df.groupby(["PP", "C"], sort=False)

df["prev_condition"] = g["Condition"].shift()
df["prev_time"] = g["timestamp"].shift()

df["gap_min"] = (
    df["timestamp"] - df["prev_time"]
).dt.total_seconds() / 60

df["new_episode"] = (
    df["prev_condition"].isna()
    | (df["Condition"] != df["prev_condition"])
    | (df["gap_min"] > 1)
)

df["episode_no"] = (
    df.groupby(["PP", "C"])["new_episode"].cumsum()
)

episodes = []

for (pp, block, condition, episode), group in df.groupby(
    ["PP", "C", "Condition", "episode_no"]
):
    if condition != "R":
        continue

    group = group.sort_values("timestamp")

    # Exclude only isolated/short episodes
    if len(group) <= 3:
        continue

    # Require a following experimental condition
    next_rows = df[
        (df["PP"] == pp)
        & (df["C"] == block)
        & (df["timestamp"] > group["timestamp"].max())
    ].sort_values("timestamp")

    if next_rows.empty:
        continue

    next_row = next_rows.iloc[0]

    if next_row["Condition"] not in ["T", "I", "N"]:
        continue

    # Retain only T versus I for the primary experiment
    if next_row["Condition"] not in ["T", "I"]:
        continue

    values = group["SCL"].to_numpy(dtype=float)

    # Six chronological positions
    row = {
        "PP": pp,
        "block": block,
        "target": next_row["Condition"],
        "SCL_count": np.isfinite(values).sum()
    }

    for j in range(6):
        row[f"SCL_t{j+1}"] = (
            values[j] if j < len(values) else np.nan
        )

    valid = values[np.isfinite(values)]

    if len(valid) >= 2:
        row["SCL_mean"] = np.mean(valid)
        row["SCL_std"] = np.std(valid)
        row["SCL_first_half"] = np.nanmean(values[:3])
        row["SCL_second_half"] = np.nanmean(values[3:6])

        row["SCL_half_difference"] = (
            row["SCL_second_half"] - row["SCL_first_half"]
        )

        positions = np.arange(len(values))
        mask = np.isfinite(values)

        if mask.sum() >= 3:
            row["SCL_slope"] = np.polyfit(
                positions[mask], values[mask], 1
            )[0]
        else:
            row["SCL_slope"] = np.nan
    else:
        continue

    episodes.append(row)

out = pd.DataFrame(episodes)

out.to_csv(
    "swell_scl_temporal_T_I.csv",
    index=False
)

print("===== TEMPORAL DATASET =====")
print("Transitions:", len(out))
print("Participants:", out["PP"].nunique())
print("\nTarget distribution:")
print(out["target"].value_counts())

print("\nSignal availability:")
print(out["SCL_count"].value_counts().sort_index())

print("\nMissing chronological positions:")
print(out[[f"SCL_t{i}" for i in range(1, 7)]].isna().sum())

print("\nSaved: swell_scl_temporal_T_I.csv")
