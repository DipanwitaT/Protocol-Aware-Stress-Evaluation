import numpy as np
import pandas as pd

FILE = "3 - Feature dataset/per sensor/D - Physiology features (HR_HRV_SCL - timestamp-corrected).csv"

df = pd.read_csv(FILE)

df["timestamp"] = pd.to_datetime(
    df["timestamp"], format="%Y%m%dT%H%M%S%f"
)

for col in ["HR", "RMSSD", "SCL"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].replace(999, np.nan)

df = df.sort_values(["PP", "C", "timestamp"]).reset_index(drop=True)

# Reconstruct continuous episodes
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

episodes = (
    df.groupby(["PP", "C", "Condition", "episode_no"])
      .agg(
          start=("timestamp", "min"),
          end=("timestamp", "max"),
          n_minutes=("timestamp", "size"),
          HR=("HR", list),
          RMSSD=("RMSSD", list),
          SCL=("SCL", list)
      )
      .reset_index()
      .sort_values(["PP", "C", "start"])
)

# Remove only the isolated one-observation episode for transition construction.
episodes = episodes[episodes["n_minutes"] > 3].copy()

episodes["next_condition"] = (
    episodes.groupby(["PP", "C"])["Condition"].shift(-1)
)
episodes["next_start"] = (
    episodes.groupby(["PP", "C"])["start"].shift(-1)
)

# Use rest episodes followed by an experimental condition.
rest = episodes[
    (episodes["Condition"] == "R")
    & episodes["next_condition"].isin(["N", "T", "I"])
].copy()

rest["rest_to_task_gap_min"] = (
    rest["next_start"] - rest["end"]
).dt.total_seconds() / 60

def add_features(values, prefix, row):
    x = np.asarray(values, dtype=float)
    valid = x[np.isfinite(x)]

    row[f"{prefix}_count"] = len(valid)
    row[f"{prefix}_mean"] = np.mean(valid) if len(valid) else np.nan
    row[f"{prefix}_std"] = np.std(valid) if len(valid) > 1 else np.nan
    row[f"{prefix}_min"] = np.min(valid) if len(valid) else np.nan
    row[f"{prefix}_max"] = np.max(valid) if len(valid) else np.nan

    if len(valid) >= 2:
        row[f"{prefix}_change"] = valid[-1] - valid[0]
    else:
        row[f"{prefix}_change"] = np.nan

    return row

records = []

for _, ep in rest.iterrows():
    row = {
        "PP": ep["PP"],
        "block": ep["C"],
        "target": ep["next_condition"],
        "rest_start": ep["start"],
        "rest_end": ep["end"],
        "rest_observations": ep["n_minutes"],
        "rest_to_task_gap_min": ep["rest_to_task_gap_min"]
    }

    for signal in ["HR", "RMSSD", "SCL"]:
        row = add_features(ep[signal], signal, row)

    records.append(row)

out = pd.DataFrame(records)
out.to_csv("swell_anticipatory_transitions.csv", index=False)

print("===== ANTICIPATORY DATASET =====")
print("Transitions:", len(out))
print("Participants:", out["PP"].nunique())

print("\n===== TARGET DISTRIBUTION =====")
print(out["target"].value_counts())

print("\n===== SIGNAL AVAILABILITY =====")
for signal in ["HR", "RMSSD", "SCL"]:
    print(
        signal,
        "mean valid observations:",
        round(out[f"{signal}_count"].mean(), 2),
        "| transitions with at least 3 valid observations:",
        int((out[f"{signal}_count"] >= 3).sum())
    )

print("\n===== SIGNAL AVAILABILITY BY TARGET =====")
print(out.groupby("target")[
    ["HR_count", "RMSSD_count", "SCL_count"]
].mean().round(2))

print("\n===== TARGET BY BLOCK =====")
print(pd.crosstab(out["block"], out["target"]))

print("\nSaved: swell_anticipatory_transitions.csv")
