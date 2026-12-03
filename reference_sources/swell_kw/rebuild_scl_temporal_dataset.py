import pandas as pd
import numpy as np

original = pd.read_csv("swell_anticipatory_transitions.csv")
source = pd.read_csv(
    "3 - Feature dataset/per sensor/D - Physiology features (HR_HRV_SCL - timestamp-corrected).csv"
)

source["timestamp"] = pd.to_datetime(
    source["timestamp"], format="%Y%m%dT%H%M%S%f"
)
source["SCL"] = pd.to_numeric(
    source["SCL"], errors="coerce"
).replace(999, np.nan)

source = source.sort_values(
    ["PP", "C", "timestamp"]
)

# Retain all original T/I transitions.
master = original[
    original["target"].isin(["T", "I"])
].copy()

records = []

for _, r in master.iterrows():

    pp = r["PP"]
    block = r["block"]

    # Locate the corresponding rest episode using its original timestamps.
    start = pd.to_datetime(r["rest_start"])
    end = pd.to_datetime(r["rest_end"])

    episode = source[
        (source["PP"] == pp)
        & (source["C"] == block)
        & (source["Condition"] == "R")
        & (source["timestamp"] >= start)
        & (source["timestamp"] <= end)
    ].sort_values("timestamp")

    values = episode["SCL"].to_numpy(dtype=float)

    # Keep the first six chronological positions.
    # Do not shift missing values or interpolate.
    row = {
        "PP": pp,
        "block": block,
        "target": r["target"],
        "rest_start": start,
        "rest_end": end,
        "original_SCL_count": int(np.isfinite(values).sum()),
        "episode_records": len(values),
        "extra_records": max(0, len(values) - 6)
    }

    for j in range(6):
        row[f"SCL_t{j+1}"] = (
            values[j] if j < len(values) else np.nan
        )

    row["SCL_available_positions"] = sum(
        np.isfinite(row[f"SCL_t{j}"])
        for j in range(1, 7)
    )

    records.append(row)

out = pd.DataFrame(records)

out.to_csv(
    "swell_scl_temporal_T_I_complete.csv",
    index=False
)

print("===== COMPLETE TEMPORAL DATASET =====")
print("Transitions:", len(out))
print("Participants:", out["PP"].nunique())
print("\nTargets:")
print(out["target"].value_counts())

print("\nSCL availability:")
print(out["SCL_available_positions"].value_counts().sort_index())

print("\nTransitions with no SCL:")
print(
    out[out["SCL_available_positions"] == 0][
        ["PP", "block", "target"]
    ].to_string(index=False)
)

print("\nEpisodes with more than six records:")
print(
    out[out["extra_records"] > 0][
        ["PP", "block", "target", "episode_records"]
    ].to_string(index=False)
)

print("\nSaved: swell_scl_temporal_T_I_complete.csv")
