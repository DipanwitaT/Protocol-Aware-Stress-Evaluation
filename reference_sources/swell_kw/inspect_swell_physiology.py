
import pandas as pd

import numpy as np



f = "3 - Feature dataset/per sensor/D - Physiology features (HR_HRV_SCL - final).csv"

df = pd.read_csv(f)



# Clean missing-value markers

for c in ["HR", "RMSSD", "SCL"]:

    df[c] = pd.to_numeric(df[c], errors="coerce").replace(999, np.nan)



print("\n========== DATASET OVERVIEW ==========")

print("Shape:", df.shape)

print("Participants:", df["PP"].nunique(), sorted(df["PP"].unique()))

print("Blocks:", sorted(df["C"].unique()))

print("Conditions:", sorted(df["Condition"].dropna().unique()))



print("\n========== CONDITION DISTRIBUTION ==========")

print(df.groupby("Condition").size().to_string())



print("\n========== PARTICIPANT-BLOCK-CONDITION ==========")

print(

    df.groupby(["PP", "C", "Condition"])

      .size().unstack(fill_value=0).to_string()

)



print("\n========== FEATURE QUALITY ==========")

print(df[["HR", "RMSSD", "SCL"]].describe().round(4))

print("\nMissing values:")

print(df[["HR", "RMSSD", "SCL"]].isna().sum())



print("\n========== PARTICIPANT-LEVEL AVAILABILITY ==========")

print(

    df.groupby("PP")[["HR", "RMSSD", "SCL"]]

      .agg(["count", "mean", "std"])

      .round(3).to_string()

)



print("\n========== TIMESTAMP CHECK ==========")

df["datetime"] = pd.to_datetime(

    df["timestamp"], format="%Y%m%dT%H%M%S%f", errors="coerce"

)

print("Invalid timestamps:", df["datetime"].isna().sum())

print("Duplicate participant/block/timestamp rows:",

      df.duplicated(["PP", "C", "timestamp"]).sum())



for (pp, block), g in df.groupby(["PP", "C"]):

    g = g.sort_values("datetime")

    gaps = g["datetime"].diff().dt.total_seconds().div(60)

    if len(g):

        print(

            f"{pp} block={block}: rows={len(g)}, "

            f"start={g.datetime.min()}, end={g.datetime.max()}, "

            f"gaps>1min={(gaps > 1.01).sum()}"

        )



print("\n========== EVENT-BLOCK ANNOTATIONS ==========")

event_file = "Content-features - Labeled-EventBlocks.csv"

events = pd.read_csv(event_file, sep=None, engine="python")

print("Shape:", events.shape)

print("Columns:", events.columns.tolist())

print(events.head(12).to_string(index=False))



print("\n========== EXPERIMENTAL CONDITION CODES ==========")

print("Condition codes:", sorted(df["Condition"].dropna().unique()))

