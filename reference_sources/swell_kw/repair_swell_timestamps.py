import pandas as pd
import numpy as np

original_file = (
    "2 - Minute data/D - Physiology - minute data/"
    "Physiology - All available data per minute "
    "(MatLabTable - SCL complete).txt"
)

feature_file = (
    "3 - Feature dataset/per sensor/"
    "D - Physiology features (HR_HRV_SCL - final).csv"
)

output_file = (
    "3 - Feature dataset/per sensor/"
    "D - Physiology features (HR_HRV_SCL - timestamp-corrected).csv"
)

orig = pd.read_csv(original_file, sep="\t", dtype=str)
feat = pd.read_csv(feature_file, dtype=str)

def normalize_numeric(value):
    if pd.isna(value) or str(value).strip() in ["", "999"]:
        return np.nan
    try:
        return float(value)
    except ValueError:
        return np.nan

def same_value(a, b, atol):
    x = normalize_numeric(a)
    y = normalize_numeric(b)

    if np.isnan(x) and np.isnan(y):
        return True

    if np.isnan(x) or np.isnan(y):
        return False

    return np.isclose(x, y, atol=atol, rtol=1e-6)

corrected = 0
unresolved = []

for idx, row in feat.iterrows():

    ts = str(row["timestamp"])

    if len(ts) >= 18:
        continue

    candidates = orig[
        (orig["PP"].str.strip() == str(row["PP"]).strip()) &
        (orig["C"].str.strip() == str(row["C"]).strip())
    ]

    matches = []

    for _, candidate in candidates.iterrows():

        if all([
            same_value(row["HR"], candidate["HR"], 1e-6),
            same_value(row["RMSSD"], candidate["RMSSD"], 1e-7),
            same_value(row["SCL"], candidate["SCL"], 1e-5)
        ]):
            matches.append(candidate)

    if len(matches) == 1:
        feat.at[idx, "timestamp"] = matches[0]["timestamp"]
        corrected += 1

        print(
            row["PP"], row["C"],
            ts, "->", matches[0]["timestamp"]
        )

    else:
        unresolved.append({
            "row": idx,
            "PP": row["PP"],
            "C": row["C"],
            "old_timestamp": ts,
            "matches": len(matches)
        })

feat.to_csv(output_file, index=False)

print("\n===== REPAIR SUMMARY =====")
print("Total records:", len(feat))
print("Corrected timestamps:", corrected)
print("Unresolved timestamps:", len(unresolved))

if unresolved:
    print(pd.DataFrame(unresolved).to_string(index=False))

print("\nSaved:", output_file)
