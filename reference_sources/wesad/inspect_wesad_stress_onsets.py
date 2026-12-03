import pickle
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("/home/u64721/datasets/WESAD/WESAD")
LABEL_HZ = 700

label_names = {
    0: "Transition/undefined",
    1: "Baseline",
    2: "Stress",
    3: "Amusement",
    4: "Meditation",
    5: "Other-5",
    6: "Other-6",
    7: "Other-7"
}

records = []

for subject_dir in sorted(ROOT.glob("S*")):
    sid = subject_dir.name
    pkl_file = subject_dir / f"{sid}.pkl"

    if not pkl_file.exists():
        continue

    with open(pkl_file, "rb") as f:
        raw = pickle.load(f, encoding="latin1")

    labels = np.asarray(raw["label"]).reshape(-1)

    # Identify contiguous runs of identical labels.
    changes = np.where(labels[1:] != labels[:-1])[0] + 1
    boundaries = np.r_[0, changes, len(labels)]

    segments = []

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        label = int(labels[start])
        start_s = start / LABEL_HZ
        end_s = end / LABEL_HZ
        duration_s = (end - start) / LABEL_HZ

        segments.append({
            "subject": sid,
            "label": label,
            "label_name": label_names.get(label, "Unknown"),
            "start_s": start_s,
            "end_s": end_s,
            "duration_s": duration_s
        })

    records.extend(segments)

df = pd.DataFrame(records)

out = Path("results")
out.mkdir(exist_ok=True)

df.to_csv(out / "wesad_label_timeline.csv", index=False)

print("\n========== LABEL TIMELINE BY SUBJECT ==========")

for sid in sorted(df["subject"].unique()):
    sub = df[df["subject"] == sid]

    print(f"\n{sid}")

    # Show major protocol segments and transitions.
    major = sub[sub["label"].isin([0, 1, 2, 3, 4])]

    for _, r in major.iterrows():
        print(
            f"Label {int(r.label)} ({r.label_name:20s}) "
            f"{r.start_s:8.2f}s - {r.end_s:8.2f}s "
            f"Duration: {r.duration_s:8.2f}s"
        )

print("\n========== CONTINUOUS STRESS SEGMENTS ==========")

stress = df[
    (df["label"] == 2) &
    (df["duration_s"] >= 10)
]

print(stress[
    ["subject", "start_s", "end_s", "duration_s"]
].to_string(index=False))

print("\nTotal verified-length stress segments:", len(stress))
print("\nSaved: results/wesad_label_timeline.csv")
