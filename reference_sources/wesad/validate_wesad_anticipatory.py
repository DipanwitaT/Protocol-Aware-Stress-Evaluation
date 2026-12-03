import numpy as np
import pandas as pd
import pickle
from pathlib import Path

ROOT = Path("/home/u64721/datasets/WESAD/WESAD")
OUT = Path("data/wesad_anticipatory")

HZ = 4
ORIGINAL_HZ = 700
HORIZONS = [30, 60, 120]

errors = []

reference_X = None
reference_metadata = None

for H in HORIZONS:

    folder = OUT / f"horizon_{H}s"

    X = np.load(folder / "X.npy")
    y = np.load(folder / "y.npy")
    meta = pd.read_csv(folder / "metadata.csv")

    print(f"\n========== {H}-SECOND HORIZON ==========")
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Metadata rows:", len(meta))
    print("Subjects:", meta["subject"].nunique())
    print("Positive:", int(y.sum()))
    print("Negative:", int((y == 0).sum()))

    assert X.shape == (len(y), 40, 14)
    assert len(meta) == len(y)
    assert np.isfinite(X).all()

    expected_y = (
        (meta["time_to_onset_s"].to_numpy() > 0) &
        (meta["time_to_onset_s"].to_numpy() <= H)
    ).astype(int)

    if not np.array_equal(y, expected_y):
        errors.append(f"H={H}: target mismatch")

    if reference_X is None:
        reference_X = X
        reference_metadata = meta
    else:
        if not np.array_equal(reference_X, X):
            errors.append(f"H={H}: input tensors differ")

        if not reference_metadata.equals(meta):
            errors.append(f"H={H}: metadata differs")

    # Verify original sample-level labels.
    for sid, indices in meta.groupby("subject").groups.items():

        p = ROOT / sid / f"{sid}.pkl"

        with open(p, "rb") as f:
            raw = pickle.load(f, encoding="latin1")

        labels = np.asarray(raw["label"]).reshape(-1)

        for i in indices:
            row = meta.loc[i]

            start = round(row["input_start_s"] * HZ)
            end = round(row["input_end_s"] * HZ)
            onset = round(row["stress_onset_s"] * HZ)

            input_indices = np.minimum(
                (np.arange(start, end) * ORIGINAL_HZ / HZ).astype(int),
                len(labels) - 1
            )

            input_labels = labels[input_indices]

            onset_index = min(
                int(onset * ORIGINAL_HZ / HZ),
                len(labels) - 1
            )

            if not np.all(input_labels == 0):
                errors.append(
                    f"H={H}, {sid}, row={i}: input not entirely label 0"
                )
                break

            if labels[onset_index] != 2:
                errors.append(
                    f"H={H}, {sid}, row={i}: onset is not label 2"
                )
                break

print("\n========== VALIDATION RESULT ==========")

if errors:
    print("VALIDATION FAILED")
    for e in errors[:20]:
        print(e)
    print("Total errors:", len(errors))
else:
    print("ALL CHECKS PASSED")

print("\nValidation completed.")
