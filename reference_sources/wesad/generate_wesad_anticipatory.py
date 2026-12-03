import pickle
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path("/home/u64721/datasets/WESAD/WESAD")
OUT = Path("data/wesad_anticipatory")

TARGET_HZ = 4
INPUT_SECONDS = 10
STRIDE_SECONDS = 5
HORIZONS = [30, 60, 120]

INPUT_SAMPLES = INPUT_SECONDS * TARGET_HZ
STRIDE_SAMPLES = STRIDE_SECONDS * TARGET_HZ

MIN_STRESS_SECONDS = 10

OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load the same 4-Hz signal/label preprocessing
# --------------------------------------------------

def load_recording(pkl_file):
    with open(pkl_file, "rb") as f:
        raw = pickle.load(f, encoding="latin1")

    sig = raw["signal"]
    labels = np.asarray(raw["label"]).reshape(-1)

    from scipy.signal import resample_poly
    from fractions import Fraction

    CHANNELS = [
        ("chest", "ACC", 3, 700),
        ("chest", "ECG", 1, 700),
        ("chest", "EMG", 1, 700),
        ("chest", "EDA", 1, 700),
        ("chest", "Temp", 1, 700),
        ("chest", "Resp", 1, 700),
        ("wrist", "ACC", 3, 32),
        ("wrist", "BVP", 1, 64),
        ("wrist", "EDA", 1, 4),
        ("wrist", "TEMP", 1, 4),
    ]

    def to_4hz(arr, src_hz):
        arr = np.asarray(arr)

        if arr.ndim == 1:
            arr = arr[:, None]

        frac = Fraction(TARGET_HZ, src_hz).limit_denominator(1000)

        return resample_poly(
            arr,
            frac.numerator,
            frac.denominator,
            axis=0
        ).astype(np.float32)

    streams = []

    for side, key, nch, sr in CHANNELS:
        arr = np.asarray(sig[side][key])

        if arr.ndim == 1:
            arr = arr[:, None]

        if arr.shape[1] != nch and arr.shape[0] == nch:
            arr = arr.T

        if arr.shape[1] != nch:
            raise ValueError(
                f"{pkl_file.name}: unexpected {side}.{key} shape {arr.shape}"
            )

        streams.append(to_4hz(arr, sr))

    n = min(len(stream) for stream in streams)
    streams = [stream[:n] for stream in streams]

    label4 = labels[
        np.minimum(
            (np.arange(n) * 700 / TARGET_HZ).astype(int),
            len(labels) - 1
        )
    ]

    X = np.concatenate(streams, axis=1)

    if X.shape[1] != 14:
        raise ValueError(f"Expected 14 channels, found {X.shape[1]}")

    return X, label4

# --------------------------------------------------
# Detect continuous stress episodes and preceding
# label-0 transition intervals
# --------------------------------------------------

all_X = []
all_metadata = []

for pkl_file in sorted(ROOT.glob("S*/S*.pkl")):

    sid = pkl_file.parent.name

    print(f"\nProcessing {sid}")

    X, labels = load_recording(pkl_file)

    changes = np.where(labels[1:] != labels[:-1])[0] + 1
    boundaries = np.r_[0, changes, len(labels)]

    segments = []

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        segments.append({
            "label": int(labels[start]),
            "start": int(start),
            "end": int(end),
            "duration": int(end - start)
        })

    for j, stress in enumerate(segments):

        if stress["label"] != 2:
            continue

        if stress["duration"] < MIN_STRESS_SECONDS * TARGET_HZ:
            continue

        # Find the immediately preceding segment.
        if j == 0:
            continue

        transition = segments[j - 1]

        if transition["label"] != 0:
            continue

        # Ensure this is a genuine transition interval.
        transition_start = transition["start"]
        transition_end = transition["end"]

        stress_onset = stress["start"]

        event_id = f"{sid}_E{j}"

        # Generate 10-second inputs every 5 seconds.
        # Only use inputs entirely within the transition.
        start = transition_start

        while start + INPUT_SAMPLES <= transition_end:

            end = start + INPUT_SAMPLES

            # Do not allow any input after stress onset.
            if end > stress_onset:
                break

            # Require all input samples to have label 0.
            if not np.all(labels[start:end] == 0):
                start += STRIDE_SAMPLES
                continue

            time_to_onset = (
                stress_onset - end
            ) / TARGET_HZ

            all_X.append(X[start:end])

            all_metadata.append({
                "subject": sid,
                "event_id": event_id,
                "input_start_s": start / TARGET_HZ,
                "input_end_s": end / TARGET_HZ,
                "stress_onset_s": stress_onset / TARGET_HZ,
                "time_to_onset_s": time_to_onset,
                "transition_start_s": transition_start / TARGET_HZ,
                "transition_end_s": transition_end / TARGET_HZ,
                "input_label": 0
            })

            start += STRIDE_SAMPLES

print("\n========== DATASET CONSTRUCTION ==========")

if len(all_X) == 0:
    raise RuntimeError("No valid anticipatory windows found.")

X_all = np.asarray(all_X, dtype=np.float32)
metadata = pd.DataFrame(all_metadata)

print("Input tensor:", X_all.shape)
print("Subjects:", metadata["subject"].nunique())
print("Windows:", len(metadata))

print("\nWindows per subject:")
print(metadata.groupby("subject").size())

# --------------------------------------------------
# Create separate targets for each horizon
# --------------------------------------------------

for H in HORIZONS:

    y = (
        (metadata["time_to_onset_s"] > 0) &
        (metadata["time_to_onset_s"] <= H)
    ).astype(np.int64).to_numpy()

    folder = OUT / f"horizon_{H}s"
    folder.mkdir(exist_ok=True)

    np.save(folder / "X.npy", X_all)
    np.save(folder / "y.npy", y)

    metadata.to_csv(folder / "metadata.csv", index=False)

    print(f"\nHorizon: {H} seconds")
    print("Positive:", int(y.sum()))
    print("Negative:", int((y == 0).sum()))

# --------------------------------------------------
# Save shared metadata and summary
# --------------------------------------------------

metadata.to_csv(OUT / "all_windows_metadata.csv", index=False)

summary = metadata.groupby("subject").agg(
    windows=("subject", "size"),
    earliest_input=("input_start_s", "min"),
    latest_input=("input_end_s", "max"),
    stress_onset=("stress_onset_s", "first")
)

summary.to_csv(OUT / "subject_summary.csv")

print("\nSaved dataset under:", OUT)
