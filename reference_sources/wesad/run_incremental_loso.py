import os
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# ============================================================
# Configuration
# ============================================================

DATA_DIR = "data/wesad_anticipatory/horizon_30s"
OUTPUT_DIR = "results/tscl/incremental_loso"

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
THRESHOLD = 0.5

# ============================================================
# Load dataset
# ============================================================

X_raw = np.load(
    os.path.join(DATA_DIR, "X.npy")
).astype(np.float32)

y = np.load(
    os.path.join(DATA_DIR, "y.npy")
).astype(int)

metadata = pd.read_csv(
    os.path.join(DATA_DIR, "metadata.csv")
)

assert X_raw.ndim == 3
assert X_raw.shape[1:] == (40, 14)
assert len(X_raw) == len(y) == len(metadata)

subjects = metadata["subject"].astype(str).to_numpy()

print("Raw physiological data:", X_raw.shape)
print("Labels:", y.shape)
print("Positive samples:", int(y.sum()))
print("Negative samples:", int((y == 0).sum()))
print("Number of subjects:", len(np.unique(subjects)))

# ============================================================
# M0: Timing-only feature
# ============================================================

elapsed_time = (
    metadata["input_start_s"].to_numpy(dtype=np.float32)
    - metadata["transition_start_s"].to_numpy(dtype=np.float32)
).reshape(-1, 1)

if not np.isfinite(elapsed_time).all():
    raise ValueError("Invalid timing feature.")

# ============================================================
# M1: Handcrafted physiological features
# 10 features per channel x 14 channels = 140 features
# ============================================================

def extract_features(X):
    """
    X shape: (N, 40, 14)

    Per channel:
    mean, std, min, max, median,
    q25, q75, RMS, energy, temporal slope.
    """

    n_samples, n_timesteps, n_channels = X.shape

    t = np.arange(n_timesteps, dtype=np.float64)
    t = (t - t.mean()) / (t.std() + 1e-8)

    features = []

    for i in range(n_samples):

        sample_features = []

        for ch in range(n_channels):

            signal = X[i, :, ch].astype(np.float64)

            mean = np.mean(signal)
            std = np.std(signal)
            minimum = np.min(signal)
            maximum = np.max(signal)
            median = np.median(signal)

            q25 = np.percentile(signal, 25)
            q75 = np.percentile(signal, 75)

            energy = np.mean(signal ** 2)
            rms = np.sqrt(energy)

            slope = np.sum(
                t * (signal - mean)
            ) / (np.sum(t ** 2) + 1e-8)

            sample_features.extend([
                mean,
                std,
                minimum,
                maximum,
                median,
                q25,
                q75,
                rms,
                energy,
                slope
            ])

        features.append(sample_features)

    return np.asarray(features, dtype=np.float32)


print("\nExtracting physiological features...")

X_phys = extract_features(X_raw)

assert X_phys.shape == (len(y), 140)
assert np.isfinite(X_phys).all()

print("Physiological feature shape:", X_phys.shape)
print("Timing feature shape:", elapsed_time.shape)

# ============================================================
# Model definitions
# ============================================================

MODEL_FEATURES = {
    "M0_Timing": elapsed_time,
    "M1_Physiology": X_phys,
    "M2_Physiology_Timing": np.concatenate(
        [X_phys, elapsed_time], axis=1
    )
}

# ============================================================
# Metric calculation
# ============================================================

def calculate_metrics(y_true, y_pred, y_prob):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0.0
    )

    return {
        "N": len(y_true),
        "Positives": int(np.sum(y_true)),
        "Accuracy": accuracy_score(y_true, y_pred),
        "BA": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "Specificity": specificity,
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "AUROC": roc_auc_score(y_true, y_prob),
        "AUPRC": average_precision_score(y_true, y_prob),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    }


# ============================================================
# LOSO evaluation
# ============================================================

all_predictions = []
all_fold_metrics = []

unique_subjects = sorted(np.unique(subjects))

for fold, test_subject in enumerate(unique_subjects, start=1):

    print("\n" + "=" * 65)
    print(f"FOLD {fold}/{len(unique_subjects)} | TEST: {test_subject}")
    print("=" * 65)

    train_mask = subjects != test_subject
    test_mask = subjects == test_subject

    y_train = y[train_mask]
    y_test = y[test_mask]

    if len(np.unique(y_train)) != 2:
        raise ValueError(
            f"Training fold for {test_subject} has only one class."
        )

    for method, features in MODEL_FEATURES.items():

        X_train = features[train_mask]
        X_test = features[test_mask]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=3000,
                random_state=RANDOM_STATE
            ))
        ])

        # Fit only on the 14 training participants.
        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        metrics = calculate_metrics(
            y_test,
            predictions,
            probabilities
        )

        metrics["Method"] = method
        metrics["Subject"] = test_subject
        metrics["Fold"] = fold

        all_fold_metrics.append(metrics)

        for j, original_idx in enumerate(
            np.where(test_mask)[0]
        ):

            all_predictions.append({
                "Method": method,
                "Subject": test_subject,
                "True_Label": int(y[original_idx]),
                "Predicted_Label": int(predictions[j]),
                "Stress_Probability": float(probabilities[j]),
                "Elapsed_Transition_Time_s": float(
                    elapsed_time[original_idx, 0]
                )
            })

        print(
            f"{method}: "
            f"BA={metrics['BA']:.4f}, "
            f"F1={metrics['F1']:.4f}, "
            f"AUROC={metrics['AUROC']:.4f}, "
            f"AUPRC={metrics['AUPRC']:.4f}"
        )

# ============================================================
# Save participant-level predictions and metrics
# ============================================================

pred_df = pd.DataFrame(all_predictions)
fold_df = pd.DataFrame(all_fold_metrics)

pred_df.to_csv(
    os.path.join(OUTPUT_DIR, "all_predictions.csv"),
    index=False
)

fold_df.to_csv(
    os.path.join(OUTPUT_DIR, "fold_metrics.csv"),
    index=False
)

# ============================================================
# Pooled out-of-fold metrics
# ============================================================

pooled_results = []

for method in MODEL_FEATURES:

    df = pred_df[pred_df["Method"] == method]

    metrics = calculate_metrics(
        df["True_Label"].to_numpy(),
        df["Predicted_Label"].to_numpy(),
        df["Stress_Probability"].to_numpy()
    )

    metrics["Method"] = method
    pooled_results.append(metrics)

pooled_df = pd.DataFrame(pooled_results)

pooled_df.to_csv(
    os.path.join(OUTPUT_DIR, "pooled_results.csv"),
    index=False
)

# ============================================================
# Participant-averaged results
# ============================================================

metric_columns = [
    "BA",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "AUROC",
    "AUPRC"
]

subject_summary = fold_df.groupby("Method")[
    metric_columns
].agg(["mean", "std"])

subject_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "subject_averaged_summary.csv"
    )
)

# ============================================================
# Incremental improvement: M2 - M0 and M2 - M1
# ============================================================

pooled_indexed = pooled_df.set_index("Method")

incremental_rows = []

for metric in ["BA", "F1", "AUROC", "AUPRC"]:

    m0 = pooled_indexed.loc["M0_Timing", metric]
    m1 = pooled_indexed.loc["M1_Physiology", metric]
    m2 = pooled_indexed.loc["M2_Physiology_Timing", metric]

    incremental_rows.append({
        "Metric": metric,
        "M0_Timing": m0,
        "M1_Physiology": m1,
        "M2_Physiology_Timing": m2,
        "Delta_M2_minus_M0": m2 - m0,
        "Delta_M2_minus_M1": m2 - m1
    })

incremental_df = pd.DataFrame(incremental_rows)

incremental_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "incremental_improvement.csv"
    ),
    index=False
)

# ============================================================
# Print final results
# ============================================================

print("\n" + "=" * 70)
print("POOLED OUT-OF-FOLD RESULTS")
print("=" * 70)

print(
    pooled_df[
        ["Method", "BA", "Precision", "Recall",
         "Specificity", "F1", "AUROC", "AUPRC"]
    ].round(4).to_string(index=False)
)

print("\n" + "=" * 70)
print("PARTICIPANT-AVERAGED RESULTS (MEAN ± STD)")
print("=" * 70)

print(subject_summary.round(4))

print("\n" + "=" * 70)
print("INCREMENTAL IMPROVEMENT")
print("=" * 70)

print(incremental_df.round(4).to_string(index=False))

print("\nAll results saved under:")
print(OUTPUT_DIR)
