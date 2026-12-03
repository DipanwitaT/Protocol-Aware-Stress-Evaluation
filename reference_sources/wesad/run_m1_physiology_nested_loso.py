import os
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    log_loss
)

# ============================================================
# Configuration
# ============================================================

DATA_DIR = "data/wesad_anticipatory/horizon_30s"

OUTPUT_DIR = "results/tscl/physiology_only_nested_loso"

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
C_VALUE = 1.0

OUTER_THRESHOLD_FOLDS = 5
CALIBRATION_FOLDS = 5
N_THRESHOLD_CANDIDATES = 200

WEIGHTING_OPTIONS = {
    "Unweighted": None,
    "Balanced": "balanced"
}

# ============================================================
# Load data
# ============================================================

print("Loading WESAD anticipatory dataset...")

X_raw = np.load(
    os.path.join(DATA_DIR, "X.npy")
).astype(np.float32)

y = np.load(
    os.path.join(DATA_DIR, "y.npy")
).astype(int)

metadata = pd.read_csv(
    os.path.join(DATA_DIR, "metadata.csv")
)

subjects = metadata["subject"].astype(str).to_numpy()

assert X_raw.shape[1:] == (40, 14)
assert len(X_raw) == len(y) == len(metadata)

print("X shape:", X_raw.shape)
print("y shape:", y.shape)
print("Participants:", len(np.unique(subjects)))
print("Positive samples:", int(y.sum()))
print("Negative samples:", int((y == 0).sum()))

# ============================================================
# Extract 140 physiological features
#
# 10 features per channel:
# mean, std, min, max, median, q25, q75,
# RMS, energy, slope.
#
# IMPORTANT:
# No elapsed time, transition timestamp,
# onset timestamp or time-to-onset is used.
# ============================================================

def extract_features(X):

    n_samples, n_timesteps, n_channels = X.shape

    t = np.arange(
        n_timesteps, dtype=np.float64
    )

    t = (
        t - t.mean()
    ) / (t.std() + 1e-8)

    output = []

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

        output.append(sample_features)

    return np.asarray(output, dtype=np.float32)


print("\nExtracting physiological features...")

X_phys = extract_features(X_raw)

assert X_phys.shape == (len(y), 140)

print("Physiology feature shape:", X_phys.shape)

# Check for invalid values.
if not np.isfinite(X_phys).all():
    raise ValueError(
        "Physiological features contain NaN or infinity."
    )

# ============================================================
# Model
# ============================================================

def create_model(class_weight):

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=C_VALUE,
            class_weight=class_weight,
            max_iter=5000,
            solver="lbfgs",
            random_state=RANDOM_STATE
        ))
    ])


def create_calibrator():

    return LogisticRegression(
        C=1e6,
        class_weight=None,
        solver="lbfgs",
        max_iter=5000,
        random_state=RANDOM_STATE
    )


# ============================================================
# Training-only grouped sigmoid calibration
# ============================================================

def fit_grouped_calibrator(
    X_train,
    y_train,
    groups_train,
    class_weight,
    n_splits=CALIBRATION_FOLDS
):

    n_groups = len(np.unique(groups_train))
    n_splits = min(n_splits, n_groups)

    if n_splits < 2:
        raise ValueError(
            "Insufficient participant groups for calibration."
        )

    oof_scores = np.full(
        len(y_train),
        np.nan,
        dtype=np.float64
    )

    cv = GroupKFold(n_splits=n_splits)

    for fit_idx, val_idx in cv.split(
        X_train,
        y_train,
        groups_train
    ):

        model = create_model(class_weight)

        model.fit(
            X_train[fit_idx],
            y_train[fit_idx]
        )

        oof_scores[val_idx] = model.decision_function(
            X_train[val_idx]
        )

    if not np.isfinite(oof_scores).all():
        raise ValueError(
            "Missing calibration out-of-fold scores."
        )

    calibrator = create_calibrator()

    calibrator.fit(
        oof_scores.reshape(-1, 1),
        y_train
    )

    return calibrator


# ============================================================
# Nested training-only threshold selection
# ============================================================

def select_training_threshold(
    X_train,
    y_train,
    groups_train,
    class_weight
):

    n_groups = len(np.unique(groups_train))

    inner_cv = GroupKFold(
        n_splits=min(
            OUTER_THRESHOLD_FOLDS,
            n_groups
        )
    )

    oof_probabilities = np.full(
        len(y_train),
        np.nan,
        dtype=np.float64
    )

    for subtrain_idx, val_idx in inner_cv.split(
        X_train,
        y_train,
        groups_train
    ):

        X_subtrain = X_train[subtrain_idx]
        y_subtrain = y_train[subtrain_idx]

        groups_subtrain = groups_train[subtrain_idx]

        X_val = X_train[val_idx]

        # Calibrator uses only subtraining participants.
        calibrator = fit_grouped_calibrator(
            X_subtrain,
            y_subtrain,
            groups_subtrain,
            class_weight,
            n_splits=4
        )

        # Final subtraining model.
        model = create_model(class_weight)

        model.fit(
            X_subtrain,
            y_subtrain
        )

        val_scores = model.decision_function(X_val)

        calibrated_prob = calibrator.predict_proba(
            val_scores.reshape(-1, 1)
        )[:, 1]

        oof_probabilities[val_idx] = calibrated_prob

    if not np.isfinite(oof_probabilities).all():
        raise ValueError(
            "Some training samples lack threshold-selection predictions."
        )

    # Select threshold using outer-training data only.
    candidates = np.linspace(
        0.001,
        0.999,
        N_THRESHOLD_CANDIDATES
    )

    scores = []

    for threshold in candidates:

        predictions = (
            oof_probabilities >= threshold
        ).astype(int)

        ba = balanced_accuracy_score(
            y_train,
            predictions
        )

        scores.append(ba)

    scores = np.asarray(scores)

    best_score = np.max(scores)

    tied = candidates[
        np.isclose(scores, best_score, atol=1e-12)
    ]

    best_threshold = tied[
        np.argmin(np.abs(tied - 0.5))
    ]

    return float(best_threshold), float(best_score)


# ============================================================
# Calibration metric
# ============================================================

def calculate_ece(
    y_true,
    probabilities,
    n_bins=10
):

    edges = np.linspace(0, 1, n_bins + 1)

    ece = 0.0

    for b in range(n_bins):

        if b == n_bins - 1:

            mask = (
                (probabilities >= edges[b])
                & (probabilities <= edges[b + 1])
            )

        else:

            mask = (
                (probabilities >= edges[b])
                & (probabilities < edges[b + 1])
            )

        if np.any(mask):

            ece += (
                np.mean(mask)
                * abs(
                    np.mean(y_true[mask])
                    - np.mean(probabilities[mask])
                )
            )

    return float(ece)


# ============================================================
# Performance metrics
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_prob
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {

        "N": len(y_true),

        "Positives": int(y_true.sum()),

        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "BA": balanced_accuracy_score(
            y_true, y_pred
        ),

        "Precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "Specificity": (
            tn / (tn + fp)
            if (tn + fp) else 0
        ),

        "F1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "AUROC": roc_auc_score(
            y_true, y_prob
        ),

        "AUPRC": average_precision_score(
            y_true, y_prob
        ),

        "Brier": brier_score_loss(
            y_true, y_prob
        ),

        "LogLoss": log_loss(
            y_true,
            y_prob,
            labels=[0, 1]
        ),

        "ECE": calculate_ece(
            y_true, y_prob
        ),

        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    }


# ============================================================
# Outer LOSO
# ============================================================

all_predictions = []
all_metrics = []
threshold_records = []

unique_subjects = sorted(
    np.unique(subjects)
)

for fold, test_subject in enumerate(
    unique_subjects,
    start=1
):

    print("\n" + "=" * 80)

    print(
        f"OUTER FOLD {fold}/{len(unique_subjects)} "
        f"| TEST SUBJECT: {test_subject}"
    )

    print("=" * 80)

    train_mask = subjects != test_subject
    test_mask = subjects == test_subject

    X_train = X_phys[train_mask]
    X_test = X_phys[test_mask]

    y_train = y[train_mask]
    y_test = y[test_mask]

    groups_train = subjects[train_mask]

    for weight_name, class_weight in WEIGHTING_OPTIONS.items():

        print(
            f"\nM1 Physiology Only | {weight_name}"
        )

        # ------------------------------------------------
        # A. Select threshold using outer training subjects
        # ------------------------------------------------

        selected_threshold, threshold_cv_ba = (
            select_training_threshold(
                X_train,
                y_train,
                groups_train,
                class_weight
            )
        )

        # ------------------------------------------------
        # B. Fit final sigmoid calibrator on training only
        # ------------------------------------------------

        calibrator = fit_grouped_calibrator(
            X_train,
            y_train,
            groups_train,
            class_weight
        )

        # ------------------------------------------------
        # C. Train final model on outer training subjects
        # ------------------------------------------------

        final_model = create_model(class_weight)

        final_model.fit(
            X_train,
            y_train
        )

        # ------------------------------------------------
        # D. Predict held-out subject
        # ------------------------------------------------

        raw_prob = final_model.predict_proba(
            X_test
        )[:, 1]

        test_scores = final_model.decision_function(
            X_test
        )

        sigmoid_prob = calibrator.predict_proba(
            test_scores.reshape(-1, 1)
        )[:, 1]

        prediction_sets = {

            "Raw_Fixed05": (
                raw_prob,
                0.5
            ),

            "Sigmoid_Fixed05": (
                sigmoid_prob,
                0.5
            ),

            "Sigmoid_TrainingThreshold": (
                sigmoid_prob,
                selected_threshold
            )
        }

        for strategy, (prob, threshold) in prediction_sets.items():

            pred = (
                prob >= threshold
            ).astype(int)

            method = (
                f"M1_Physiology_Only_"
                f"{weight_name}_{strategy}"
            )

            metrics = calculate_metrics(
                y_test,
                pred,
                prob
            )

            metrics.update({

                "Method": method,

                "Model": "M1_Physiology_Only",

                "Weighting": weight_name,

                "Strategy": strategy,

                "Subject": test_subject,

                "Fold": fold,

                "Threshold": threshold,

                "Threshold_CV_BA": threshold_cv_ba
            })

            all_metrics.append(metrics)

            test_indices = np.where(test_mask)[0]

            for j, idx in enumerate(test_indices):

                all_predictions.append({

                    "Method": method,

                    "Model": "M1_Physiology_Only",

                    "Weighting": weight_name,

                    "Strategy": strategy,

                    "Subject": test_subject,

                    "True_Label": int(y[idx]),

                    "Predicted_Label": int(pred[j]),

                    "Stress_Probability": float(prob[j]),

                    "Threshold": threshold

                })

        threshold_records.append({

            "Subject": test_subject,

            "Model": "M1_Physiology_Only",

            "Weighting": weight_name,

            "Selected_Threshold": selected_threshold,

            "Threshold_CV_BA": threshold_cv_ba

        })

        print(
            f"Selected threshold: {selected_threshold:.4f} | "
            f"Inner CV BA: {threshold_cv_ba:.4f}"
        )


# ============================================================
# Save predictions and fold metrics
# ============================================================

pred_df = pd.DataFrame(all_predictions)

metrics_df = pd.DataFrame(all_metrics)

threshold_df = pd.DataFrame(threshold_records)

pred_df.to_csv(
    f"{OUTPUT_DIR}/all_predictions.csv",
    index=False
)

metrics_df.to_csv(
    f"{OUTPUT_DIR}/fold_metrics.csv",
    index=False
)

threshold_df.to_csv(
    f"{OUTPUT_DIR}/selected_thresholds.csv",
    index=False
)


# ============================================================
# Pooled out-of-fold results
# ============================================================

pooled_results = []

for method, group in pred_df.groupby(
    "Method",
    sort=False
):

    result = calculate_metrics(

        group["True_Label"].to_numpy(),

        group["Predicted_Label"].to_numpy(),

        group["Stress_Probability"].to_numpy()

    )

    result["Method"] = method

    pooled_results.append(result)


pooled_df = pd.DataFrame(pooled_results)

pooled_df.to_csv(
    f"{OUTPUT_DIR}/pooled_results.csv",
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
    "AUPRC",
    "Brier",
    "LogLoss",
    "ECE"

]

summary = metrics_df.groupby("Method")[
    metric_columns
].agg(["mean", "std"])

summary.to_csv(
    f"{OUTPUT_DIR}/subject_averaged_summary.csv"
)


# ============================================================
# Final report
# ============================================================

print("\n" + "=" * 100)

print("M1 PHYSIOLOGY-ONLY: POOLED OUT-OF-FOLD RESULTS")

print("=" * 100)

print(

    pooled_df[

        [
            "Method",
            "BA",
            "Precision",
            "Recall",
            "Specificity",
            "F1",
            "AUROC",
            "AUPRC",
            "Brier",
            "LogLoss",
            "ECE"
        ]

    ].round(4).to_string(index=False)

)


print("\n" + "=" * 100)

print("M1 PHYSIOLOGY-ONLY: PARTICIPANT-AVERAGED RESULTS")

print("=" * 100)

print(summary.round(4))


print("\n" + "=" * 100)

print("TRAINING-ONLY SELECTED THRESHOLDS")

print("=" * 100)

print(

    threshold_df.groupby(
        ["Model", "Weighting"]
    )["Selected_Threshold"].agg(
        ["mean", "std", "min", "max"]
    ).round(4)

)

print("\nAll results saved under:")

print(OUTPUT_DIR)

