import os
import numpy as np
import pandas as pd

from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

# ============================================================
# Configuration
# ============================================================

INPUT_FILE = (
    "results/tscl/threshold_nested_loso/all_predictions.csv"
)

OUTPUT_DIR = (
    "results/tscl/participant_incremental_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

M0_NAME = (
    "M0_Timing_Unweighted_Sigmoid_TrainingThreshold"
)

M2_NAME = (
    "M2_Physiology_Timing_Unweighted_Sigmoid_TrainingThreshold"
)

METRICS = ["BA", "AUROC", "AUPRC", "Brier"]

# ============================================================
# Load predictions
# ============================================================

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Method",
    "Subject",
    "True_Label",
    "Predicted_Label",
    "Stress_Probability",
    "Threshold"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

available_methods = df["Method"].unique()

for method in [M0_NAME, M2_NAME]:
    if method not in available_methods:
        raise ValueError(
            f"Method not found: {method}\n"
            f"Available methods: {available_methods}"
        )

data = df[df["Method"].isin(
    [M0_NAME, M2_NAME]
)].copy()

data["True_Label"] = data["True_Label"].astype(int)
data["Predicted_Label"] = data["Predicted_Label"].astype(int)
data["Stress_Probability"] = data[
    "Stress_Probability"
].astype(float)

print("=" * 80)
print("PARTICIPANT-LEVEL INCREMENTAL VALUE ANALYSIS")
print("=" * 80)

print("M0:", M0_NAME)
print("M2:", M2_NAME)

# ============================================================
# Check prediction alignment
# ============================================================

# The previous prediction-generation script writes windows
# in the same order for each method within each participant.
# We reconstruct this order and verify the labels match.

data["Window_Order"] = (
    data.groupby(["Method", "Subject"]).cumcount()
)

m0 = data[data["Method"] == M0_NAME].copy()
m2 = data[data["Method"] == M2_NAME].copy()

alignment = m0.merge(
    m2,
    on=["Subject", "Window_Order"],
    suffixes=("_M0", "_M2"),
    how="outer",
    indicator=True,
    validate="one_to_one"
)

if not (alignment["_merge"] == "both").all():
    raise ValueError(
        "M0 and M2 do not contain identical participant windows."
    )

if not np.array_equal(
    alignment["True_Label_M0"].to_numpy(),
    alignment["True_Label_M2"].to_numpy()
):
    raise ValueError(
        "M0 and M2 true labels are not aligned."
    )

print("\nPrediction alignment verified.")
print("Number of participants:", alignment["Subject"].nunique())
print("Number of windows:", len(alignment))

# ============================================================
# Calculate participant-level metrics
# ============================================================

def calculate_metrics(group):

    y_true = group["True_Label"].to_numpy()
    y_pred = group["Predicted_Label"].to_numpy()
    y_prob = group["Stress_Probability"].to_numpy()

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "Both classes are required for AUROC and AUPRC."
        )

    return {
        "N": len(y_true),
        "Positive_Count": int(y_true.sum()),
        "BA": balanced_accuracy_score(y_true, y_pred),
        "AUROC": roc_auc_score(y_true, y_prob),
        "AUPRC": average_precision_score(y_true, y_prob),
        "Brier": brier_score_loss(y_true, y_prob)
    }


participant_results = []

for method in [M0_NAME, M2_NAME]:

    method_data = data[
        data["Method"] == method
    ]

    for subject, group in method_data.groupby("Subject"):

        result = calculate_metrics(group)

        result["Subject"] = subject
        result["Method"] = method

        participant_results.append(result)


participant_metrics = pd.DataFrame(
    participant_results
)

# ============================================================
# Pivot M0 and M2 results into one row per participant
# ============================================================

wide = participant_metrics.pivot(
    index="Subject",
    columns="Method",
    values=METRICS
)

wide.columns = [
    f"{metric}_{method}"
    for metric, method in wide.columns
]

wide = wide.reset_index()

# ============================================================
# Calculate incremental differences: M2 - M0
# ============================================================

for metric in METRICS:

    wide[f"Delta_{metric}"] = (
        wide[f"{metric}_{M2_NAME}"]
        - wide[f"{metric}_{M0_NAME}"]
    )

# For Brier, a lower score is better.
# Therefore, positive Brier improvement means M2 is better.

wide["Brier_Improvement"] = (
    wide[f"Brier_{M0_NAME}"]
    - wide[f"Brier_{M2_NAME}"]
)

# ============================================================
# Participant-wise improvement / degradation
# ============================================================

for metric in ["BA", "AUROC", "AUPRC"]:

    delta = wide[f"Delta_{metric}"]

    wide[f"{metric}_Outcome"] = np.where(
        delta > 1e-12,
        "Improved",
        np.where(
            delta < -1e-12,
            "Degraded",
            "Equal"
        )
    )

wide["Brier_Outcome"] = np.where(
    wide["Brier_Improvement"] > 1e-12,
    "Improved",
    np.where(
        wide["Brier_Improvement"] < -1e-12,
        "Degraded",
        "Equal"
    )
)

# ============================================================
# Correlation: baseline M0 performance vs M2 improvement
# ============================================================

correlation_results = []

correlation_pairs = [
    (
        "BA",
        f"BA_{M0_NAME}",
        "Delta_BA"
    ),
    (
        "AUROC",
        f"AUROC_{M0_NAME}",
        "Delta_AUROC"
    ),
    (
        "AUPRC",
        f"AUPRC_{M0_NAME}",
        "Delta_AUPRC"
    ),
    (
        "Brier",
        f"Brier_{M0_NAME}",
        "Brier_Improvement"
    )
]

for metric, baseline_col, improvement_col in correlation_pairs:

    rho, p_value = spearmanr(
        wide[baseline_col],
        wide[improvement_col]
    )

    correlation_results.append({
        "Metric": metric,
        "Baseline_M0": baseline_col,
        "Incremental_Improvement": improvement_col,
        "Spearman_Rho": rho,
        "P_Value": p_value,
        "N_Participants": len(wide)
    })

correlation_df = pd.DataFrame(
    correlation_results
)

# ============================================================
# Paired participant-level Wilcoxon tests
# ============================================================

test_results = []

for metric in ["BA", "AUROC", "AUPRC"]:

    differences = wide[
        f"Delta_{metric}"
    ].to_numpy()

    nonzero = differences[
        np.abs(differences) > 1e-12
    ]

    if len(nonzero) == 0:

        statistic = np.nan
        p_value = 1.0

    else:

        test = wilcoxon(
            differences,
            alternative="two-sided",
            zero_method="wilcox",
            method="auto"
        )

        statistic = test.statistic
        p_value = test.pvalue

    test_results.append({
        "Metric": metric,
        "Test": "Paired Wilcoxon signed-rank",
        "N_Participants": len(differences),
        "N_Nonzero_Differences": len(nonzero),
        "Mean_Difference_M2_minus_M0": np.mean(differences),
        "Median_Difference_M2_minus_M0": np.median(differences),
        "Statistic": statistic,
        "P_Value": p_value
    })

# Brier: positive improvement means M2 is better.
differences = wide[
    "Brier_Improvement"
].to_numpy()

nonzero = differences[
    np.abs(differences) > 1e-12
]

if len(nonzero) == 0:

    statistic = np.nan
    p_value = 1.0

else:

    test = wilcoxon(
        differences,
        alternative="two-sided",
        zero_method="wilcox",
        method="auto"
    )

    statistic = test.statistic
    p_value = test.pvalue

test_results.append({
    "Metric": "Brier",
    "Test": "Paired Wilcoxon signed-rank",
    "N_Participants": len(differences),
    "N_Nonzero_Differences": len(nonzero),
    "Mean_Difference_M2_minus_M0": -np.mean(differences),
    "Median_Difference_M2_minus_M0": -np.median(differences),
    "Statistic": statistic,
    "P_Value": p_value
})

tests_df = pd.DataFrame(test_results)

# ============================================================
# Summary of improvements and degradations
# ============================================================

outcome_summary = []

for metric in ["BA", "AUROC", "AUPRC", "Brier"]:

    column = f"{metric}_Outcome"

    counts = wide[column].value_counts()

    outcome_summary.append({
        "Metric": metric,
        "Improved": int(counts.get("Improved", 0)),
        "Degraded": int(counts.get("Degraded", 0)),
        "Equal": int(counts.get("Equal", 0))
    })

outcome_df = pd.DataFrame(outcome_summary)

# ============================================================
# Save all results
# ============================================================

wide.to_csv(
    f"{OUTPUT_DIR}/participant_incremental_results.csv",
    index=False
)

participant_metrics.to_csv(
    f"{OUTPUT_DIR}/participant_metrics_long.csv",
    index=False
)

correlation_df.to_csv(
    f"{OUTPUT_DIR}/baseline_improvement_correlations.csv",
    index=False
)

tests_df.to_csv(
    f"{OUTPUT_DIR}/paired_wilcoxon_tests.csv",
    index=False
)

outcome_df.to_csv(
    f"{OUTPUT_DIR}/improvement_counts.csv",
    index=False
)

# ============================================================
# Print reports
# ============================================================

print("\n" + "=" * 100)
print("PARTICIPANT-LEVEL METRICS")
print("=" * 100)

display_columns = [
    "Subject",
    f"BA_{M0_NAME}",
    f"BA_{M2_NAME}",
    "Delta_BA",
    f"AUROC_{M0_NAME}",
    f"AUROC_{M2_NAME}",
    "Delta_AUROC",
    f"AUPRC_{M0_NAME}",
    f"AUPRC_{M2_NAME}",
    "Delta_AUPRC",
    "Brier_Improvement"
]

print(
    wide[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 100)
print("IMPROVEMENT / DEGRADATION COUNTS")
print("=" * 100)

print(outcome_df.to_string(index=False))

print("\n" + "=" * 100)
print("BASELINE PERFORMANCE VS INCREMENTAL IMPROVEMENT")
print("=" * 100)

print(correlation_df.round(4).to_string(index=False))

print("\n" + "=" * 100)
print("PAIRED PARTICIPANT-LEVEL WILCOXON TESTS")
print("=" * 100)

print(tests_df.round(4).to_string(index=False))

print("\n" + "=" * 100)
print("OVERALL MEAN PARTICIPANT-LEVEL DIFFERENCES")
print("=" * 100)

for metric in ["BA", "AUROC", "AUPRC"]:

    print(
        f"{metric}: "
        f"mean M2-M0 = {wide[f'Delta_{metric}'].mean():.4f}, "
        f"median = {wide[f'Delta_{metric}'].median():.4f}"
    )

print(
    "Brier improvement (M0-M2): "
    f"{wide['Brier_Improvement'].mean():.4f}"
)

print("\nSaved all outputs under:")
print(OUTPUT_DIR)

