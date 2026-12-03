import os
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------
INPUT = "results/scl_feature_representations/scl_derived_features.csv"
OUTDIR = "results/scl_paired_permutation"

N_PERM = 2000
SEED = 42

os.makedirs(OUTDIR, exist_ok=True)

rng = np.random.default_rng(SEED)

df = pd.read_csv(INPUT)

models = {
    "M2_Variability": ["SCL_std", "SCL_CV"],
    "M4_Combined": [
        "SCL_mean", "SCL_median", "SCL_std",
        "SCL_CV", "SCL_slope", "SCL_change"
    ]
}

# --------------------------------------------------
# 2. Validate participant-level pairing
# --------------------------------------------------
groups = df["PP"].to_numpy()
original_y = (df["target"].to_numpy() == "T").astype(int)

participant_indices = {}

for pp in pd.unique(groups):
    idx = np.where(groups == pp)[0]
    participant_indices[pp] = idx

    labels = set(df.iloc[idx]["target"])

    if len(idx) == 2 and labels != {"T", "I"}:
        raise ValueError(
            f"{pp} does not have one T and one I transition."
        )

    if len(idx) > 2:
        raise ValueError(
            f"{pp} has more than two transitions. "
            "Review pairing before proceeding."
        )

paired = sum(len(idx) == 2 for idx in participant_indices.values())
single = sum(len(idx) == 1 for idx in participant_indices.values())

print("\n========== DATA VALIDATION ==========")
print("Transitions:", len(df))
print("Participants:", len(participant_indices))
print("Participants with T/I pairs:", paired)
print("Participants with one transition:", single)
print("Original T observations:", int(original_y.sum()))
print("Original I observations:", int((1-original_y).sum()))

if len(df) != 47:
    raise ValueError("Expected 47 SCL-observable transitions.")

if paired < 1:
    raise ValueError("No complete participant pairs available.")

# --------------------------------------------------
# 3. LOSO evaluation function
# --------------------------------------------------
logo = LeaveOneGroupOut()

def evaluate_loso(X, y, groups):
    predictions = np.zeros(len(y), dtype=int)
    probabilities = np.zeros(len(y), dtype=float)

    for train_idx, test_idx in logo.split(X, y, groups):

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=3000,
                random_state=42
            ))
        ])

        pipeline.fit(X[train_idx], y[train_idx])

        probabilities[test_idx] = (
            pipeline.predict_proba(X[test_idx])[:, 1]
        )

        predictions[test_idx] = (
            probabilities[test_idx] >= 0.5
        ).astype(int)

    ba = balanced_accuracy_score(y, predictions)
    auc = roc_auc_score(y, probabilities)

    return ba, auc

# --------------------------------------------------
# 4. Observed performance
# --------------------------------------------------
observed_results = {}
null_results = {}

for model_name, features in models.items():

    X = df[features].to_numpy(dtype=float)

    observed_ba, observed_auc = evaluate_loso(
        X, original_y, groups
    )

    observed_results[model_name] = {
        "BA": observed_ba,
        "AUC": observed_auc
    }

    null_ba = []
    null_auc = []

    print(f"\nRunning permutations for {model_name}...")

    # --------------------------------------------------
    # 5. Participant-paired label permutation
    # --------------------------------------------------
    for perm in range(N_PERM):

        permuted_y = original_y.copy()

        for pp, idx in participant_indices.items():

            # Swap T/I labels within complete pairs.
            if len(idx) == 2 and rng.random() < 0.5:
                permuted_y[idx] = permuted_y[idx[::-1]]

            # Single-transition participants remain unchanged.

        ba, auc = evaluate_loso(X, permuted_y, groups)

        null_ba.append(ba)
        null_auc.append(auc)

        if (perm + 1) % 500 == 0:
            print(f"  Completed {perm + 1}/{N_PERM}")

    null_ba = np.asarray(null_ba)
    null_auc = np.asarray(null_auc)

    null_results[model_name] = {
        "BA": null_ba,
        "AUC": null_auc
    }

# --------------------------------------------------
# 6. Calculate empirical permutation p-values
# --------------------------------------------------
summary = []

for model_name in models:

    obs = observed_results[model_name]
    null = null_results[model_name]

    p_ba = (
        1 + np.sum(null["BA"] >= obs["BA"])
    ) / (N_PERM + 1)

    p_auc = (
        1 + np.sum(null["AUC"] >= obs["AUC"])
    ) / (N_PERM + 1)

    summary.append({
        "model": model_name,
        "observed_BA": obs["BA"],
        "null_mean_BA": np.mean(null["BA"]),
        "null_95th_BA": np.percentile(null["BA"], 95),
        "p_BA": p_ba,
        "observed_AUC": obs["AUC"],
        "null_mean_AUC": np.mean(null["AUC"]),
        "null_95th_AUC": np.percentile(null["AUC"], 95),
        "p_AUC": p_auc
    })

    print("\n==========", model_name, "==========")
    print("Observed BA:", round(obs["BA"], 4))
    print("Null mean BA:", round(np.mean(null["BA"]), 4))
    print("Null 95th percentile BA:",
          round(np.percentile(null["BA"], 95), 4))
    print("Permutation p-value BA:", round(p_ba, 5))

    print("\nObserved AUC:", round(obs["AUC"], 4))
    print("Null mean AUC:", round(np.mean(null["AUC"]), 4))
    print("Null 95th percentile AUC:",
          round(np.percentile(null["AUC"], 95), 4))
    print("Permutation p-value AUC:", round(p_auc, 5))

# --------------------------------------------------
# 7. Save results
# --------------------------------------------------
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    os.path.join(OUTDIR, "permutation_summary.csv"),
    index=False
)

for model_name in models:
    pd.DataFrame({
        "permutation": np.arange(1, N_PERM + 1),
        "BA": null_results[model_name]["BA"],
        "AUC": null_results[model_name]["AUC"]
    }).to_csv(
        os.path.join(OUTDIR, f"{model_name}_null_distribution.csv"),
        index=False
    )

print("\n========== FINAL SUMMARY ==========")
print(summary_df.to_string(index=False))
print("\nResults saved in:", OUTDIR)
