import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score
)

FILE = "swell_anticipatory_transitions.csv"
df = pd.read_csv(FILE)

# Restrict to T versus I in Blocks 2 and 3
df = df[
    (df["target"].isin(["T", "I"])) &
    (df["block"].isin([2, 3]))
].copy()

df["y"] = (df["target"] == "T").astype(int)

groups = df["PP"].values
y = df["y"].values

feature_sets = {
    "M1_SCL": [
        "SCL_mean", "SCL_std", "SCL_change"
    ],
    "M2_Cardiac": [
        "HR_mean", "HR_std", "HR_change",
        "RMSSD_mean", "RMSSD_std", "RMSSD_change"
    ],
    "M3_Multimodal": [
        "HR_mean", "HR_std", "HR_change",
        "RMSSD_mean", "RMSSD_std", "RMSSD_change",
        "SCL_mean", "SCL_std", "SCL_change"
    ]
}

logo = LeaveOneGroupOut()
all_results = []
all_predictions = []

print("Transitions:", len(df))
print("Participants:", df["PP"].nunique())
print("Target distribution:")
print(df["target"].value_counts())

# Schedule-only baseline: predict the majority class in each block
block_pred = np.zeros(len(df), dtype=int)

for block in sorted(df["block"].unique()):
    idx = np.where(df["block"].values == block)[0]
    majority = int(df.iloc[idx]["y"].mean() >= 0.5)
    block_pred[idx] = majority

print("\n===== BLOCK-ONLY BASELINE =====")
print("Balanced accuracy:",
      round(balanced_accuracy_score(y, block_pred), 4))
print("F1:",
      round(f1_score(y, block_pred, zero_division=0), 4))

for model_name, features in feature_sets.items():

    X = df[features].replace([np.inf, -np.inf], np.nan)

    oof_prob = np.full(len(df), np.nan)
    oof_pred = np.full(len(df), -1)

    for train_idx, test_idx in logo.split(X, y, groups):

        model = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=3000,
                random_state=42
            ))
        ])

        model.fit(X.iloc[train_idx], y[train_idx])

        oof_prob[test_idx] = model.predict_proba(
            X.iloc[test_idx]
        )[:, 1]

        oof_pred[test_idx] = (
            oof_prob[test_idx] >= 0.5
        ).astype(int)

    ba = balanced_accuracy_score(y, oof_pred)
    f1 = f1_score(y, oof_pred, zero_division=0)
    auc = roc_auc_score(y, oof_prob)

    all_results.append({
        "model": model_name,
        "balanced_accuracy": ba,
        "F1": f1,
        "AUC": auc
    })

    for i in range(len(df)):
        all_predictions.append({
            "model": model_name,
            "PP": df.iloc[i]["PP"],
            "block": df.iloc[i]["block"],
            "true_target": df.iloc[i]["target"],
            "probability_T": oof_prob[i],
            "predicted_target": "T" if oof_pred[i] == 1 else "I"
        })

results = pd.DataFrame(all_results)
predictions = pd.DataFrame(all_predictions)

print("\n===== LOSO RESULTS =====")
print(results.round(4).to_string(index=False))

results.to_csv("anticipatory_ti_loso_results.csv", index=False)
predictions.to_csv("anticipatory_ti_loso_predictions.csv", index=False)

print("\nSaved:")
print("anticipatory_ti_loso_results.csv")
print("anticipatory_ti_loso_predictions.csv")
