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

FILE = "swell_scl_temporal_T_I_complete.csv"
df = pd.read_csv(FILE)

df["y"] = (df["target"] == "T").astype(int)

static = ["SCL_mean", "SCL_std"]
trend = ["SCL_slope", "SCL_half_difference"]
temporal = [f"SCL_t{i}" for i in range(1, 7)]

# Calculate summary and trend features from the six retained positions.
values = df[temporal].to_numpy(dtype=float)

df["SCL_mean"] = np.nanmean(values, axis=1)
df["SCL_std"] = np.nanstd(values, axis=1)

df["SCL_half_difference"] = (
    np.nanmean(values[:, 3:6], axis=1)
    - np.nanmean(values[:, 0:3], axis=1)
)

for i in range(len(df)):
    x = values[i]
    mask = np.isfinite(x)

    if mask.sum() >= 3:
        df.loc[i, "SCL_slope"] = np.polyfit(
            np.arange(6)[mask], x[mask], 1
        )[0]
    else:
        df.loc[i, "SCL_slope"] = np.nan

feature_sets = {
    "M1_Static": static,
    "M2_Trend": trend,
    "M3_Temporal": temporal,
    "M4_Static_Trend": static + trend
}

logo = LeaveOneGroupOut()

results = []
predictions = []

for model_name, features in feature_sets.items():

    # Evaluate only transitions with at least one valid SCL value.
    valid_idx = np.where(
        df[temporal].notna().any(axis=1).values
    )[0]

    X = df.iloc[valid_idx][features].replace(
        [np.inf, -np.inf], np.nan
    ).reset_index(drop=True)

    y = df.iloc[valid_idx]["y"].to_numpy()
    groups = df.iloc[valid_idx]["PP"].to_numpy()

    oof_prob = np.full(len(valid_idx), np.nan)
    oof_pred = np.full(len(valid_idx), -1)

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

    results.append({
        "model": model_name,
        "transitions": len(valid_idx),
        "participants": len(np.unique(groups)),
        "coverage": len(valid_idx) / len(df),
        "balanced_accuracy": ba,
        "F1": f1,
        "AUC": auc
    })

    for j, original_idx in enumerate(valid_idx):
        predictions.append({
            "model": model_name,
            "PP": df.iloc[original_idx]["PP"],
            "block": df.iloc[original_idx]["block"],
            "target": df.iloc[original_idx]["target"],
            "probability_T": oof_prob[j],
            "predicted": "T" if oof_pred[j] else "I"
        })

results = pd.DataFrame(results)
predictions = pd.DataFrame(predictions)

print("\n===== TEMPORAL LOSO RESULTS =====")
print(results.round(4).to_string(index=False))

results.to_csv("scl_temporal_loso_results.csv", index=False)
predictions.to_csv("scl_temporal_loso_predictions.csv", index=False)

print("\nSaved:")
print("scl_temporal_loso_results.csv")
print("scl_temporal_loso_predictions.csv")
