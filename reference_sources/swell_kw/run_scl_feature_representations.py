import os
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    accuracy_score
)

INPUT = "swell_scl_temporal_T_I_complete.csv"
OUTDIR = "results/scl_feature_representations"
os.makedirs(OUTDIR, exist_ok=True)

df = pd.read_csv(INPUT)
positions = [f"SCL_t{i}" for i in range(1, 7)]
Xraw = df[positions].to_numpy(dtype=float)

def extract_features(row):
    x = np.asarray(row, dtype=float)
    valid = np.isfinite(x)
    values = x[valid]
    time = np.arange(1, 7)[valid]

    if len(values) == 0:
        return [np.nan] * 6

    mean = np.mean(values)
    median = np.median(values)

    if len(values) >= 2:
        std = np.std(values, ddof=0)
        cv = std / abs(mean) if abs(mean) > 1e-12 else np.nan
        slope = np.polyfit(time, values, 1)[0]
        change = values[-1] - values[0]
    else:
        std = cv = slope = change = np.nan

    return [mean, median, std, cv, slope, change]

feature_names = [
    "SCL_mean", "SCL_median", "SCL_std",
    "SCL_CV", "SCL_slope", "SCL_change"
]

features = np.array([extract_features(row) for row in Xraw])
feature_df = pd.DataFrame(features, columns=feature_names)

data = pd.concat([
    df[["PP", "block", "target"]].reset_index(drop=True),
    feature_df
], axis=1)

data["n_valid_SCL"] = np.isfinite(Xraw).sum(axis=1)
data = data[data["n_valid_SCL"] >= 2].reset_index(drop=True)

print("\n========== DATA VALIDATION ==========")
print("Master transitions:", len(df))
print("Transitions with >=2 SCL observations:", len(data))
print("Participants:", data["PP"].nunique())
print(data["target"].value_counts())
print("\nSCL observation count:")
print(data["n_valid_SCL"].value_counts().sort_index())

data.to_csv(
    os.path.join(OUTDIR, "scl_derived_features.csv"),
    index=False
)

models = {
    "M1_Level": ["SCL_mean", "SCL_median"],
    "M2_Variability": ["SCL_std", "SCL_CV"],
    "M3_Dynamics": ["SCL_slope", "SCL_change"],
    "M4_Combined": feature_names
}

logo = LeaveOneGroupOut()
y = (data["target"].to_numpy() == "T").astype(int)
groups = data["PP"].to_numpy()

all_results = []
all_predictions = []

for model_name, cols in models.items():
    X = data[cols].to_numpy(dtype=float)

    predictions = np.zeros(len(data), dtype=int)
    probabilities = np.zeros(len(data), dtype=float)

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

        probabilities[test_idx] = pipeline.predict_proba(
            X[test_idx]
        )[:, 1]

        predictions[test_idx] = (
            probabilities[test_idx] >= 0.5
        ).astype(int)

    result = {
        "model": model_name,
        "features": ", ".join(cols),
        "transitions": len(y),
        "participants": data["PP"].nunique(),
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "F1_T": f1_score(y, predictions, zero_division=0),
        "AUC": roc_auc_score(y, probabilities)
    }

    all_results.append(result)

    print("\n==========", model_name, "==========")
    for key, value in result.items():
        print(f"{key}: {value}")

    for i in range(len(data)):
        all_predictions.append({
            "model": model_name,
            "PP": data.iloc[i]["PP"],
            "block": data.iloc[i]["block"],
            "target": data.iloc[i]["target"],
            "probability_T": probabilities[i],
            "predicted": "T" if predictions[i] == 1 else "I"
        })

results_df = pd.DataFrame(all_results)
predictions_df = pd.DataFrame(all_predictions)

results_df.to_csv(
    os.path.join(OUTDIR, "feature_representation_results.csv"),
    index=False
)

predictions_df.to_csv(
    os.path.join(OUTDIR, "feature_representation_predictions.csv"),
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(results_df.to_string(index=False))
print("\nResults saved in:", OUTDIR)
