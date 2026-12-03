import pandas as pd
import numpy as np
from scipy.stats import binomtest

# Load predictions
df = pd.read_csv("scl_temporal_loso_predictions.csv")

# Separate M1 and M3
m1 = df[df["model"] == "M1_Static"][
    ["PP", "block", "target", "predicted"]
].rename(columns={"predicted": "predicted_M1"})

m3 = df[df["model"] == "M3_Temporal"][
    ["PP", "block", "target", "predicted"]
].rename(columns={"predicted": "predicted_M3"})

# Merge paired predictions
d = pd.merge(
    m1, m3,
    on=["PP", "block", "target"],
    how="inner",
    validate="one_to_one"
)

d["correct_M1"] = d["target"] == d["predicted_M1"]
d["correct_M3"] = d["target"] == d["predicted_M3"]

print("\n========== DATA CHECK ==========")
print("Paired transitions:", len(d))
print("Participants:", d["PP"].nunique())

# Transition-level accuracy
print("\n========== TRANSITION-LEVEL RESULTS ==========")
print("M1 accuracy:", round(d["correct_M1"].mean(), 4))
print("M3 accuracy:", round(d["correct_M3"].mean(), 4))

# Exact McNemar test
b = int((d["correct_M1"] & ~d["correct_M3"]).sum())
c = int((~d["correct_M1"] & d["correct_M3"]).sum())

p_mcnemar = (
    binomtest(min(b, c), n=b+c, p=0.5).pvalue
    if b+c > 0 else 1.0
)

print("\n========== McNEMAR TEST ==========")
print("M1 correct, M3 wrong:", b)
print("M1 wrong, M3 correct:", c)
print("Exact McNemar p-value:", round(p_mcnemar, 6))

# Participant-level comparison
participant = d.groupby("PP").agg(
    M1_accuracy=("correct_M1", "mean"),
    M3_accuracy=("correct_M3", "mean"),
    transitions=("target", "size")
).reset_index()

participant["difference"] = (
    participant["M3_accuracy"] - participant["M1_accuracy"]
)

print("\n========== PARTICIPANT-LEVEL RESULTS ==========")
print(participant.to_string(index=False))

diff = participant["difference"].to_numpy()
n = len(diff)

print("\nParticipants:", n)
print("Mean difference M3-M1:", round(diff.mean(), 4))
print("Median difference:", round(np.median(diff), 4))
print("M3 better:", int((diff > 0).sum()))
print("M1 better:", int((diff < 0).sum()))
print("Equal:", int((diff == 0).sum()))

# Participant-level sign-flip permutation test
rng = np.random.default_rng(42)
n_permutations = 100000

observed = np.mean(diff)
signs = rng.choice([-1, 1], size=(n_permutations, n))
permuted = np.mean(signs * diff, axis=1)

p_perm = (
    np.sum(np.abs(permuted) >= abs(observed)) + 1
) / (n_permutations + 1)

print("\n========== SIGN-FLIP PERMUTATION TEST ==========")
print("Observed difference:", round(observed, 4))
print("Two-sided p-value:", round(p_perm, 6))

# Save results
d.to_csv("scl_M1_M3_paired_predictions.csv", index=False)
participant.to_csv(
    "scl_M1_M3_participant_comparison.csv",
    index=False
)

print("\nResults saved successfully.")
