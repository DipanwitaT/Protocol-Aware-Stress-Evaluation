
import os

import itertools

import numpy as np

import pandas as pd

from scipy.stats import wilcoxon



INPUT = "tscl_hpc_implementation/results/m5_feature_ablation/ablation_loso_per_subject.csv"

OUT = "results/m5_feature_ablation/statistical_comparisons"

os.makedirs(OUT, exist_ok=True)



df = pd.read_csv(INPUT)



# Pivot: rows = subjects, columns = experiments

ba = df.pivot(

    index="test_subject",

    columns="experiment",

    values="balanced_accuracy"

)



# Keep the same subjects for every experiment

ba = ba.dropna(axis=0, how="any")

models = list(ba.columns)

n = len(ba)



print(f"Subjects included: {n}")

print(f"Experiments: {len(models)}")

print("\nMean BA ranking:")

print(ba.mean().sort_values(ascending=False).to_string())



rng = np.random.default_rng(2026)

B = 20000

comparisons = []



for a, b in itertools.combinations(models, 2):

    # Positive difference means model A performs better

    d = (ba[a] - ba[b]).to_numpy()



    if np.allclose(d, 0):

        p = 1.0

    else:

        p = wilcoxon(d, alternative="two-sided").pvalue



    # Paired bootstrap over subjects

    boot_idx = rng.integers(0, n, size=(B, n))

    boot_means = d[boot_idx].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])



    wins = int(np.sum(d > 1e-12))

    losses = int(np.sum(d < -1e-12))

    ties = n - wins - losses



    comparisons.append({

        "model_A": a,

        "model_B": b,

        "mean_BA_A": ba[a].mean(),

        "mean_BA_B": ba[b].mean(),

        "mean_difference_A_minus_B": d.mean(),

        "CI95_lower": ci_low,

        "CI95_upper": ci_high,

        "wilcoxon_p": p,

        "wins_A": wins,

        "losses_A": losses,

        "ties": ties

    })



result = pd.DataFrame(comparisons)



# Holm-Bonferroni correction across all pairwise tests

m = len(result)

order = np.argsort(result["wilcoxon_p"].to_numpy())

p_sorted = result["wilcoxon_p"].to_numpy()[order]



adjusted_sorted = np.maximum.accumulate(

    np.minimum(1.0, (m - np.arange(m)) * p_sorted)

)



adjusted = np.empty(m)

adjusted[order] = adjusted_sorted



result["holm_adjusted_p"] = adjusted

result["significant_after_holm"] = result["holm_adjusted_p"] < 0.05



result = result.sort_values("wilcoxon_p")

result.to_csv(

    os.path.join(OUT, "all_pairwise_comparisons.csv"),

    index=False

)



# Focused A1 versus A5 comparison

A1 = "A1_M5_all_16"

A5 = "A5_without_respiration_std_IQR"



focused = result[

    ((result.model_A == A1) & (result.model_B == A5)) |

    ((result.model_A == A5) & (result.model_B == A1))

]



focused.to_csv(

    os.path.join(OUT, "A1_vs_A5_comparison.csv"),

    index=False

)



print("\n" + "=" * 80)

print("A1 vs A5: FOCUSED COMPARISON")

print("=" * 80)

if len(focused):

    print(focused.to_string(index=False))

else:

    print("A1/A5 comparison not found.")



print("\n" + "=" * 80)

print("ALL PAIRWISE COMPARISONS (HOLM CORRECTED)")

print("=" * 80)

print(result[[

    "model_A", "model_B",

    "mean_difference_A_minus_B",

    "CI95_lower", "CI95_upper",

    "wilcoxon_p", "holm_adjusted_p",

    "wins_A", "losses_A"

]].to_string(index=False))



print("\nSaved results in:", OUT)

