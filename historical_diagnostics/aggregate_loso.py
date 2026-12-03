
import json

import csv

import numpy as np



runs = {

    "14-channel": "results/wesad_multiseed_14ch_seed2026/fold_results.json",

    "No-EMG": "results/wesad_multiseed_no_emg_seed2026/fold_results.json",

}



metrics = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc"]

summary_rows = []



for setting, path in runs.items():

    with open(path) as f:

        data = json.load(f)



    folds = data if isinstance(data, list) else data["folds"]

    print(f"\n{setting}: {len(folds)} folds")



    method_names = sorted({

        method

        for fold in folds

        for method, result in fold.items()

        if isinstance(result, dict)

        and any(metric in result for metric in metrics)

    })



    for method in method_names:

        for metric in metrics:

            values = [

                fold[method][metric]

                for fold in folds

                if method in fold

                and isinstance(fold[method], dict)

                and metric in fold[method]

            ]



            if not values:

                continue



            mean = float(np.mean(values))

            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0



            summary_rows.append({

                "setting": setting,

                "method": method,

                "metric": metric,

                "n_folds": len(values),

                "mean": mean,

                "std": std,

            })



            print(

                f"{method:38s} {metric:20s} "

                f"{mean:.4f} ± {std:.4f} (n={len(values)})"

            )



with open("aggregate_loso_seed2026.csv", "w", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())

    writer.writeheader()

    writer.writerows(summary_rows)



print("\nSaved: aggregate_loso_seed2026.csv")

