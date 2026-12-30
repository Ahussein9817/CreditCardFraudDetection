"""Paired bootstrap on the final window: model chosen on the folds vs the published model.

Whole cards are resampled, because one card's transactions are not independent.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent


def main():
    summary = json.loads((ROOT / "results" / "model_comparison.json").read_text())
    name = max(summary, key=lambda n: summary[n]["fold_pr_auc_mean"])
    cut = summary[name]["threshold_from_folds"]
    preds = pd.read_parquet(ROOT / "data" / "predictions" / "final_window.parquet")
    cards = pd.read_csv(ROOT / "data" / "fraudTrain.csv", usecols=["trans_num", "cc_num"])
    preds = preds.merge(cards, on="trans_num", how="left", validate="one_to_one")

    y = preds.is_fraud.to_numpy()
    amt = preds.amt.to_numpy()
    new, old = preds[name].to_numpy(), preds.published.to_numpy()
    new_flag, old_flag = new >= cut, old >= 0.12

    def differences(i):
        fraud = y[i] == 1
        total = amt[i][fraud].sum()
        return (
            average_precision_score(y[i], new[i]) - average_precision_score(y[i], old[i]),
            (amt[i][fraud & new_flag[i]].sum() - amt[i][fraud & old_flag[i]].sum()) / total,
            (new_flag[i][~fraud].mean() - old_flag[i][~fraud].mean()),
        )

    groups = list(preds.groupby("cc_num").indices.values())
    rng = np.random.default_rng(42)
    draws = np.array(
        [differences(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])) for _ in range(1000)]
    )
    point = differences(np.arange(len(y)))
    result = {"model": name, "threshold": cut, "cards": len(groups), "resamples": len(draws)}
    for k, metric in enumerate(["pr_auc", "fraud_dollars_caught", "false_positive_rate"]):
        low, high = np.percentile(draws[:, k], [2.5, 97.5])
        result[f"{metric}_difference"] = {"value": float(point[k]), "ci95": [float(low), float(high)]}
    (ROOT / "results" / "final_vs_published.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
