"""Judge the frozen model and alert rule once on fraudTest.csv.

Everything that could be tuned comes from results/frozen_before_test.json, written
before the test set was read. The script refuses to run a second time.

The model is trained on the same rows as the published model (everything before the
validation window), so the two are compared on equal terms.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from compare_models import BASE, WEEKS, build, matrices  # noqa: E402
from decide_threshold import PARAMS, alerts_for, describe, fit_calibrator, money_lost  # noqa: E402

import preprocessing as pp  # noqa: E402
from history import HISTORY_FEATURES, add_history_features  # noqa: E402

FROZEN = ROOT / "results" / "frozen_before_test.json"
RESULT = ROOT / "results" / "test_once.json"


def main():
    if RESULT.exists():
        sys.exit("The test set has already been scored. See results/test_once.json.")
    frozen = json.loads(FROZEN.read_text())
    name, params = frozen["model"], frozen["params"]
    columns = BASE + HISTORY_FEATURES

    train = pp.engineer_features(pp.load_raw(ROOT / "data" / "fraudTrain.csv"))
    test = pp.engineer_features(pp.load_raw(ROOT / "data" / "fraudTest.csv"))
    both = add_history_features(pd.concat([train, test], ignore_index=True))
    train, test = both.iloc[: len(train)], both.iloc[len(train) :]
    earlier, _ = pp.temporal_train_val_split(train, val_weeks=6)
    t = earlier.trans_date_trans_time
    end = t.max()

    fold_p, fold_y = [], []
    for i in (3, 2, 1):
        start, stop = end - i * WEEKS, end - (i - 1) * WEEKS
        Xtr, ytr, Xva, yva = matrices(earlier[t <= start], earlier[(t > start) & (t <= stop)], columns)
        fold_p.append(build(name, params).fit(Xtr, ytr).predict_proba(Xva)[:, 1])
        fold_y.append(yva)
    calibrate = fit_calibrator(frozen["calibration"], np.concatenate(fold_p), np.concatenate(fold_y))

    Xtr, ytr, Xte, y = matrices(earlier, test, columns)
    q = calibrate(build(name, params).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
    amt = test.amt.to_numpy()
    new_alert = alerts_for(frozen["rule"], frozen["fixed_threshold"], q, amt, PARAMS)

    published = pd.read_parquet(ROOT / "app" / "assets" / "test_scored.parquet")
    if not (np.array_equal(published.is_fraud.to_numpy(), y) and np.allclose(published.amt.to_numpy(), amt)):
        sys.exit("Published test scores are not in the same row order as fraudTest.csv.")
    old = published.risk_score.to_numpy()
    old_alert = old >= frozen["published_threshold"]

    def differences(i):
        fraud = y[i] == 1
        total = amt[i][fraud].sum()
        return (
            average_precision_score(y[i], q[i]) - average_precision_score(y[i], old[i]),
            (amt[i][fraud & new_alert[i]].sum() - amt[i][fraud & old_alert[i]].sum()) / total,
            money_lost(y[i], amt[i], new_alert[i], PARAMS) - money_lost(y[i], amt[i], old_alert[i], PARAMS),
        )

    groups = list(test.reset_index(drop=True).groupby("cc_num").indices.values())
    rng = np.random.default_rng(42)
    draws = np.array(
        [differences(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])) for _ in range(1000)]
    )
    point = differences(np.arange(len(y)))
    diffs = {
        k: {"value": float(point[j]), "ci95": [float(v) for v in np.percentile(draws[:, j], [2.5, 97.5])]}
        for j, k in enumerate(["pr_auc", "fraud_dollars_caught", "money_lost"])
    }
    result = {
        "transactions": len(y),
        "frauds": int(y.sum()),
        "cards": len(groups),
        "new": describe(y, q, amt, new_alert),
        "published": describe(y, old, amt, old_alert),
        "differences": diffs,
        "adopted": all(diffs[k]["ci95"][0] > 0 for k in ("pr_auc", "fraud_dollars_caught")),
    }
    RESULT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
