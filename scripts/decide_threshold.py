"""Calibrate the chosen model's scores and pick the alert rule by money lost.

The calibration method and the alert rule are chosen on the three earlier folds only.
The final window is scored with those choices. Costs are the assumptions in src/cost.py.
fraudTest.csv is not read.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from compare_models import BASE, WEEKS, build, matrices  # noqa: E402

import preprocessing as pp  # noqa: E402
from cost import CostParams, best_threshold, cost_curve, expected_value_alerts  # noqa: E402
from history import HISTORY_FEATURES, add_history_features  # noqa: E402

PARAMS = CostParams()
GRID = np.unique(np.concatenate([np.logspace(-4, -1, 61), np.linspace(0.1, 0.99, 90)]))


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(method, p, y):
    if method == "raw":
        return lambda q: q
    if method == "sigmoid":
        model = LogisticRegression(C=1e6).fit(logit(p), y)
        return lambda q: model.predict_proba(logit(q))[:, 1]
    model = IsotonicRegression(out_of_bounds="clip").fit(p, y)
    return model.predict


def money_lost(y, amt, alert, params):
    missed = amt[(y == 1) & ~alert].sum() * (1 - params.recovery_rate)
    return float(
        missed
        + params.review_cost_per_alert * alert.sum()
        + params.fp_friction_cost * (alert & (y == 0)).sum()
    )


def choose_rule(p, y, amt, params):
    """Cheapest of one fixed threshold or the amount-aware rule, on the given data."""
    best = best_threshold(cost_curve(y, p, amt, params, GRID))
    fixed = float(best["total_cost"])
    by_amount = money_lost(y, amt, expected_value_alerts(p, amt, params), params)
    rule = "amount_aware" if by_amount < fixed else "fixed_threshold"
    return rule, float(best["threshold"]), {"fixed_threshold": fixed, "amount_aware": by_amount}


def alerts_for(rule, cut, p, amt, params):
    return expected_value_alerts(p, amt, params) if rule == "amount_aware" else p >= cut


def describe(y, p, amt, alert):
    fraud = y == 1
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "recall": float(alert[fraud].mean()),
        "precision": float(fraud[alert].mean()),
        "fpr": float(alert[~fraud].mean()),
        "alerts": int(alert.sum()),
        "fraud_dollars_caught": float(amt[fraud & alert].sum() / amt[fraud].sum()),
        "money_lost": money_lost(y, amt, alert, PARAMS),
    }


def main():
    summary = json.loads((ROOT / "results" / "model_comparison.json").read_text())
    name = max(summary, key=lambda n: summary[n]["fold_pr_auc_mean"])

    df = add_history_features(pp.engineer_features(pp.load_raw(ROOT / "data" / "fraudTrain.csv")))
    earlier, final_val = pp.temporal_train_val_split(df, val_weeks=6)
    t = earlier.trans_date_trans_time
    end = t.max()

    fold_p, fold_y, fold_amt = [], [], []
    for i in (3, 2, 1):
        start, stop = end - i * WEEKS, end - (i - 1) * WEEKS
        val = earlier[(t > start) & (t <= stop)]
        Xtr, ytr, Xva, yva = matrices(earlier[t <= start], val, BASE + HISTORY_FEATURES)
        fold_p.append(build(name, summary[name]["params"]).fit(Xtr, ytr).predict_proba(Xva)[:, 1])
        fold_y.append(yva)
        fold_amt.append(val.amt.to_numpy())

    # calibration method: fit on the two older folds, judge on the newest one
    fit_p, fit_y = np.concatenate(fold_p[:2]), np.concatenate(fold_y[:2])
    scores = {}
    for method in ("raw", "sigmoid", "isotonic"):
        q = fit_calibrator(method, fit_p, fit_y)(fold_p[2])
        scores[method] = {
            "brier": float(brier_score_loss(fold_y[2], q)),
            "log_loss": float(log_loss(fold_y[2], np.clip(q, 1e-7, 1 - 1e-7))),
        }
    method = min(scores, key=lambda m: scores[m]["log_loss"])

    p, y, amt = map(np.concatenate, (fold_p, fold_y, fold_amt))
    calibrate = fit_calibrator(method, p, y)
    rule, cut, fold_costs = choose_rule(calibrate(p), y, amt, PARAMS)

    preds = pd.read_parquet(ROOT / "data" / "predictions" / "final_window.parquet")
    y_v, amt_v = preds.is_fraud.to_numpy(), preds.amt.to_numpy()
    q_v = calibrate(preds[name].to_numpy())
    new_alert = alerts_for(rule, cut, q_v, amt_v, PARAMS)
    old_alert = preds.published.to_numpy() >= 0.12

    def differences(i):
        fraud = y_v[i] == 1
        total = amt_v[i][fraud].sum()
        return (
            average_precision_score(y_v[i], q_v[i]) - average_precision_score(y_v[i], preds.published.to_numpy()[i]),
            (amt_v[i][fraud & new_alert[i]].sum() - amt_v[i][fraud & old_alert[i]].sum()) / total,
            money_lost(y_v[i], amt_v[i], new_alert[i], PARAMS) - money_lost(y_v[i], amt_v[i], old_alert[i], PARAMS),
        )

    cards = pd.read_csv(ROOT / "data" / "fraudTrain.csv", usecols=["trans_num", "cc_num"])
    merged = preds[["trans_num"]].merge(cards, on="trans_num", how="left", validate="one_to_one")
    groups = list(merged.groupby("cc_num").indices.values())
    rng = np.random.default_rng(42)
    draws = np.array(
        [differences(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])) for _ in range(1000)]
    )
    point = differences(np.arange(len(y_v)))

    # how much the answer depends on the assumed costs (rule re-chosen on folds each time)
    sensitivity = []
    for review in (2.0, 5.0, 15.0):
        for friction in (0.0, 2.0, 10.0):
            for recovery in (0.0, 0.3):
                params = CostParams(review, friction, recovery)
                r, c, _ = choose_rule(calibrate(p), y, amt, params)
                new = money_lost(y_v, amt_v, alerts_for(r, c, q_v, amt_v, params), params)
                old = money_lost(y_v, amt_v, old_alert, params)
                sensitivity.append({"review": review, "friction": friction, "recovery": recovery,
                                    "rule": r, "new_lost": new, "published_lost": old})

    result = {
        "model": name,
        "costs": PARAMS.__dict__,
        "calibration_on_newest_fold": scores,
        "calibration": method,
        "fold_money_lost": fold_costs,
        "rule": rule,
        "fixed_threshold": cut,
        "final_new": describe(y_v, q_v, amt_v, new_alert),
        "final_published": describe(y_v, preds.published.to_numpy(), amt_v, old_alert),
        "differences": {
            k: {"value": float(point[j]), "ci95": [float(v) for v in np.percentile(draws[:, j], [2.5, 97.5])]}
            for j, k in enumerate(["pr_auc", "fraud_dollars_caught", "money_lost"])
        },
        "sensitivity": sensitivity,
    }
    (ROOT / "results" / "threshold_decision.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "sensitivity"}, indent=1))
    print(pd.DataFrame(sensitivity).round(0).to_string(index=False))


if __name__ == "__main__":
    main()
