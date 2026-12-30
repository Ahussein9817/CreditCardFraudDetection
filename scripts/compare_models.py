"""Tune and compare models with history features on time-ordered folds.

Settings and thresholds are chosen on three 6-week folds that all end before the
published validation window. That window is scored once, at the end, with the
chosen settings. fraudTest.csv is not read.
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("DO_NOT_TRACK", "true")

import mlflow
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import preprocessing as pp  # noqa: E402
import threshold as th  # noqa: E402
from history import HISTORY_FEATURES, add_history_features  # noqa: E402

SEED = 42
WEEKS = pd.Timedelta(weeks=6)
TRIALS = {"random_forest": 8, "xgboost": 30, "lightgbm": 30}
GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
BASE = list(pp.NUMERIC_FEATURES)


def matrices(train_df, val_df, numeric):
    pp.NUMERIC_FEATURES[:] = numeric
    pre = pp.build_preprocessor()
    X_train, y_train = pp.split_X_y(train_df)
    X_val, y_val = pp.split_X_y(val_df)
    return pre.fit_transform(X_train), y_train.to_numpy(), pre.transform(X_val), y_val.to_numpy()


def suggest(name, trial):
    if name == "random_forest":
        return {
            "n_estimators": 100,
            "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [1, 3, 10]),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3]),
            "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
        }
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 30, log=True),
    }
    if name == "xgboost":
        params["max_depth"] = trial.suggest_int("max_depth", 3, 9)
        params["min_child_weight"] = trial.suggest_float("min_child_weight", 1, 20, log=True)
    else:
        params["num_leaves"] = trial.suggest_int("num_leaves", 15, 127)
        params["min_child_samples"] = trial.suggest_int("min_child_samples", 20, 500, log=True)
    return params


def build(name, params):
    common = {"random_state": SEED, "n_jobs": -1}
    if name == "random_forest":
        return RandomForestClassifier(**params, **common)
    if name == "xgboost":
        return XGBClassifier(**params, eval_metric="logloss", **common)
    return LGBMClassifier(**params, subsample_freq=1, verbosity=-1, **common)


def main():
    (ROOT / "data" / "predictions").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("fraud-history-features")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    df = add_history_features(pp.engineer_features(pp.load_raw(ROOT / "data" / "fraudTrain.csv")))
    earlier, final_val = pp.temporal_train_val_split(df, val_weeks=6)
    end = earlier.trans_date_trans_time.max()
    folds = []
    for i in (3, 2, 1):
        start, stop = end - i * WEEKS, end - (i - 1) * WEEKS
        t = earlier.trans_date_trans_time
        folds.append((earlier[t <= start], earlier[(t > start) & (t <= stop)]))
    full = BASE + HISTORY_FEATURES
    data = [matrices(tr, va, full) for tr, va in folds]
    for tr, va in folds:
        print(f"fold: train {len(tr):,}, validate {len(va):,}, frauds {int(va.is_fraud.sum())}", flush=True)

    X_train, y_train, X_val, y_val = matrices(earlier, final_val, full)
    saved = final_val[["trans_num", "amt", "is_fraud"]].reset_index(drop=True)

    # reference: the published model (published features, default settings)
    ref_train, ref_y, ref_val, _ = matrices(earlier, final_val, BASE)
    ref = build("random_forest", {"n_estimators": 100, "class_weight": "balanced"}).fit(ref_train, ref_y)
    saved["published"] = ref.predict_proba(ref_val)[:, 1]

    summary = {}
    for name, n_trials in TRIALS.items():
        def objective(trial, name=name):
            params = suggest(name, trial)
            scores, preds = [], []
            for Xtr, ytr, Xva, yva in data:
                p = build(name, params).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
                scores.append(average_precision_score(yva, p))
                preds.append(p)
            trial.set_user_attr("params", params)
            trial.set_user_attr("folds", [float(s) for s in scores])
            trial.set_user_attr("preds", np.concatenate(preds).tolist())
            with mlflow.start_run(run_name=f"{name}-{trial.number}"):
                mlflow.set_tag("model", name)
                mlflow.log_params(params)
                mlflow.log_metrics({f"pr_auc_fold{i + 1}": s for i, s in enumerate(scores)})
                mlflow.log_metric("pr_auc_mean", float(np.mean(scores)))
            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=n_trials)
        best = study.best_trial
        fold_y = np.concatenate([d[3] for d in data])
        sweep = th.threshold_sweep(fold_y, np.array(best.user_attrs["preds"]), GRID)
        cut = float(th.best_threshold_under_fpr_cap(sweep, 0.005)["threshold"])

        saved[name] = build(name, best.user_attrs["params"]).fit(X_train, y_train).predict_proba(X_val)[:, 1]
        flagged = saved[name].to_numpy() >= cut
        fraud = y_val == 1
        summary[name] = {
            "fold_pr_auc": best.user_attrs["folds"],
            "fold_pr_auc_mean": best.value,
            "params": best.user_attrs["params"],
            "threshold_from_folds": cut,
            "final_pr_auc": float(average_precision_score(y_val, saved[name])),
            "final_recall": float(flagged[fraud].mean()),
            "final_precision": float(fraud[flagged].mean()),
            "final_fpr": float(flagged[~fraud].mean()),
            "final_fraud_dollars_caught": float(saved.amt[fraud & flagged].sum() / saved.amt[fraud].sum()),
        }
        saved.to_parquet(ROOT / "data" / "predictions" / "final_window.parquet", index=False)
        (ROOT / "results" / "model_comparison.json").write_text(json.dumps(summary, indent=2))
        print(name, json.dumps(summary[name], indent=1), flush=True)
    print("published model on final window PR-AUC", average_precision_score(y_val, saved.published), flush=True)


if __name__ == "__main__":
    main()
