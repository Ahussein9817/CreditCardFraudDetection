"""Reproduce the published validation numbers, then add history features to the same Random Forest.

Preliminary: one validation window, default settings. fraudTest.csv is not read.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import evaluate as ev  # noqa: E402
import preprocessing as pp  # noqa: E402
import threshold as th  # noqa: E402
import train  # noqa: E402
from history import HISTORY_FEATURES, add_history_features  # noqa: E402


def run(name, numeric, train_df, val_df):
    pp.NUMERIC_FEATURES[:] = numeric
    pre = pp.build_preprocessor()
    X_train, y_train = pp.split_X_y(train_df)
    X_val, y_val = pp.split_X_y(val_df)
    model = train.build_models(class_weighted=True)["Random Forest"]
    start = time.time()
    model.fit(pre.fit_transform(X_train), y_train)
    proba = model.predict_proba(pre.transform(X_val))[:, 1]

    def at(threshold):
        pred = (proba >= threshold).astype(int)
        m = ev.fraud_metrics(y_val, pred, proba)
        fraud = y_val.to_numpy() == 1
        dollars = val_df["amt"].to_numpy()
        return {
            "threshold": float(threshold),
            "precision": float(m["precision"]),
            "recall": float(m["recall"]),
            "fpr": float(m["fpr"]),
            "fraud_dollars_caught": float(dollars[fraud & (pred == 1)].sum() / dollars[fraud].sum()),
        }

    grid = np.round(np.arange(0.01, 1.00, 0.01), 2)
    best = th.best_threshold_under_fpr_cap(th.threshold_sweep(y_val, proba, grid), 0.005)
    result = {
        "pr_auc": float(average_precision_score(y_val, proba)),
        "at_published_threshold": at(0.12),
        "at_own_threshold": at(best["threshold"]),
        "fit_seconds": round(time.time() - start),
    }
    print(name, json.dumps(result, indent=1), flush=True)
    return result


def main():
    start = time.time()
    df = add_history_features(pp.engineer_features(pp.load_raw(ROOT / "data" / "fraudTrain.csv")))
    print(f"features built for {len(df):,} rows in {time.time() - start:.0f}s", flush=True)
    train_df, val_df = pp.temporal_train_val_split(df, val_weeks=6)
    print(len(train_df), len(val_df), flush=True)
    base = list(pp.NUMERIC_FEATURES)
    results = {
        "published_features": run("published_features", base, train_df, val_df),
        "with_history": run("with_history", base + HISTORY_FEATURES, train_df, val_df),
    }
    (ROOT / "results" / "first_look_history.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
