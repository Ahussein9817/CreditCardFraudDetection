"""Save the frozen model for serving, then check it reproduces the validation result.

Trains on the same rows as the model judged by scripts/test_once.py. fraudTest.csv
is not read.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from compare_models import BASE, WEEKS, build  # noqa: E402
from decide_threshold import logit, money_lost  # noqa: E402

import preprocessing as pp  # noqa: E402
from cost import CostParams, expected_value_alerts  # noqa: E402
from history import HISTORY_FEATURES, add_history_features  # noqa: E402
from scoring import Scorer  # noqa: E402

OUT = ROOT / "service" / "artifacts"


def main():
    frozen = json.loads((ROOT / "results" / "frozen_before_test.json").read_text())
    if frozen["calibration"] != "sigmoid" or frozen["rule"] != "amount_aware":
        sys.exit("The serving code supports sigmoid calibration with the amount-aware rule only.")
    name, params = frozen["model"], frozen["params"]
    pp.NUMERIC_FEATURES[:] = BASE + HISTORY_FEATURES
    columns = pp.NUMERIC_FEATURES + pp.CATEGORICAL_FEATURES

    df = add_history_features(pp.engineer_features(pp.load_raw(ROOT / "data" / "fraudTrain.csv")))
    earlier, final_val = pp.temporal_train_val_split(df, val_weeks=6)
    t = earlier.trans_date_trans_time
    end = t.max()

    def fit(train):
        pre = pp.build_preprocessor()
        model = build(name, params).fit(pre.fit_transform(train[columns]), train.is_fraud)
        return pre, model

    def predict(pre, model, rows):
        return model.predict_proba(pre.transform(rows[columns]))[:, 1]

    fold_p, fold_y = [], []
    for i in (3, 2, 1):
        start, stop = end - i * WEEKS, end - (i - 1) * WEEKS
        val = earlier[(t > start) & (t <= stop)]
        fold_p.append(predict(*fit(earlier[t <= start]), val))
        fold_y.append(val.is_fraud.to_numpy())
    sigmoid = LogisticRegression(C=1e6).fit(logit(np.concatenate(fold_p)), np.concatenate(fold_y))

    pre, model = fit(earlier)
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(pre, OUT / "preprocessor.joblib")
    model.save_model(OUT / "model.json")
    (OUT / "config.json").write_text(json.dumps({
        "slope": float(sigmoid.coef_[0, 0]),
        "intercept": float(sigmoid.intercept_[0]),
        "costs": frozen["costs"],
    }, indent=2))

    # the saved files must give the same money lost as the decision run
    scorer = Scorer.load(OUT)
    p = scorer.probabilities(final_val)
    amt, y = final_val.amt.to_numpy(), final_val.is_fraud.to_numpy()
    costs = CostParams(**frozen["costs"])
    got = money_lost(y, amt, expected_value_alerts(p, amt, costs), costs)
    want = json.loads((ROOT / "results" / "threshold_decision.json").read_text())["final_new"]["money_lost"]
    print(f"money lost on validation: saved model {got:.2f}, decision run {want:.2f}")

    # scoring one transaction at a time must give the batch answer
    sample = final_val.sample(200, random_state=42)
    worst = 0.0
    for index, row in sample.iterrows():
        card = df[(df.cc_num == row.cc_num) & (df.trans_date_trans_time < row.trans_date_trans_time)]
        single = scorer.score(row.to_dict(), card)["probability"]
        worst = max(worst, abs(single - p[final_val.index.get_loc(index)]))
    print(f"largest batch vs one-at-a-time probability gap over {len(sample)} rows: {worst:.2e}")


if __name__ == "__main__":
    main()
