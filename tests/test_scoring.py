"""Live scoring must build the same model input as training."""

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

import api
import preprocessing as pp
from cost import CostParams
from history import HISTORY_FEATURES, add_history_features
from scoring import Scorer


def synthetic(n=120, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2020-01-01")
    return pd.DataFrame({
        "cc_num": rng.choice([1, 2, 3], n),
        "trans_date_trans_time": start + pd.to_timedelta(np.sort(rng.integers(0, 500_000, n)), unit="s"),
        "amt": rng.gamma(2.0, 40.0, n).round(2) + 1,
        "category": rng.choice(["grocery_pos", "shopping_net"], n),
        "merchant": rng.choice(["a", "b", "c"], n),
        "gender": rng.choice(["F", "M"], n),
        "dob": "1980-05-01",
        "lat": 36.0, "long": -86.0, "merch_lat": 36.2, "merch_long": -86.1,
        "city_pop": 5000,
        "is_fraud": rng.integers(0, 2, n),
    })


@pytest.fixture
def scorer(monkeypatch):
    frame = add_history_features(pp.engineer_features(synthetic()))
    monkeypatch.setattr(pp, "NUMERIC_FEATURES", pp.NUMERIC_FEATURES + HISTORY_FEATURES)
    pre = pp.build_preprocessor()
    X = frame[pp.NUMERIC_FEATURES + pp.CATEGORICAL_FEATURES]
    model = XGBClassifier(n_estimators=20, max_depth=3, random_state=0).fit(pre.fit_transform(X), frame.is_fraud)
    return Scorer(pre, model, 1.0, 0.0, CostParams())


def test_one_at_a_time_matches_training_batch(scorer):
    raw = synthetic()
    batch = scorer.probabilities(add_history_features(pp.engineer_features(raw)))
    for i in range(len(raw)):
        row = raw.iloc[i]
        history = raw[raw.cc_num == row.cc_num]  # later rows included on purpose
        got = scorer.score(row.drop("is_fraud").to_dict(), history)
        assert got["probability"] == pytest.approx(batch[i], abs=1e-9), i


def test_endpoint_scores_a_first_transaction(scorer, monkeypatch):
    monkeypatch.setattr(api, "scorer", lambda: scorer)
    row = synthetic(1).drop(columns="is_fraud").iloc[0].to_dict()
    row["trans_date_trans_time"] = row["trans_date_trans_time"].isoformat()
    response = api.score(api.ScoreRequest(transaction=row))
    assert response.history_used == 0
    assert 0 <= response.probability <= 1


def test_request_rejects_a_label_and_a_bad_amount():
    row = synthetic(1).iloc[0].to_dict()  # still carries is_fraud
    with pytest.raises(ValueError):
        api.Transaction(**row)
    row.pop("is_fraud")
    with pytest.raises(ValueError):
        api.Transaction(**{**row, "amt": -5})
