import numpy as np
import pandas as pd
import pytest

from history import HISTORY_FEATURES, add_history_features, features_for_new_transaction


def make(rows):
    return pd.DataFrame(rows, columns=["cc_num", "trans_date_trans_time", "amt", "category", "merchant"])


@pytest.fixture
def random_log():
    rng = np.random.default_rng(0)
    n = 200
    # whole hours over a short span, so windows overlap and some timestamps tie
    times = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="h")
    return make(
        {
            "cc_num": rng.integers(1, 5, n),
            "trans_date_trans_time": times,
            "amt": rng.uniform(1, 500, n).round(2),
            "category": rng.choice(["a", "b", "c"], n),
            "merchant": rng.choice(list("vwxyz"), n),
        }
    )


def test_hand_computed_values():
    df = make(
        [
            (1, "2020-01-01 10:00", 10.0, "food", "m1"),
            (1, "2020-01-01 10:30", 30.0, "food", "m2"),
            (1, "2020-01-03 10:30", 100.0, "travel", "m1"),
            (2, "2020-01-01 10:15", 500.0, "food", "m1"),
        ]
    )
    out = add_history_features(df)
    first, second, third, other = (out.iloc[i] for i in range(4))
    assert first.card_prior_count == 0 and np.isnan(first.amt_to_card_mean)
    assert np.isnan(first.secs_since_prev) and first.new_category == 1
    assert second.amt_to_card_mean == pytest.approx(3.0)
    assert second.txn_count_1h == 1 and second.secs_since_prev == 1800
    assert second.new_category == 0 and second.new_merchant == 1
    assert third.card_prior_count == 2 and third.txn_count_24h == 0 and third.amt_sum_24h == 0
    assert third.amt_zscore == pytest.approx((100 - 20) / np.std([10, 30], ddof=1))
    assert third.new_category == 1 and third.new_merchant == 0
    assert other.card_prior_count == 0  # cards do not share history


def test_matches_a_brute_force_reading_of_the_definitions(random_log):
    out = add_history_features(random_log)
    for _, row in out.iterrows():
        past = out[(out.cc_num == row.cc_num) & (out.trans_date_trans_time < row.trans_date_trans_time)]
        day = past[past.trans_date_trans_time >= row.trans_date_trans_time - pd.Timedelta("24h")]
        hour = past[past.trans_date_trans_time >= row.trans_date_trans_time - pd.Timedelta("1h")]
        assert row.card_prior_count == len(past)
        assert row.txn_count_1h == len(hour)
        assert row.txn_count_24h == len(day)
        assert row.amt_sum_24h == pytest.approx(day.amt.sum())
        assert row.new_category == int(row.category not in set(past.category))
        assert row.new_merchant == int(row.merchant not in set(past.merchant))
        if len(past):
            assert row.amt_to_card_mean == pytest.approx(row.amt / past.amt.mean())


def test_later_transactions_never_change_earlier_features(random_log):
    cutoff = random_log.trans_date_trans_time.median()
    early = random_log.trans_date_trans_time <= cutoff
    full = add_history_features(random_log)[early]
    truncated = add_history_features(random_log[early])
    pd.testing.assert_frame_equal(full[HISTORY_FEATURES], truncated[HISTORY_FEATURES])


def test_scoring_one_transaction_matches_the_batch(random_log):
    ordered = random_log.sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True)
    batch = add_history_features(ordered)
    for i in (0, 57, 120, 199):
        row = ordered.iloc[i]
        history = ordered[ordered.trans_date_trans_time < row.trans_date_trans_time]
        live = features_for_new_transaction(history, row.to_dict())
        for name in HISTORY_FEATURES:
            assert live[name] == pytest.approx(batch.iloc[i][name], nan_ok=True), name
