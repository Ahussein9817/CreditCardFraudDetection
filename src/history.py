"""Cardholder history features.

Every feature for a transaction uses only transactions on the same card with a
strictly earlier timestamp, so the same values can be computed at scoring time.
Fraud labels are never used: a real system would not know them yet.
"""

import numpy as np
import pandas as pd

CARD = "cc_num"
TIME = "trans_date_trans_time"

HISTORY_FEATURES = [
    "card_prior_count",
    "amt_to_card_mean",
    "amt_zscore",
    "txn_count_1h",
    "txn_count_24h",
    "amt_sum_24h",
    "secs_since_prev",
    "new_category",
    "new_merchant",
]


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df`, in its original row order, with HISTORY_FEATURES added.

    `df` must hold each card's full history: compute on train and test together,
    then slice. Features that need a past transaction are NaN on a card's first one.
    """
    out = df.copy()
    out[TIME] = pd.to_datetime(out[TIME])
    order = out.reset_index(drop=True).sort_values([CARD, TIME], kind="stable").index.to_numpy()
    s = out.iloc[order][[CARD, TIME, "amt", "category", "merchant"]].reset_index(drop=True)
    by_card = s.set_index(TIME).groupby(CARD, sort=True)["amt"]

    def window(span: str, how: str) -> np.ndarray:
        return getattr(by_card.rolling(span, closed="left"), how)().to_numpy()

    feats = pd.DataFrame(index=s.index)
    everything = "36500D"
    count = np.nan_to_num(window(everything, "count"))
    mean = window(everything, "mean")
    std = window(everything, "std")
    feats["card_prior_count"] = count
    feats["amt_to_card_mean"] = s["amt"] / mean
    feats["amt_zscore"] = (s["amt"] - mean) / np.where(std > 0, std, np.nan)
    feats["txn_count_1h"] = np.nan_to_num(window("1h", "count"))
    feats["txn_count_24h"] = np.nan_to_num(window("24h", "count"))
    feats["amt_sum_24h"] = np.nan_to_num(window("24h", "sum"))

    times = s[[CARD, TIME]].drop_duplicates()
    times = times.assign(prev=times.groupby(CARD)[TIME].shift())
    prev = s[[CARD, TIME]].merge(times, on=[CARD, TIME], how="left")["prev"]
    feats["secs_since_prev"] = (s[TIME] - prev).dt.total_seconds()

    for column, name in (("category", "new_category"), ("merchant", "new_merchant")):
        first_seen = s.groupby([CARD, column])[TIME].transform("min")
        feats[name] = (s[TIME] <= first_seen).astype(int)

    for name in HISTORY_FEATURES:
        values = np.empty(len(out), dtype=float)
        values[order] = feats[name].to_numpy(dtype=float)
        out[name] = values
    return out


def features_for_new_transaction(history: pd.DataFrame, transaction: dict) -> dict:
    """Features for one incoming transaction, given that card's earlier rows.

    Serving calls the same code as training, so the two cannot drift apart.
    """
    past = history[history[CARD] == transaction[CARD]]
    rows = pd.concat([past, pd.DataFrame([transaction])], ignore_index=True)
    rows[TIME] = pd.to_datetime(rows[TIME])
    last = add_history_features(rows).iloc[-1]
    return {name: float(last[name]) for name in HISTORY_FEATURES}
