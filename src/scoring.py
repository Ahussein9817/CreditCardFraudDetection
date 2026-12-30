"""Score one transaction with the saved model.

Features come from the same functions used in training, so serving cannot drift.
The caller supplies the card's earlier transactions; nothing is stored here.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

import preprocessing as pp
from cost import CostParams, expected_value_alerts
from history import CARD, HISTORY_FEATURES, TIME, features_for_new_transaction

HISTORY_COLUMNS = [CARD, TIME, "amt", "category", "merchant"]


@dataclass
class Scorer:
    preprocessor: object
    model: XGBClassifier
    slope: float
    intercept: float
    costs: CostParams

    @classmethod
    def load(cls, directory) -> "Scorer":
        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        model = XGBClassifier()
        model.load_model(directory / "model.json")
        return cls(
            joblib.load(directory / "preprocessor.joblib"),
            model,
            config["slope"],
            config["intercept"],
            CostParams(**config["costs"]),
        )

    def probabilities(self, rows: pd.DataFrame) -> np.ndarray:
        """Calibrated fraud probabilities for rows that already have every feature."""
        matrix = self.preprocessor.transform(rows[list(self.preprocessor.feature_names_in_)])
        raw = np.clip(self.model.predict_proba(matrix)[:, 1].astype(float), 1e-7, 1 - 1e-7)
        z = self.slope * np.log(raw / (1 - raw)) + self.intercept
        return 1 / (1 + np.exp(-z))

    def score(self, transaction: dict, history: pd.DataFrame) -> dict:
        """`history` holds this card's earlier transactions (may be empty)."""
        current = {**transaction, TIME: pd.Timestamp(transaction[TIME])}
        past = history.reindex(columns=HISTORY_COLUMNS).assign(**{CARD: current[CARD]})
        past[TIME] = pd.to_datetime(past[TIME])
        past = past[past[TIME] < current[TIME]]
        if past.empty:
            past = pd.DataFrame(columns=HISTORY_COLUMNS)
        features = features_for_new_transaction(past, {k: current[k] for k in HISTORY_COLUMNS})
        row = pp.engineer_features(pd.DataFrame([current])).assign(**{n: features[n] for n in HISTORY_FEATURES})
        probability = float(self.probabilities(row)[0])
        amount = float(current["amt"])
        return {
            "probability": probability,
            "alert": bool(expected_value_alerts(probability, amount, self.costs)),
            "expected_loss": probability * amount * (1 - self.costs.recovery_rate),
            "history_used": int(len(past)),
        }
