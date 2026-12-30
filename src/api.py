"""HTTP scoring endpoint. The data and model are a simulation, not a bank system.

Run locally:  uvicorn api:app --app-dir src
"""

import os
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from scoring import HISTORY_COLUMNS, Scorer

ARTIFACTS = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "service" / "artifacts"))


class PastTransaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    trans_date_trans_time: datetime
    amt: float = Field(gt=0)
    category: str = Field(max_length=100)
    merchant: str = Field(max_length=200)


class Transaction(PastTransaction):
    cc_num: int
    gender: str = Field(max_length=1)
    dob: date
    lat: float = Field(ge=-90, le=90)
    long: float = Field(ge=-180, le=180)
    merch_lat: float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)
    city_pop: int = Field(ge=0)


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction: Transaction
    history: list[PastTransaction] = Field(default_factory=list, max_length=20_000)


class ScoreResponse(BaseModel):
    probability: float
    alert: bool
    expected_loss: float
    history_used: int


app = FastAPI(title="Fraud scoring (simulated data)")


@lru_cache
def scorer() -> Scorer:
    return Scorer.load(ARTIFACTS)


@app.get("/health")
def health() -> dict:
    scorer()
    return {"status": "ok"}


@app.post("/score")
def score(request: ScoreRequest) -> ScoreResponse:
    # times without a timezone, as in the training data
    def naive(item):
        row = item.model_dump()
        row["trans_date_trans_time"] = row["trans_date_trans_time"].replace(tzinfo=None)
        return row

    history = pd.DataFrame([naive(h) for h in request.history], columns=HISTORY_COLUMNS[1:])
    return ScoreResponse(**scorer().score(naive(request.transaction), history))
