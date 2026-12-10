"""Real-time payments fraud scoring API.

    uvicorn src.api:app --port 8000
    then open http://127.0.0.1:8000/docs for interactive documentation.

Endpoints
  GET  /health        is the model loaded, and which version
  GET  /model-info    accepted fields, review threshold, library versions
  GET  /example       a typical genuine transfer to start from (edit and send to /score)
  POST /score         one payment -> review/allow, fraud probability, expected loss, reasons
  POST /score/batch   up to 1,000 payments

Every scored payment is appended to a JSON-lines log (SCORE_LOG) with its score
and the monitored fields, for `python -m src.monitor --from-log`. Account
numbers are never sent to or stored by the API: only the caller's reference.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import joblib
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.serving import InputError, ScoringService

log = logging.getLogger("api")
MAX_BATCH = 1000
_log_lock = threading.Lock()


class Payment(BaseModel):
    transaction_id: Optional[str] = Field(None, description="Your reference for this payment (optional)")
    txn_type: str = Field(..., description="TRANSFER, CASH_OUT, PAYMENT, CASH_IN or DEBIT")
    amount: float
    orig_balance_before: float = Field(..., description="Sender's balance before the payment")
    dest_balance_before: float = Field(..., description="Recipient's balance before the payment")
    hour_of_day: Optional[int] = Field(None, description="0-23")
    dest_prior_txns: Optional[int] = Field(None, description="Payments the recipient received before this hour")
    dest_txns_prev_24h: Optional[int] = Field(None, description="Payments the recipient received in the previous 24 hours")
    dest_amount_prev_24h: Optional[float] = Field(None, description="Money the recipient received in the previous 24 hours")
    dest_hours_since_first_seen: Optional[float] = Field(None, description="Hours since the recipient was first seen")
    orig_prior_txns: Optional[int] = Field(None, description="Earlier transactions by the sender")
    dest_is_merchant: Optional[bool] = None

    model_config = {"json_schema_extra": {"examples": [{
        "transaction_id": "demo-001", "txn_type": "TRANSFER", "amount": 1250000, "orig_balance_before": 1250000,
        "dest_balance_before": 0, "hour_of_day": 3, "dest_prior_txns": 0, "dest_txns_prev_24h": 0,
        "dest_amount_prev_24h": 0, "orig_prior_txns": 0, "dest_is_merchant": False}]}}

    def record(self) -> dict:
        return {k: v for k, v in self.model_dump().items() if k != "transaction_id" and v is not None}


class Decision(BaseModel):
    transaction_id: Optional[str]
    decision: Literal["review", "allow"]
    in_scope: bool = Field(..., description="False for payment types that never carry fraud in the data")
    fraud_probability: Optional[float] = Field(None, description="Calibrated probability of fraud")
    expected_loss: Optional[float] = Field(None, description="Fraud probability x amount")
    reasons: list[str] = Field(..., description="Top factors behind a review decision")
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "service", None) is None:
        path = Path(os.getenv("MODEL_PATH", "models/serving_bundle.joblib"))
        if path.exists():
            app.state.service = ScoringService(joblib.load(path))
            log.info("Loaded model %s from %s", app.state.service.model_version, path)
        else:
            app.state.service = None
            log.error("No serving bundle at %s. Run `python -m src.build_serving`.", path)
    if getattr(app.state, "score_log", None) is None:
        app.state.score_log = Path(os.getenv("SCORE_LOG", "logs/scores.jsonl"))
    yield


app = FastAPI(
    title="Real-time payments fraud scoring API",
    description="Review or allow each transfer before the money moves, with a calibrated fraud probability, "
                "the expected loss and plain-language reasons. LightGBM with TreeSHAP reason codes.",
    version="1.0.0",
    lifespan=lifespan,
)


def _service(request: Request) -> ScoringService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run `python -m src.build_serving`.")
    return service


def _log(request: Request, payloads: list[Payment], results: list[dict]) -> None:
    path: Path = request.app.state.score_log
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _log_lock, open(path, "a", encoding="utf-8") as f:
        for p, r in zip(payloads, results):
            f.write(json.dumps({"scored_at": now, "transaction_id": p.transaction_id, **p.record(),
                                "score": r["fraud_probability"], "decision": r["decision"],
                                "model_version": r["model_version"]}) + "\n")


def _score(request: Request, payloads: list[Payment]) -> list[Decision]:
    service = _service(request)
    try:
        results = service.score([p.record() for p in payloads])
    except InputError as err:
        raise HTTPException(status_code=422, detail=str(err)) from None
    _log(request, payloads, results)
    return [Decision(transaction_id=p.transaction_id, **r) for p, r in zip(payloads, results)]


@app.get("/health")
def health(request: Request) -> dict:
    service = getattr(request.app.state, "service", None)
    return {"status": "ok" if service else "model not loaded",
            "model_version": service.model_version if service else None}


@app.get("/model-info")
def model_info(request: Request) -> dict:
    return _service(request).info()


@app.get("/example", response_model=Payment)
def example(request: Request) -> Payment:
    return Payment(transaction_id="typical-transfer", **_service(request).serving["example"])


@app.post("/score", response_model=Decision)
def score(request: Request, payload: Payment) -> Decision:
    return _score(request, [payload])[0]


@app.post("/score/batch", response_model=list[Decision])
def score_batch(request: Request, payloads: list[Payment]) -> list[Decision]:
    if len(payloads) > MAX_BATCH:
        raise HTTPException(status_code=422, detail=f"At most {MAX_BATCH} payments per batch.")
    return _score(request, payloads)
