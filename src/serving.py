"""Score one payment the way the training pipeline did, from raw transaction details.

A payments system does not send model features: it sends the transaction
(type, amount, balances) and, from a feature store, the recipient's recent
history. This service derives every model feature exactly as the SQL in
sql/features/ does, so training and serving cannot drift apart
(tests/test_serving.py checks the two agree, transaction by transaction).

Decision rule: "review" when the expected loss (calibrated fraud probability
x amount) reaches the threshold set on the validation days at the daily alert
budget; otherwise "allow". Types other than TRANSFER and CASH_OUT never carry
fraud in the data, so they are allowed and marked out of scope.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.explain import contributions, merge_columns, reason_codes

IN_SCOPE = {"TRANSFER", "CASH_OUT"}
ALL_TYPES = IN_SCOPE | {"PAYMENT", "CASH_IN", "DEBIT"}
REQUIRED = ["txn_type", "amount", "orig_balance_before", "dest_balance_before"]
OPTIONAL = {"hour_of_day": 12, "dest_prior_txns": 0, "dest_txns_prev_24h": 0, "dest_amount_prev_24h": 0.0,
            "dest_hours_since_first_seen": None, "orig_prior_txns": 0, "dest_is_merchant": False}
NUMERIC = ["amount", "orig_balance_before", "dest_balance_before", "hour_of_day", "dest_prior_txns",
           "dest_txns_prev_24h", "dest_amount_prev_24h", "dest_hours_since_first_seen", "orig_prior_txns"]


class InputError(ValueError):
    """The request cannot be scored as sent; the message says what to fix."""


def _number(name: str, value, allow_none: bool = False) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise InputError(f"'{name}' is required")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError(f"'{name}' must be a number, got {value!r}")
    if math.isnan(value) or math.isinf(value):
        raise InputError(f"'{name}' must be a finite number")
    if value < 0:
        raise InputError(f"'{name}' cannot be negative")
    return float(value)


def validate(record: dict) -> dict:
    """Check one raw transaction and fill optional fields with defaults."""
    unknown = set(record) - set(REQUIRED) - set(OPTIONAL)
    if unknown:
        raise InputError(f"Unknown field(s): {sorted(unknown)}")
    out = {**OPTIONAL, **record}
    txn_type = out["txn_type"]
    if txn_type not in ALL_TYPES:
        raise InputError(f"'txn_type' must be one of {sorted(ALL_TYPES)}, got {txn_type!r}")
    for name in NUMERIC:
        out[name] = _number(name, out.get(name), allow_none=name == "dest_hours_since_first_seen")
    if not 0 <= out["hour_of_day"] <= 23:
        raise InputError("'hour_of_day' must be between 0 and 23")
    if not isinstance(out["dest_is_merchant"], bool):
        raise InputError("'dest_is_merchant' must be true or false")
    return out


def derive_features(r: dict) -> dict:
    """The model features, computed exactly as sql/features/10_model_table.sql does."""
    amount, orig, dest = r["amount"], r["orig_balance_before"], r["dest_balance_before"]
    prior = r["dest_prior_txns"]
    return {
        "is_transfer": int(r["txn_type"] == "TRANSFER"),
        "hour_of_day": r["hour_of_day"],
        "amount": amount,
        "log_amount": math.log1p(amount),
        "orig_balance_before": orig,
        "dest_balance_before": dest,
        "orig_zero_balance": int(orig == 0),
        "dest_zero_balance": int(dest == 0),
        "amount_to_orig_balance": amount / orig if orig > 0 else float("nan"),
        "drains_account": int(orig > 0 and amount >= orig),
        "dest_is_merchant": int(r["dest_is_merchant"]),
        "dest_prior_txns": prior,
        "dest_txns_prev_24h": r["dest_txns_prev_24h"],
        "dest_amount_prev_24h": r["dest_amount_prev_24h"],
        # A recipient never seen before has no age: NULL in SQL, NaN here
        "dest_hours_since_first_seen": (float("nan") if prior == 0 or r["dest_hours_since_first_seen"] is None
                                        else r["dest_hours_since_first_seen"]),
        "dest_is_new": int(prior == 0),
        "orig_prior_txns": r["orig_prior_txns"],
    }


class ScoringService:
    def __init__(self, serving: dict):
        self.serving = serving
        self.model = serving["model"]
        self.features = serving["features"]
        self.model_version = serving["model_version"]

    def _matrix(self, rows: list[dict]) -> pd.DataFrame:
        X = pd.DataFrame(rows)[self.features].astype(float)
        if self.serving["model_name"] == "hybrid":
            X = X.assign(anomaly_score=self.serving["anomaly"].score(X))
        return X

    def score(self, records: list[dict], with_reasons: bool = True) -> list[dict]:
        clean = [validate(r) for r in records]           # fail the whole batch on any bad record
        results: list[dict | None] = [None] * len(clean)
        scope_idx = [i for i, r in enumerate(clean) if r["txn_type"] in IN_SCOPE]
        for i, r in enumerate(clean):
            if i not in set(scope_idx):
                results[i] = {"decision": "allow", "in_scope": False, "fraud_probability": None,
                              "expected_loss": None, "model_version": self.model_version,
                              "reasons": ["Out of scope: fraud occurs only in transfers and cash-outs"]}
        if scope_idx:
            X = self._matrix([derive_features(clean[i]) for i in scope_idx])
            p = self.serving["calibrator"].predict(self.model.predict_proba(X)[:, 1])
            contrib = merge_columns(contributions(self.model, X), self.serving["merge"]) if with_reasons else None
            for row, i in enumerate(scope_idx):
                el = float(p[row] * clean[i]["amount"])
                review = el >= self.serving["review_threshold"]
                reasons = []
                if with_reasons and review:
                    reasons = reason_codes(contrib.iloc[row], X.iloc[row], self.serving["typical"],
                                           self.serving["labels"], self.serving["binary"], self.serving["top_reasons"])
                results[i] = {"decision": "review" if review else "allow", "in_scope": True,
                              "fraud_probability": round(float(p[row]), 5), "expected_loss": round(el, 2),
                              "model_version": self.model_version, "reasons": reasons}
        return results

    def info(self) -> dict:
        s = self.serving
        return {"model_version": s["model_version"], "model": s["model_name"], "created_at": s["created_at"],
                "review_threshold_expected_loss": s["review_threshold"], "daily_alert_budget": s["daily_budget"],
                "required_fields": REQUIRED, "optional_fields": OPTIONAL, "transaction_types": sorted(ALL_TYPES),
                "in_scope_types": sorted(IN_SCOPE), "versions": s["versions"]}
