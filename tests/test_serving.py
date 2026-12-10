"""Stage 5: the API derives features exactly like training, decides correctly and rejects bad input."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.isotonic import IsotonicRegression

from src.api import app
from src.build_serving import assemble, review_threshold
from src.monitoring import psi
from src.serving import InputError, ScoringService, derive_features, validate

RAW = ["txn_type", "amount", "orig_balance_before", "dest_balance_before", "hour_of_day", "dest_prior_txns",
       "dest_txns_prev_24h", "dest_amount_prev_24h", "dest_hours_since_first_seen", "orig_prior_txns"]
DRAIN = {"txn_type": "TRANSFER", "amount": 900_000.0, "orig_balance_before": 900_000.0,
         "dest_balance_before": 0.0, "hour_of_day": 3, "dest_prior_txns": 0}
NORMAL = {"txn_type": "CASH_OUT", "amount": 2_000.0, "orig_balance_before": 50_000.0,
          "dest_balance_before": 80_000.0, "hour_of_day": 14, "dest_prior_txns": 12,
          "dest_txns_prev_24h": 1, "dest_amount_prev_24h": 3_000.0, "dest_hours_since_first_seen": 200.0}


# ---------- training/serving consistency ----------

def test_api_features_match_the_sql_features_exactly(model_rows, cfg):
    """Rebuild each transaction's raw fields from the model table, derive features the way the
    API does, and compare with what the SQL computed: they must agree for every row."""
    features = cfg["features"]["model_features"]
    for txn_id, row in model_rows.iterrows():
        raw = {k: (None if pd.isna(row[k]) else (row[k].item() if hasattr(row[k], "item") else row[k]))
               for k in RAW}
        raw["dest_is_merchant"] = bool(row["dest_is_merchant"])
        derived = derive_features(validate(raw))
        for f in features:
            expected, got = row[f], derived[f]
            if pd.isna(expected):
                assert pd.isna(got), (txn_id, f)
            else:
                assert got == pytest.approx(float(expected)), (txn_id, f, got, expected)


# ---------- input validation ----------

@pytest.mark.parametrize("change, message", [
    ({"favourite_colour": 3}, "Unknown field"),
    ({"txn_type": "WIRE"}, "txn_type"),
    ({"amount": -5.0}, "cannot be negative"),
    ({"amount": "lots"}, "must be a number"),
    ({"hour_of_day": 25}, "between 0 and 23"),
    ({"dest_is_merchant": "yes"}, "true or false"),
])
def test_bad_input_is_rejected_with_a_clear_message(change, message):
    with pytest.raises(InputError, match=message):
        validate({**DRAIN, **change})


def test_missing_required_field_is_rejected():
    record = {k: v for k, v in DRAIN.items() if k != "amount"}
    with pytest.raises(InputError, match="'amount' is required"):
        validate(record)


def test_new_recipient_has_no_age_even_if_one_is_sent():
    derived = derive_features(validate({**DRAIN, "dest_hours_since_first_seen": 50.0}))
    assert derived["dest_is_new"] == 1 and np.isnan(derived["dest_hours_since_first_seen"])


# ---------- decisions ----------

@pytest.fixture(scope="module")
def serving():
    from src.config import load_config
    cfg = load_config()
    features = cfg["features"]["model_features"]
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(3000):
        fraud = rng.random() < 0.1
        bal = float(rng.uniform(1_000, 1_000_000))
        rec = {"txn_type": "TRANSFER" if rng.random() < 0.5 else "CASH_OUT",
               "amount": bal if fraud else float(rng.uniform(10, bal)), "orig_balance_before": bal,
               "dest_balance_before": 0.0 if fraud else float(rng.uniform(0, 500_000)),
               "hour_of_day": int(rng.integers(0, 24)), "dest_prior_txns": 0 if fraud else int(rng.integers(0, 30))}
        rows.append({**derive_features(validate(rec)), "y": int(fraud)})
    frame = pd.DataFrame(rows)
    model = lgb.LGBMClassifier(n_estimators=60, learning_rate=0.1, verbose=-1, random_state=0)
    model.fit(frame[features], frame["y"])
    p = model.predict_proba(frame[features])[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, frame["y"])
    typical = frame[frame["y"] == 0][features].median().to_dict()
    return assemble(model=model, model_name="lightgbm", features=features, calibrator=calibrator,
                    threshold=10_000.0, typical=typical, explain_cfg=cfg["explain"], example=NORMAL,
                    reference={"score": p, "alerts_per_day": 1.0}, daily_budget=200)


def test_drain_to_new_recipient_is_sent_for_review_with_reasons(serving):
    r = ScoringService(serving).score([DRAIN])[0]
    assert r["decision"] == "review" and r["in_scope"] is True
    assert r["fraud_probability"] > 0.5 and r["expected_loss"] >= 10_000
    assert 1 <= len(r["reasons"]) <= 3


def test_ordinary_cash_out_is_allowed_without_reasons(serving):
    r = ScoringService(serving).score([NORMAL])[0]
    assert r["decision"] == "allow" and r["reasons"] == []


def test_out_of_scope_types_are_allowed_without_scoring(serving):
    r = ScoringService(serving).score([{**NORMAL, "txn_type": "PAYMENT"}])[0]
    assert r["decision"] == "allow" and r["in_scope"] is False and r["fraud_probability"] is None


def test_one_bad_record_fails_the_whole_batch(serving):
    with pytest.raises(InputError):
        ScoringService(serving).score([DRAIN, {**NORMAL, "amount": -1.0}])


def test_review_threshold_is_the_budget_th_alert_of_a_typical_day():
    el = np.array([100, 90, 80, 70, 10, 50, 40, 30, 20, 5.0])
    days = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    # 3rd largest: day 1 -> 80, day 2 -> 30; median of the two = 55
    assert review_threshold(el, days, budget=3) == 55.0


# ---------- API ----------

@pytest.fixture
def client(serving, tmp_path):
    app.state.service = ScoringService(serving)
    app.state.score_log = tmp_path / "scores.jsonl"
    with TestClient(app) as c:
        yield c
    app.state.service = None
    app.state.score_log = None


def test_health_and_example(client):
    assert client.get("/health").json()["status"] == "ok"
    example = client.get("/example").json()
    assert example["txn_type"] == "CASH_OUT"


def test_score_endpoint_and_log(client, tmp_path):
    r = client.post("/score", json={"transaction_id": "t1", **DRAIN})
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == "t1" and body["decision"] == "review"
    assert (tmp_path / "scores.jsonl").read_text().count("\n") == 1


def test_invalid_payload_returns_422(client):
    assert client.post("/score", json={**DRAIN, "txn_type": "WIRE"}).status_code == 422
    assert client.post("/score", json={"amount": 5}).status_code == 422


def test_batch_limit(client):
    assert client.post("/score/batch", json=[NORMAL] * 1001).status_code == 422
    assert len(client.post("/score/batch", json=[NORMAL, DRAIN]).json()) == 2


def test_psi_is_zero_for_identical_data_and_large_for_a_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 5000)
    assert psi(a, a) == pytest.approx(0, abs=1e-9)
    assert psi(a, a + 2) > 0.25
