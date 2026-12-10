"""Stage 4 reason codes and error analysis, checked by hand."""
import math

import numpy as np
import pandas as pd

from src.explain import feature_influence, fmt, merge_columns, missed_fraud_profile, reason_codes, reason_text

LABELS = {"amount": "Amount", "amount_to_orig_balance": "Share of the sender's balance sent",
          "dest_hours_since_first_seen": "Hours since the recipient was first seen"}
BINARY = {"dest_is_new": ["Recipient never seen before", "Recipient seen before"]}


def test_formatting():
    assert fmt("amount", 1234567.8) == "1,234,568"
    assert fmt("amount_to_orig_balance", 1.0) == "100%"
    assert fmt("dest_prior_txns", 3.0) == "3"
    assert fmt("amount", float("nan")) == "none"


def test_reason_text():
    assert reason_text("amount", 5000.0, 200.0, LABELS, BINARY) == "Amount: 5,000 (typical 200)"
    assert reason_text("dest_is_new", 1, 0, LABELS, BINARY) == "Recipient never seen before"
    assert reason_text("dest_is_new", 0, 0, LABELS, BINARY) == "Recipient seen before"
    assert reason_text("dest_hours_since_first_seen", float("nan"), 5, LABELS, BINARY) is None


def test_reason_codes_keep_only_positive_pushes_in_order():
    contrib = pd.Series({"amount": 0.5, "amount_to_orig_balance": 2.0, "dest_is_new": -1.0,
                         "dest_hours_since_first_seen": 0.3})
    x = pd.Series({"amount": 9000.0, "amount_to_orig_balance": 1.0, "dest_is_new": 0,
                   "dest_hours_since_first_seen": float("nan")})
    typical = {"amount": 100.0, "amount_to_orig_balance": 1.6}
    reasons = reason_codes(contrib, x, typical, LABELS, BINARY, top=3)
    # Largest push first; the missing history is skipped; the negative push is never a reason
    assert reasons == ["Share of the sender's balance sent: 100% (typical 160%)", "Amount: 9,000 (typical 100)"]


def test_merge_folds_duplicates_into_one_feature():
    contrib = pd.DataFrame({"amount": [1.0], "log_amount": [0.5], "drains_account": [2.0],
                            "amount_to_orig_balance": [1.0]})
    merged = merge_columns(contrib, {"log_amount": "amount", "drains_account": "amount_to_orig_balance",
                                     "orig_zero_balance": "orig_balance_before"})
    assert list(merged.columns) == ["amount", "amount_to_orig_balance"]
    assert merged.loc[0, "amount"] == 1.5 and merged.loc[0, "amount_to_orig_balance"] == 3.0


def test_feature_influence_shares_sum_to_one():
    contrib = pd.DataFrame({"a": [1.0, -1.0], "b": [0.5, 0.5]})
    inf = feature_influence(contrib).set_index("feature")
    assert math.isclose(inf["share"].sum(), 1.0)
    assert inf.loc["a", "mean_abs_contribution"] == 1.0


def test_missed_fraud_profile():
    df = pd.DataFrame({"is_fraud": [1, 1, 1, 0], "amount": [100.0, 300.0, 50.0, 10.0],
                       "is_transfer": [1, 0, 0, 1], "drains_account": [1, 1, 0, 0], "dest_is_new": [0, 1, 0, 0],
                       "dest_zero_balance": [1, 0, 0, 0], "dest_prior_txns": [2, 0, 5, 1],
                       "hour_of_day": [3, 14, 2, 10]})
    profile = missed_fraud_profile(df, caught=np.array([True, True, False, True])).set_index("group")
    assert profile.loc["caught", "frauds"] == 2 and profile.loc["missed", "frauds"] == 1
    assert profile.loc["caught", "median_amount"] == 200.0
    assert profile.loc["caught", "share_transfer"] == 0.5
    assert profile.loc["missed", "share_night_0_to_6h"] == 1.0
    assert profile.loc["caught", "share_amount_over_1m"] == 0.0
