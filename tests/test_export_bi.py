"""Dashboard export: outcomes and daily totals, checked by hand."""
import numpy as np
import pandas as pd

from src.export_bi import daily_facts

POLICY = {"stop_rate": 0.5, "review_cost": 10}


def _scored():
    return pd.DataFrame({
        "txn_id": [1, 2, 3, 4, 5], "day": [14, 14, 14, 15, 15],
        "txn_type": ["TRANSFER", "TRANSFER", "CASH_OUT", "TRANSFER", "TRANSFER"],
        "amount": [100.0, 50.0, 30.0, 200.0, 10.0], "is_fraud": [1, 0, 1, 1, 0], "alerted": [1, 1, 0, 0, 0]})


def test_daily_facts_counts_and_money():
    d = daily_facts(_scored(), POLICY).set_index(["day", "txn_type"])
    row = d.loc[(14, "TRANSFER")]
    assert row["transactions"] == 2 and row["frauds"] == 1 and row["alerts"] == 2
    assert row["frauds_caught"] == 1 and row["false_alerts"] == 1
    assert row["value_caught"] == 100 and row["value_stopped"] == 50 and row["review_cost"] == 20
    missed = d.loc[(14, "CASH_OUT")]
    assert missed["frauds"] == 1 and missed["frauds_caught"] == 0 and missed["fraud_value"] == 30
    assert d["transactions"].sum() == 5
