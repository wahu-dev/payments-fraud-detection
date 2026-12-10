"""Reason codes for every alert, from LightGBM's own TreeSHAP contributions.

An investigator who opens an alert needs to know WHY it was raised before
deciding to block a payment. LightGBM computes exact SHAP contributions for
each feature (pred_contrib=True): how much each one pushed this transaction's
score up or down, in log-odds. The top positive contributions become the
reasons, written in plain language with the typical genuine value beside them.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

MONEY = {"amount", "orig_balance_before", "dest_balance_before", "dest_amount_prev_24h"}
PERCENT = {"amount_to_orig_balance"}
COUNT = {"dest_prior_txns", "dest_txns_prev_24h", "orig_prior_txns", "hour_of_day",
         "dest_hours_since_first_seen"}


def contributions(model, X: pd.DataFrame) -> pd.DataFrame:
    """Per-feature SHAP contributions in log-odds (the bias column is dropped)."""
    values = model.booster_.predict(X, pred_contrib=True)
    return pd.DataFrame(np.asarray(values)[:, :-1], columns=X.columns, index=X.index)


def merge_columns(contrib: pd.DataFrame, merge: dict) -> pd.DataFrame:
    """Fold duplicate encodings (log_amount) into the feature people recognise (amount)."""
    out = contrib.copy()
    for source, target in merge.items():
        if source in out and target in out:
            out[target] = out[target] + out.pop(source)
    return out


def fmt(feature: str, value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "none"
    if feature in PERCENT:
        return f"{100 * value:.0f}%"
    if feature in MONEY:
        return f"{value:,.0f}"
    if feature in COUNT:
        return f"{value:.0f}"
    return f"{value:.2f}"


def reason_text(feature: str, value, typical, labels: dict, binary: dict) -> str | None:
    """One plain-language reason, or None when it would say nothing useful."""
    if feature in binary:
        yes, no = binary[feature]
        return yes if value == 1 else no
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None                  # e.g. no recipient history: dest_is_new says it
    label = labels.get(feature, feature.replace("_", " "))
    return f"{label}: {fmt(feature, value)} (typical {fmt(feature, typical)})"


def reason_codes(contrib_row: pd.Series, x_row: pd.Series, typical: dict, labels: dict,
                 binary: dict, top: int = 3) -> list[str]:
    """Top features that pushed this score UP, as plain-language reasons."""
    reasons = []
    for feature, value in contrib_row.sort_values(ascending=False).items():
        if value <= 0 or len(reasons) == top:
            break
        text = reason_text(feature, x_row.get(feature), typical.get(feature), labels, binary)
        if text and text not in reasons:
            reasons.append(text)
    return reasons


def feature_influence(contrib: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute contribution per feature: what the model leans on overall."""
    mean_abs = contrib.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"feature": mean_abs.index, "mean_abs_contribution": mean_abs.values,
                         "share": (mean_abs / mean_abs.sum()).values})


def missed_fraud_profile(df: pd.DataFrame, caught: np.ndarray) -> pd.DataFrame:
    """Compare frauds the alert budget caught with those it missed."""
    fraud = df["is_fraud"].to_numpy(int) == 1
    groups = {"caught": fraud & caught, "missed": fraud & ~caught}
    rows = []
    for name, mask in groups.items():
        part = df[mask]
        rows.append({
            "group": name, "frauds": int(mask.sum()),
            "median_amount": float(part["amount"].median()) if len(part) else float("nan"),
            "share_transfer": float(part["is_transfer"].mean()) if len(part) else float("nan"),
            "share_drains_account": float(part["drains_account"].mean()) if len(part) else float("nan"),
            "share_new_recipient": float(part["dest_is_new"].mean()) if len(part) else float("nan"),
            "share_recipient_zero_balance": float(part["dest_zero_balance"].mean()) if len(part) else float("nan"),
            "median_recipient_prior_payments": float(part["dest_prior_txns"].median()) if len(part) else float("nan"),
            "share_night_0_to_6h": float(part["hour_of_day"].between(0, 6).mean()) if len(part) else float("nan"),
            "share_amount_over_1m": float((part["amount"] > 1_000_000).mean()) if len(part) else float("nan"),
        })
    return pd.DataFrame(rows)
