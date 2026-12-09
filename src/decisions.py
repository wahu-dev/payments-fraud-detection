"""Turn fraud probabilities into alert decisions with a money value.

Two questions a fraud operations lead asks:
  1. Which transactions should my team review today? Ranking by probability
     finds the most frauds; ranking by EXPECTED LOSS (probability x amount)
     protects the most money. Both are measured here.
  2. How big should the team be? The marginal value of one more daily review
     (fraud value stopped per extra alert) answers this with little dependence
     on the cost assumptions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.metrics import top_k_per_day


def fit_calibrator(p_valid, y_valid) -> IsotonicRegression:
    """Isotonic calibration fitted on the validation days (never the test days)."""
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
        np.asarray(p_valid, float), np.asarray(y_valid, int))


def expected_calibration_error(y, p, bins: int = 10) -> float:
    """Average gap between predicted and observed fraud rate, weighted by bin size.
    Bins are quantiles, because almost all probabilities are close to zero."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    gap = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            gap += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(gap)


def reliability_table(y, p, bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y": np.asarray(y, int), "p": np.asarray(p, float)})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False)
    out = frame.groupby("bin").agg(transactions=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    return out.reset_index()


def ranking_score(p, amount, strategy: str) -> np.ndarray:
    p = np.asarray(p, float)
    if strategy == "probability":
        return p
    if strategy == "expected_loss":
        return p * np.asarray(amount, float)
    raise ValueError(f"Unknown strategy: {strategy}")


def policy_at_budget(df: pd.DataFrame, p, budget: int, cfg: dict, strategy: str) -> dict:
    """Review the top `budget` transactions per day by the strategy's score."""
    y = df["is_fraud"].to_numpy(int)
    amount = df["amount"].to_numpy(float)
    alerts = top_k_per_day(ranking_score(p, amount, strategy), df["day"], budget)
    caught = alerts & (y == 1)
    false_alerts = alerts & (y == 0)
    value_caught = float(amount[caught].sum())
    value_stopped = cfg["stop_rate"] * value_caught
    review = cfg["review_cost"] * int(alerts.sum())
    friction = cfg["friction_cost"] * int(false_alerts.sum())
    n_days = int(df["day"].nunique())
    return {
        "strategy": strategy, "daily_budget": budget, "alerts": int(alerts.sum()),
        "frauds_caught": int(caught.sum()), "frauds": int(y.sum()),
        "recall": round(caught.sum() / y.sum(), 4) if y.sum() else 0.0,
        "value_recall": round(value_caught / amount[y == 1].sum(), 4) if y.sum() else 0.0,
        "value_stopped": round(value_stopped, 0), "review_cost": review, "friction_cost": friction,
        "net_value": round(value_stopped - review - friction, 0),
        "net_value_per_day": round((value_stopped - review - friction) / n_days, 0),
    }


def policy_table(df: pd.DataFrame, p, budgets: list[int], cfg: dict) -> pd.DataFrame:
    rows = [policy_at_budget(df, p, k, cfg, s) for s in ("probability", "expected_loss") for k in budgets]
    table = pd.DataFrame(rows)
    # Marginal value: extra fraud value stopped per extra alert, moving up from the previous budget
    table["marginal_value_per_alert"] = (
        table.groupby("strategy")["value_stopped"].diff() / table.groupby("strategy")["alerts"].diff()
    ).round(0)
    return table


def best_budget(table: pd.DataFrame, strategy: str) -> dict:
    part = table[table["strategy"] == strategy]
    return part.loc[part["net_value"].idxmax()].to_dict()
