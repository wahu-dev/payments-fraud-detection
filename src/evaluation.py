"""Compare scores the way a fraud operations team would.

Every model is judged on the same days, at the same daily alert budgets:
how many frauds (and how much fraud value) the top-k alerts per day catch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.metrics import budget_summary, ranking_metrics


def evaluate_score(df: pd.DataFrame, score, budget: int) -> dict:
    y, amount, days = df["is_fraud"], df["amount"], df["day"]
    out = ranking_metrics(y, score)
    b = budget_summary(y, score, amount, days, budget)
    out.update({"budget_precision": b["precision"], "budget_recall": b["recall"],
                "budget_value_recall": b["value_recall"], "budget_frauds_caught": b["frauds_caught"],
                "frauds": b["frauds"]})
    return out


def budget_curve(df: pd.DataFrame, scores: dict[str, np.ndarray], budgets: list[int]) -> pd.DataFrame:
    rows = []
    for name, score in scores.items():
        for k in budgets:
            b = budget_summary(df["is_fraud"], score, df["amount"], df["day"], k)
            rows.append({"model": name, "daily_budget": k, "recall": b["recall"],
                         "value_recall": b["value_recall"], "precision": b["precision"]})
    return pd.DataFrame(rows)


def ceiling_recall(df: pd.DataFrame, budget: int) -> float:
    """Best possible recall with k reviews a day: a perfect model reviews only fraud."""
    per_day = df.groupby("day")["is_fraud"].sum()
    caught = np.minimum(per_day, budget).sum()
    return round(float(caught / per_day.sum()), 4) if per_day.sum() else 0.0


def paired_bootstrap_pr_auc(y, score_a, score_b, n: int, seed: int) -> dict:
    """Confidence interval for PR-AUC(a) - PR-AUC(b), resampling transactions."""
    y = np.asarray(y).astype(int)
    a, b = np.asarray(score_a, float), np.asarray(score_b, float)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(average_precision_score(y[idx], a[idx]) - average_precision_score(y[idx], b[idx]))
    diffs = np.array(diffs)
    return {"difference": round(float(average_precision_score(y, a) - average_precision_score(y, b)), 4),
            "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
            "ci_high": round(float(np.percentile(diffs, 97.5)), 4), "resamples": int(len(diffs))}
