"""Stage 2 building blocks, checked with small hand-made inputs."""
import numpy as np
import pandas as pd

from src.anomaly import AnomalyScorer
from src.boosting import sample_params
from src.evaluation import budget_curve, ceiling_recall, evaluate_score, paired_bootstrap_pr_auc
from src.model_data import to_matrix
from src.train_models import CANDIDATES


def _df():
    return pd.DataFrame({"is_fraud": [1, 1, 1, 0, 1, 0], "day": [1, 1, 1, 1, 2, 2],
                         "amount": [10.0, 20.0, 30.0, 5.0, 40.0, 5.0]})


def test_ceiling_recall_is_capped_by_daily_budget():
    # Day 1 has 3 frauds, day 2 has 1. With 2 reviews a day: 2 + 1 of 4 = 75%
    assert ceiling_recall(_df(), budget=2) == 0.75
    assert ceiling_recall(_df(), budget=5) == 1.0


def test_evaluate_score_with_a_perfect_ranking():
    df = _df()
    result = evaluate_score(df, score=df["is_fraud"].to_numpy(float), budget=2)
    assert result["pr_auc"] == 1.0
    assert result["budget_frauds_caught"] == 3          # 2 on day 1, 1 on day 2
    assert result["budget_recall"] == 0.75


def test_budget_curve_has_one_row_per_model_and_budget():
    df = _df()
    curve = budget_curve(df, {"a": np.arange(6.0), "b": np.ones(6)}, [1, 2, 3])
    assert len(curve) == 6 and set(curve["model"]) == {"a", "b"}


def test_bootstrap_of_identical_scores_is_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = rng.random(200)
    ci = paired_bootstrap_pr_auc(y, s, s, n=30, seed=1)
    assert ci["difference"] == 0 and ci["ci_low"] == 0 and ci["ci_high"] == 0


def test_anomaly_scorer_ranks_outlier_highest_and_handles_missing():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(0, 1, 500), "b": rng.normal(0, 1, 500)})
    X.loc[3, "b"] = np.nan
    scorer = AnomalyScorer(n_estimators=50, max_samples=128, seed=0).fit(X)
    test = pd.DataFrame({"a": [0.0, 12.0], "b": [0.0, -12.0]})
    s = scorer.score(test)
    assert s[1] > s[0]
    assert np.isfinite(scorer.score(X)).all()


def test_random_search_is_reproducible_and_in_range():
    a = sample_params(np.random.default_rng(7))
    b = sample_params(np.random.default_rng(7))
    assert a == b
    assert 0.02 <= a["learning_rate"] <= 0.15 and 0.6 <= a["subsample"] <= 1.0


def test_to_matrix_keeps_missing_values():
    m = to_matrix(pd.DataFrame({"x": [1, None], "y": ["2", "3"]}), ["x", "y"])
    assert m.dtypes.eq(float).all() and m["x"].isna().sum() == 1


def test_leaky_and_ablation_models_can_never_be_champion():
    assert "leaky_lightgbm" not in CANDIDATES
    assert "no_sender_balance" not in CANDIDATES
