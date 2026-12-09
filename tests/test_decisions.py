"""Stage 3 money logic, checked by hand."""
import numpy as np
import pandas as pd
import pytest

from src.decisions import (best_budget, expected_calibration_error, fit_calibrator, policy_at_budget,
                           policy_table, ranking_score)

CFG = {"review_cost": 10, "friction_cost": 5, "stop_rate": 0.5}


def _df():
    # Day 1: a small likely fraud and a huge less-likely fraud. Day 2: one genuine payment.
    return pd.DataFrame({"is_fraud": [1, 1, 0, 0], "amount": [100.0, 10_000.0, 50.0, 70.0], "day": [1, 1, 1, 2]})


P = np.array([0.9, 0.3, 0.1, 0.2])


def test_expected_loss_ranks_the_big_fraud_first():
    s = ranking_score(P, _df()["amount"], "expected_loss")
    assert s.argmax() == 1                                   # 0.3 x 10,000 beats 0.9 x 100
    assert ranking_score(P, _df()["amount"], "probability").argmax() == 0


def test_policy_money_with_one_review_a_day():
    by_prob = policy_at_budget(_df(), P, 1, CFG, "probability")
    # Reviews txn 0 (fraud, 100) on day 1 and txn 3 (genuine) on day 2
    assert by_prob["frauds_caught"] == 1 and by_prob["alerts"] == 2
    assert by_prob["value_stopped"] == 50                    # 0.5 x 100
    assert by_prob["net_value"] == 50 - 2 * 10 - 1 * 5
    by_loss = policy_at_budget(_df(), P, 1, CFG, "expected_loss")
    assert by_loss["value_stopped"] == 5_000                 # 0.5 x 10,000
    assert by_loss["value_recall"] == round(10_000 / 10_100, 4)


def test_marginal_value_and_best_budget():
    table = policy_table(_df(), P, [1, 2], CFG)
    prob = table[table["strategy"] == "probability"].reset_index(drop=True)
    # Budget 2 adds the 10,000 fraud: +5,000 stopped for one extra alert (day 2 has only one row)
    assert prob.loc[1, "marginal_value_per_alert"] == 5_000
    assert best_budget(table, "probability")["daily_budget"] == 2


def test_calibration_error_is_small_for_honest_probabilities():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.2, 20_000)
    y = rng.random(20_000) < p
    assert expected_calibration_error(y, p) < 0.01
    assert expected_calibration_error(y, np.clip(p * 3, 0, 1)) > 0.05


def test_calibrator_maps_into_zero_one():
    cal = fit_calibrator([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    out = cal.predict([-1.0, 0.5, 2.0])
    assert out.min() >= 0 and out.max() <= 1


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        ranking_score(P, _df()["amount"], "gut_feeling")
