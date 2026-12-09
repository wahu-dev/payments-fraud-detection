"""Score transactions with the stage 2 models, exactly as training did."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.model_data import to_matrix

log = logging.getLogger(__name__)
PROBABILISTIC = ("lightgbm", "hybrid")


def model_probability(bundle: dict, df: pd.DataFrame, model: str) -> np.ndarray:
    X = to_matrix(df, bundle["features"])
    if model == "hybrid":
        X = X.assign(anomaly_score=bundle["anomaly"].score(X))
    return bundle[model].predict_proba(X)[:, 1]


def policy_model(bundle: dict) -> str:
    """Money decisions need a probability. Isolation Forest gives a ranking, not a
    probability, so if it won stage 2 the policy uses LightGBM instead (and says so)."""
    champion = bundle["champion"]
    if champion in PROBABILISTIC:
        return champion
    log.warning("Champion %s has no probabilities; the policy uses lightgbm.", champion)
    return "lightgbm"
