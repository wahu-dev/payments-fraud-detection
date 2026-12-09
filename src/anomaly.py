"""Unsupervised anomaly detection with Isolation Forest.

Why include a model that ignores the labels? Fraud labels arrive late (after
a customer complains) and only cover fraud patterns already seen. An anomaly
score flags transactions that are simply unusual, so it can catch a NEW kind
of fraud. Stage 2 measures it alone and as an extra feature for LightGBM.

Isolation Forest isolates points with random splits: unusual points need fewer
splits. It is fitted on the training days WITHOUT labels, as it would be in
production.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class AnomalyScorer:
    def __init__(self, n_estimators: int = 200, max_samples: int = 512, seed: int = 42):
        self.forest = IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                                      random_state=seed, n_jobs=-1)
        self.fill_values_: pd.Series | None = None
        self.columns_: list[str] | None = None

    def _prepare(self, X: pd.DataFrame) -> np.ndarray:
        # Isolation Forest cannot take NaN: fill with the training median
        return X[self.columns_].fillna(self.fill_values_).to_numpy(dtype=float)

    def fit(self, X: pd.DataFrame) -> "AnomalyScorer":
        self.columns_ = list(X.columns)
        self.fill_values_ = X.median(numeric_only=True).fillna(0.0)
        self.forest.fit(self._prepare(X))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Higher = more unusual."""
        return -self.forest.score_samples(self._prepare(X))
