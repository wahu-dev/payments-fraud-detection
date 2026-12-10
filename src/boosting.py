"""LightGBM with a seeded random search, early stopping on the validation days.

Choices worth defending:
  * Early stopping uses log loss, so trees keep refining the probabilities;
    model selection uses PR-AUC (average precision), the metric that matters
    at 0.16% fraud. ROC-AUC barely moves between models.
  * No class re-weighting: stage 3 multiplies the fraud probability by the
    amount at risk, so the probabilities must stay honest. Imbalance is
    handled in the metrics and the alert budget instead.
  * Random search over conservative ranges is enough here and needs no extra
    dependency. The credit project shows Optuna; this one keeps it simple.
"""
from __future__ import annotations

import inspect
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

log = logging.getLogger(__name__)


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "learning_rate": float(np.exp(rng.uniform(np.log(0.02), np.log(0.15)))),
        "num_leaves": int(rng.choice([15, 31, 63, 127])),
        "min_child_samples": int(rng.choice([50, 100, 200, 500])),
        "subsample": float(rng.uniform(0.6, 1.0)),
        "colsample_bytree": float(rng.uniform(0.5, 1.0)),
        "reg_lambda": float(np.exp(rng.uniform(np.log(1e-3), np.log(10.0)))),
    }


def make_model(params: dict, n_estimators: int, seed: int):
    return lgb.LGBMClassifier(n_estimators=n_estimators, subsample_freq=1, random_state=seed,
                              n_jobs=-1, verbose=-1, **params)


def _eval_args(X_va, y_va) -> dict:
    """Newer LightGBM takes eval_X/eval_y and deprecates eval_set."""
    if "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters:
        return {"eval_X": X_va, "eval_y": y_va}
    return {"eval_set": [(X_va, y_va)]}


def fit_early_stopping(params, X_tr, y_tr, X_va, y_va, seed, max_estimators, patience):
    model = make_model(params, max_estimators, seed)
    # Stop on log loss: it keeps improving while probabilities sharpen. Stopping on
    # PR-AUC can halt after 1-6 trees on easy data, leaving coarse, tied scores.
    model.fit(X_tr, y_tr,
              callbacks=[lgb.early_stopping(patience, verbose=False)], **_eval_args(X_va, y_va))
    return model, int(model.best_iteration_ or max_estimators)


def tune(X_tr, y_tr, X_va, y_va, *, n_trials: int, seed: int, max_estimators: int, patience: int,
         name: str = "lightgbm") -> dict:
    """Try n_trials random configurations; keep the best validation PR-AUC."""
    rng = np.random.default_rng(seed)
    best, trials = None, []
    for i in range(n_trials):
        params = sample_params(rng)
        model, n_trees = fit_early_stopping(params, X_tr, y_tr, X_va, y_va, seed, max_estimators, patience)
        pr = float(average_precision_score(y_va, model.predict_proba(X_va)[:, 1]))
        trials.append({"trial": i, "valid_pr_auc": round(pr, 4), "n_trees": n_trees, **params})
        log.info("%s trial %d/%d: validation PR-AUC %.4f with %d trees", name, i + 1, n_trials, pr, n_trees)
        if best is None or pr > best["valid_pr_auc"]:
            best = {"params": params, "n_trees": n_trees, "valid_pr_auc": pr, "model": model}
    best["trials"] = trials
    return best


def feature_importance(model, columns: list[str]) -> pd.DataFrame:
    gain = model.booster_.feature_importance(importance_type="gain")
    imp = pd.DataFrame({"feature": columns, "gain": [float(g) for g in gain]})
    imp["share"] = imp["gain"] / (imp["gain"].sum() or 1.0)
    return imp.sort_values("gain", ascending=False).reset_index(drop=True)
