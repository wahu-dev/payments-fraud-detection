"""Package everything the API needs into one versioned file.

    python -m src.build_serving            # after src.train_models and src.alert_policy
    python -m src.build_serving --sample   # CI

Creates models/serving_bundle.joblib (model, calibrator, review threshold,
reason-code settings, typical values, drift reference) and
models/serving_requirements.txt (exact library versions, for the Docker image:
pickled models can fail or silently change predictions under other versions).
"""
from __future__ import annotations

import argparse
import logging
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, project_path
from src.metrics import top_k_per_day
from src.model_data import load_frame, split_frames, to_matrix
from src.scoring import model_probability, policy_model

log = logging.getLogger("build_serving")
SERVING_PACKAGES = ["numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "lightgbm", "joblib", "pyyaml",
                    "fastapi", "uvicorn", "pydantic"]
REFERENCE_SIZE = 50_000
EXAMPLE_FIELDS = ["amount", "orig_balance_before", "dest_balance_before", "hour_of_day", "dest_prior_txns",
                  "dest_txns_prev_24h", "dest_amount_prev_24h", "dest_hours_since_first_seen", "orig_prior_txns"]


def review_threshold(expected_loss: np.ndarray, days, budget: int) -> float:
    """Expected loss of the budget-th alert of each day, median over days: a per-transaction
    cut-off that, on typical days, sends about `budget` alerts to the team."""
    frame = pd.DataFrame({"el": expected_loss, "day": np.asarray(days)})
    kth = frame.groupby("day")["el"].apply(lambda s: s.nlargest(budget).min() if len(s) >= budget else s.min())
    return float(kth.median())


def log_odds(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def package_versions() -> dict:
    out = {}
    for pkg in SERVING_PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            log.warning("%s is not installed; it will be unpinned", pkg)
    return out


def assemble(*, model, model_name: str, features: list[str], calibrator, threshold: float, typical: dict,
             explain_cfg: dict, example: dict, reference: dict, daily_budget: int, anomaly=None) -> dict:
    created = datetime.now(timezone.utc)
    return {
        "model_version": f"{model_name}-{created:%Y%m%d%H%M}", "created_at": created.isoformat(timespec="seconds"),
        "model": model, "model_name": model_name, "anomaly": anomaly, "features": features,
        "calibrator": calibrator, "review_threshold": threshold, "daily_budget": daily_budget,
        "typical": typical, "labels": explain_cfg["labels"], "binary": explain_cfg["binary"],
        "merge": explain_cfg["merge"], "top_reasons": explain_cfg["top_reasons"],
        "example": example, "reference": reference,
        "versions": {"python": platform.python_version(), **package_versions()},
    }


def build(sample: bool = False) -> dict:
    cfg = load_config()
    suffix = "_sample" if sample else ""
    models_dir = project_path(cfg["models"]["models_dir"])
    bundle = joblib.load(models_dir / f"stage2_models{suffix}.joblib")
    calibrator = joblib.load(models_dir / f"calibrator{suffix}.joblib")["calibrator"]
    model_name = policy_model(bundle)
    budget = cfg["alerting"]["daily_alert_budget"]
    seed = cfg["project"]["random_seed"]

    frames = split_frames(load_frame(cfg, sample, with_leaky=False))
    train, valid = frames["train"], frames["valid"]

    # Threshold from the validation days (the test days stay untouched)
    raw_valid = model_probability(bundle, valid, model_name)
    p_valid = calibrator.predict(raw_valid)
    el_valid = p_valid * valid["amount"].to_numpy(float)
    threshold = review_threshold(el_valid, valid["day"], budget)
    alerts_per_day = float((el_valid >= threshold).sum() / valid["day"].nunique())

    genuine = to_matrix(train[train["is_fraud"] == 0], bundle["features"])
    if model_name == "hybrid":
        genuine = genuine.assign(anomaly_score=bundle["anomaly"].score(genuine))
    typical = {k: float(v) for k, v in genuine.median().items() if pd.notna(v)}

    # A realistic example: the median genuine transfer
    transfers = train[(train["is_fraud"] == 0) & (train["txn_type"] == "TRANSFER")]
    example = {"txn_type": "TRANSFER", "dest_is_merchant": False}
    for f in EXAMPLE_FIELDS:
        v = transfers[f].median()
        example[f] = None if pd.isna(v) else (int(round(v)) if f in {"hour_of_day", "dest_prior_txns",
                                                                    "dest_txns_prev_24h", "orig_prior_txns"}
                                              else round(float(v), 2))

    # Drift reference: the validation days, scored exactly as the API will score
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(valid), min(REFERENCE_SIZE, len(valid)), replace=False)
    ref_frame = valid.iloc[np.sort(idx)]
    monitored = cfg["serving"]["monitored_features"]
    reference = {f: ref_frame[f].to_numpy(dtype=float) for f in monitored}
    # Monitor the raw model score as log-odds: calibrated probabilities are almost all
    # exactly 0, which collapses PSI's bins and hides any shift
    reference["score"] = log_odds(raw_valid[np.sort(idx)])
    reference["alerts_per_day"] = alerts_per_day
    reference["alert_rate"] = float((el_valid >= threshold).mean())

    serving = assemble(model=bundle[model_name], model_name=model_name, features=bundle["features"],
                       calibrator=calibrator, threshold=threshold, typical=typical, explain_cfg=cfg["explain"],
                       example=example, reference=reference, daily_budget=budget, anomaly=bundle.get("anomaly"))
    path = models_dir / f"serving_bundle{suffix}.joblib"
    joblib.dump(serving, path)
    reqs = [f"{p}=={serving['versions'][p]}" if p in serving["versions"] else p for p in SERVING_PACKAGES]
    (models_dir / "serving_requirements.txt").write_text(
        "# Generated by src.build_serving: the exact versions that trained the models.\n" + "\n".join(reqs) + "\n",
        encoding="utf-8")

    py = ".".join(platform.python_version_tuple()[:2])
    log.info("Serving bundle %s written to %s", serving["model_version"], path)
    log.info("Review threshold (expected loss): %s, about %.0f alerts a day on the validation days",
             f"{threshold:,.0f}", alerts_per_day)
    log.info("Run the API locally:    uvicorn src.api:app --port 8000")
    log.info("Build the Docker image: docker build --build-arg PYTHON_VERSION=%s --build-arg BUNDLE=%s "
             "-t fraud-api .", py, path.relative_to(project_path(".")).as_posix())
    return serving


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the serving bundle for the API")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    build(sample=args.sample)


if __name__ == "__main__":
    main()
