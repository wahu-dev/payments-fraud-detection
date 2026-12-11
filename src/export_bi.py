"""Export a small star schema for the Fraud Operations dashboard (Power BI / Tableau).

    python -m src.export_bi            # after src.build_serving; writes bi_export/
    python -m src.export_bi --sample   # CI

Every number comes from the deployed model's real decisions (the serving
bundle: same model, calibrator and review threshold as the API), on days
14-31 only: the days the model never trained on.

Files (all CSV, comma-separated, UTF-8):
  dim_day.csv        day, period (validation / test / shifted), is_shifted
  fact_daily.csv     day x type: transactions, frauds, alerts, caught, values, review cost
  fact_hourly.csv    simulation hour: transactions, frauds, alerts
  fact_cases.csv     every alert and every fraud (caught or missed), with reasons for alerts
  dim_type.csv       transaction type (TRANSFER, CASH_OUT)
  fact_drift.csv     day x variable: PSI vs the validation days
  model_comparison.csv, budget_curve.csv   copied from stage 2 when present
"""
from __future__ import annotations

import argparse
import logging
import shutil

import joblib
import numpy as np
import pandas as pd

from src.build_serving import log_odds
from src.config import load_config, project_path
from src.explain import contributions, merge_columns, reason_codes
from src.model_data import load_frame, split_frames
from src.monitoring import psi, status
from src.scoring import model_probability

log = logging.getLogger("export_bi")
PERIODS = {"valid": "Validation (days 14-15)", "test": "Test (days 16-17)", "shifted": "Shifted (days 18-31)"}
AMOUNT_BANDS = [0, 100_000, 1_000_000, 5_000_000, np.inf]
BAND_LABELS = ["Under 100k", "100k-1M", "1M-5M", "5M and over"]


def score_frame(serving: dict, bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Add the deployed model's decision to every transaction."""
    raw = model_probability(bundle, df, serving["model_name"])
    p = serving["calibrator"].predict(raw)
    out = df.copy()
    out["fraud_probability"] = p
    out["score_log_odds"] = log_odds(raw)
    out["expected_loss"] = p * out["amount"].to_numpy(float)
    out["alerted"] = (out["expected_loss"] >= serving["review_threshold"]).astype(int)
    return out


def daily_facts(scored: pd.DataFrame, policy: dict) -> pd.DataFrame:
    s = scored.assign(fraud_value=scored["amount"] * scored["is_fraud"],
                      caught=scored["alerted"] * scored["is_fraud"])
    s["value_caught"] = s["amount"] * s["caught"]
    s["false_alert"] = s["alerted"] * (1 - s["is_fraud"])
    g = s.groupby(["day", "txn_type"]).agg(
        transactions=("txn_id", "size"), frauds=("is_fraud", "sum"), fraud_value=("fraud_value", "sum"),
        alerts=("alerted", "sum"), frauds_caught=("caught", "sum"), value_caught=("value_caught", "sum"),
        false_alerts=("false_alert", "sum")).reset_index()
    g["value_stopped"] = (g["value_caught"] * policy["stop_rate"]).round(2)
    g["review_cost"] = g["alerts"] * policy["review_cost"]
    return g


def hourly_facts(scored: pd.DataFrame) -> pd.DataFrame:
    return (scored.groupby(["step", "day", "hour_of_day"])
            .agg(transactions=("txn_id", "size"), frauds=("is_fraud", "sum"), alerts=("alerted", "sum"))
            .reset_index())


def case_facts(scored: pd.DataFrame, serving: dict) -> pd.DataFrame:
    """Every alert and every fraud, with the top reasons for each alert."""
    cases = scored[(scored["alerted"] == 1) | (scored["is_fraud"] == 1)].copy()
    cases["outcome"] = np.select(
        [(cases["alerted"] == 1) & (cases["is_fraud"] == 1), (cases["alerted"] == 1) & (cases["is_fraud"] == 0)],
        ["Fraud caught", "False alert"], default="Fraud missed")
    cases["amount_band"] = pd.cut(cases["amount"], AMOUNT_BANDS, labels=BAND_LABELS, right=False).astype(str)
    for k in range(serving["top_reasons"]):
        cases[f"reason_{k + 1}"] = ""
    alerted = cases[cases["alerted"] == 1]
    if len(alerted):
        X = alerted[serving["features"]].apply(pd.to_numeric, errors="coerce").astype(float)
        if serving["model_name"] == "hybrid":
            X = X.assign(anomaly_score=serving["anomaly"].score(X))
        contrib = merge_columns(contributions(serving["model"], X), serving["merge"])
        for (idx, c_row), (_, x_row) in zip(contrib.iterrows(), X.iterrows()):
            reasons = reason_codes(c_row, x_row, serving["typical"], serving["labels"], serving["binary"],
                                   serving["top_reasons"])
            for k, r in enumerate(reasons):
                cases.loc[idx, f"reason_{k + 1}"] = r
    keep = ["txn_id", "step", "day", "hour_of_day", "txn_type", "amount", "amount_band", "fraud_probability",
            "expected_loss", "alerted", "is_fraud", "outcome", "orig_balance_before", "dest_balance_before",
            "dest_is_new", "dest_prior_txns", "dest_txns_prev_24h"] + \
           [f"reason_{k + 1}" for k in range(serving["top_reasons"])]
    out = cases[keep].sort_values(["day", "expected_loss"], ascending=[True, False])
    out["fraud_probability"] = out["fraud_probability"].round(5)
    out["expected_loss"] = out["expected_loss"].round(2)
    return out


def drift_facts(scored: pd.DataFrame, serving: dict, monitored: list[str]) -> pd.DataFrame:
    ref = serving["reference"]
    rows = []
    for day, part in scored.groupby("day"):
        for var in monitored + ["score"]:
            current = part["score_log_odds"] if var == "score" else part[var]
            value = psi(ref[var], current.to_numpy(dtype=float))
            rows.append({"day": int(day), "variable": var, "psi": round(value, 4), "status": status(value)})
    return pd.DataFrame(rows)


def run(sample: bool = False) -> dict:
    cfg = load_config()
    suffix = "_sample" if sample else ""
    models_dir = project_path(cfg["models"]["models_dir"])
    serving = joblib.load(models_dir / f"serving_bundle{suffix}.joblib")
    bundle = joblib.load(models_dir / f"stage2_models{suffix}.joblib")
    out_dir = project_path(f"bi_export{suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = split_frames(load_frame(cfg, sample, with_leaky=False))
    parts = [score_frame(serving, bundle, frames[s]).assign(period=label)
             for s, label in PERIODS.items() if s in frames]
    scored = pd.concat(parts, ignore_index=True)

    dim_day = (scored.groupby("day")["period"].first().reset_index()
               .assign(is_shifted=lambda d: d["period"].str.startswith("Shifted").astype(int)))
    tables = {
        "dim_day": dim_day,
        "dim_type": pd.DataFrame({"txn_type": ["TRANSFER", "CASH_OUT"],
                                  "type_label": ["Transfer", "Cash-out"]}),
        "fact_daily": daily_facts(scored, cfg["policy"]),
        "fact_hourly": hourly_facts(scored),
        "fact_cases": case_facts(scored, serving),
        "fact_drift": drift_facts(scored, serving, cfg["serving"]["monitored_features"]),
    }
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    reports = project_path(cfg["reports_dir"]) / f"models{suffix}"
    for name in ("model_comparison.csv", "budget_curve.csv"):
        if (reports / name).exists():
            shutil.copy(reports / name, out_dir / name)

    summary = {name: len(t) for name, t in tables.items()}
    print(f"\nWrote {out_dir}:")
    for name, n in summary.items():
        print(f"  {name + '.csv':22s} {n:>8,} rows")
    daily = tables["fact_daily"]
    print(f"\nDays 14-31: {int(daily['transactions'].sum()):,} transactions, {int(daily['frauds'].sum()):,} frauds, "
          f"{int(daily['alerts'].sum()):,} alerts, {int(daily['frauds_caught'].sum()):,} frauds caught")
    log.info("Done. Load these CSVs into Power BI or Tableau (see the dashboard repo's build guide).")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the dashboard dataset")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    run(sample=args.sample)


if __name__ == "__main__":
    main()
