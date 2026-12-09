"""Stage 3: which alerts to review, and how many, in money.

    python -m src.alert_policy            # real data (after src.train_models)
    python -m src.alert_policy --sample   # synthetic sample (CI)

Calibration is fitted on the validation days; every number reported is on the
test days (16-17), with the shifted days (18-31) as a stress test.
"""
from __future__ import annotations

import argparse
import json
import logging

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, project_path
from src.decisions import (best_budget, expected_calibration_error, fit_calibrator, policy_table,
                           reliability_table)
from src.model_data import load_frame, split_frames
from src.scoring import model_probability, policy_model

log = logging.getLogger("alert_policy")


def run(sample: bool = False) -> dict:
    cfg = load_config()
    pcfg = cfg["policy"]
    suffix = "_sample" if sample else ""
    bundle = joblib.load(project_path(cfg["models"]["models_dir"]) / f"stage2_models{suffix}.joblib")
    reports = project_path(cfg["reports_dir"]) / f"policy{suffix}"
    reports.mkdir(parents=True, exist_ok=True)
    budget = cfg["alerting"]["daily_alert_budget"]

    frames = split_frames(load_frame(cfg, sample, with_leaky=False))
    model = policy_model(bundle)
    raw = {s: model_probability(bundle, frames[s], model) for s in ("valid", "test", "shifted") if s in frames}

    calibrator = fit_calibrator(raw["valid"], frames["valid"]["is_fraud"])
    calibrated = {s: calibrator.predict(p) for s, p in raw.items()}
    bins = pcfg["calibration_bins"]
    test_y = frames["test"]["is_fraud"]
    calibration = {
        "model": model,
        "test_ece_raw": round(expected_calibration_error(test_y, raw["test"], bins), 5),
        "test_ece_calibrated": round(expected_calibration_error(test_y, calibrated["test"], bins), 5),
        "test_mean_predicted_raw": round(float(np.mean(raw["test"])), 5),
        "test_mean_predicted_calibrated": round(float(np.mean(calibrated["test"])), 5),
        "test_fraud_rate": round(float(test_y.mean()), 5),
    }
    reliability_table(test_y, calibrated["test"], bins).to_csv(reports / "reliability_test.csv", index=False)

    tables = {s: policy_table(frames[s], calibrated[s], pcfg["budgets"], pcfg) for s in calibrated if s != "valid"}
    for s, t in tables.items():
        t.to_csv(reports / f"policy_{s}.csv", index=False)
    test = tables["test"]
    at_budget = test[test["daily_budget"] == budget].set_index("strategy")
    best = {s: best_budget(test, s) for s in ("probability", "expected_loss")}
    _plot(test, budget, reports / "value_vs_budget.png")

    summary = {"assumptions": pcfg, "calibration": calibration,
               "at_daily_budget": at_budget.reset_index().to_dict("records"),
               "best_budget": best, "test": test.to_dict("records"),
               "shifted": tables.get("shifted", pd.DataFrame()).to_dict("records")}
    (reports / "stage3_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    joblib.dump({"calibrator": calibrator, "model": model},
                project_path(cfg["models"]["models_dir"]) / f"calibrator{suffix}.joblib")
    _print(calibration, test, budget, best, pcfg)
    log.info("Reports in %s", reports)
    return summary


def _plot(table: pd.DataFrame, budget: int, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {"probability": "#8a8f98", "expected_loss": "#1a7f5a"}
    names = {"probability": "Rank by fraud probability", "expected_loss": "Rank by expected loss (probability x amount)"}
    for strategy, part in table.groupby("strategy"):
        axes[0].plot(part["daily_budget"], 100 * part["value_recall"], marker="o", ms=4,
                     color=colors[strategy], label=names[strategy])
        axes[1].plot(part["daily_budget"], part["marginal_value_per_alert"], marker="o", ms=4,
                     color=colors[strategy], label=names[strategy])
    axes[0].set_ylabel("Fraud value caught (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("How much fraud value the team catches")
    axes[1].set_ylabel("Extra value stopped per extra alert")
    axes[1].set_title("What one more daily review is worth")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for ax in axes:
        ax.set_xscale("log")
        ticks = sorted(table["daily_budget"].unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.axvline(budget, color="#555", lw=0.8, alpha=0.5)
        ax.set_xlabel("Alerts reviewed per day")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Test days 16-17. Money in PaySim currency units.", fontsize=9, color="#555")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _print(calibration: dict, test: pd.DataFrame, budget: int, best: dict, pcfg: dict) -> None:
    pd.set_option("display.width", 180)
    pd.set_option("display.max_columns", 20)
    print("\n=== Calibration (fitted on validation days, checked on test days) ===")
    print(f"Model: {calibration['model']}. Test fraud rate {calibration['test_fraud_rate']:.4%}; "
          f"mean predicted raw {calibration['test_mean_predicted_raw']:.4%}, "
          f"calibrated {calibration['test_mean_predicted_calibrated']:.4%}")
    print(f"Expected calibration error on test: raw {calibration['test_ece_raw']:.5f}, "
          f"calibrated {calibration['test_ece_calibrated']:.5f}")
    cols = ["strategy", "daily_budget", "frauds_caught", "frauds", "recall", "value_recall",
            "value_stopped", "net_value_per_day", "marginal_value_per_alert"]
    print("\n=== Alert policy on the TEST days (money in PaySim units) ===")
    print(f"Assumptions: review {pcfg['review_cost']} per alert, friction {pcfg['friction_cost']} per genuine "
          f"customer held, {pcfg['stop_rate']:.0%} of caught fraud value stopped")
    print(test[cols].to_string(index=False))
    for strategy, row in best.items():
        print(f"Best daily budget ranking by {strategy}: {int(row['daily_budget'])} alerts "
              f"(net {row['net_value_per_day']:,.0f} per day)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: alert policy in money")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    run(sample=args.sample)


if __name__ == "__main__":
    main()
