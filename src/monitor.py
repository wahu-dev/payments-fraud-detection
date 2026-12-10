"""Drift monitoring: has today's traffic moved away from what the model learned?

    python -m src.monitor                 # real data: test days vs shifted days
    python -m src.monitor --sample        # CI
    python -m src.monitor --from-log logs/scores.jsonl   # what the API has scored

The reference is the validation days (14-15), scored exactly as the API scores.
Two periods are compared with it: the test days (16-17), which should look
normal, and the shifted days (18-31), where PaySim's normal traffic collapses.
A monitor that is worth anything must stay quiet on the first and raise an
alert on the second. That is a real shift in the data, not a simulated one.
"""
from __future__ import annotations

import argparse
import json
import logging

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, project_path
from src.model_data import load_frame, split_frames
from src.monitoring import ALERT, STABLE, psi_report
from src.build_serving import log_odds
from src.scoring import model_probability

log = logging.getLogger("monitor")


def period_values(serving: dict, df: pd.DataFrame, monitored: list[str], bundle: dict) -> dict:
    values = {f: df[f].to_numpy(dtype=float) for f in monitored}
    raw = model_probability(bundle, df, serving["model_name"])
    values["score"] = log_odds(raw)
    el = serving["calibrator"].predict(raw) * df["amount"].to_numpy(float)
    review = el >= serving["review_threshold"]
    values["alerts_per_day"] = float(review.sum() / max(df["day"].nunique(), 1))
    values["alert_rate"] = float(review.mean())
    return values


def run(sample: bool = False, from_log: str | None = None) -> pd.DataFrame:
    cfg = load_config()
    suffix = "_sample" if sample else ""
    models_dir = project_path(cfg["models"]["models_dir"])
    serving = joblib.load(models_dir / f"serving_bundle{suffix}.joblib")
    monitored = cfg["serving"]["monitored_features"]
    reference = {k: v for k, v in serving["reference"].items() if k not in ("alerts_per_day", "alert_rate")}
    reports = project_path(cfg["reports_dir"]) / f"monitoring{suffix}"
    reports.mkdir(parents=True, exist_ok=True)

    periods: dict[str, dict] = {}
    if from_log:
        rows = [json.loads(line) for line in open(from_log, encoding="utf-8") if line.strip()]
        logged = pd.DataFrame(rows)
        logged = logged[logged["txn_type"].isin(["TRANSFER", "CASH_OUT"])]
        periods["scored by the API"] = {f: pd.to_numeric(logged.get(f), errors="coerce").to_numpy(dtype=float)
                                        for f in monitored + ["score"] if f in logged}
    else:
        bundle = joblib.load(models_dir / f"stage2_models{suffix}.joblib")
        frames = split_frames(load_frame(cfg, sample, with_leaky=False))
        for split, name in [("test", "test days 16-17"), ("shifted", "shifted days 18-31")]:
            if split in frames:
                periods[name] = period_values(serving, frames[split], monitored, bundle)

    tables = []
    for name, values in periods.items():
        table = psi_report(reference, values).assign(period=name)
        tables.append(table)
    report = pd.concat(tables, ignore_index=True)
    report.to_csv(reports / "psi.csv", index=False)
    ref = serving["reference"]
    alerts = {"reference (validation days)": ref["alerts_per_day"],
              **{name: v.get("alerts_per_day") for name, v in periods.items()}}
    rates = {"reference (validation days)": ref.get("alert_rate"),
             **{name: v.get("alert_rate") for name, v in periods.items()}}
    labels = {**cfg["explain"]["labels"], "score": "Model score (log-odds)"}
    _plot(report, reports / "psi_by_period.png", labels)
    (reports / "monitoring_summary.json").write_text(json.dumps(
        {"psi": report.to_dict("records"), "alerts_per_day": alerts, "share_sent_to_review": rates},
        indent=2, default=str), encoding="utf-8")

    pd.set_option("display.width", 160)
    for name in periods:
        print(f"\n=== Drift vs the validation days: {name} ===")
        print(report[report["period"] == name][["variable", "psi", "status"]].to_string(index=False))
    print("\n=== Review alerts ===")
    for name in alerts:
        a, r = alerts[name], rates[name]
        print(f"{name:30s} {a:8.1f} a day   " + (f"{100 * r:6.2f}% of transactions" if r is not None else ""))
    print(f"PSI below {STABLE} = stable, {STABLE}-{ALERT} = investigate, above {ALERT} = ALERT")
    log.info("Reports in %s", reports)
    return report


def _plot(report: pd.DataFrame, path, labels: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    periods = list(dict.fromkeys(report["period"]))
    variables = list(dict.fromkeys(report["variable"]))
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / len(periods)
    colors = ["#1a7f5a", "#b23a3a", "#2f6db5"]
    y = np.arange(len(variables))
    for k, period in enumerate(periods):
        part = report[report["period"] == period].set_index("variable").reindex(variables)
        ax.barh(y + (k - (len(periods) - 1) / 2) * width, part["psi"].fillna(0), height=width,
                color=colors[k % len(colors)], label=period)
    ax.axvline(STABLE, color="#c9a93a", lw=1, ls="--")
    ax.axvline(ALERT, color="#b23a3a", lw=1, ls="--")
    ax.text(STABLE, -0.75, " investigate", fontsize=8, color="#8a6d10", va="bottom")
    ax.text(ALERT, -0.75, " alert", fontsize=8, color="#b23a3a", va="bottom")
    ax.set_ylim(len(variables) - 0.5, -0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([(labels or {}).get(v, v) for v in variables])
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(0, max(2.0, report["psi"].max() * 1.2))
    ticks = [0, 0.01, 0.1, 0.25, 1, 2]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Population Stability Index vs the validation days (symmetric log scale)")
    ax.set_title("Drift monitor: a normal period and a real shift", loc="left")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower right", ncol=len(periods), fontsize=8, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Drift monitoring with PSI")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--from-log", help="JSON-lines score log written by the API")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    run(sample=args.sample, from_log=args.from_log)


if __name__ == "__main__":
    main()
