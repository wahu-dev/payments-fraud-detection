"""Stage 2: rules vs Isolation Forest vs LightGBM vs hybrid, plus a leakage demonstration.

    python -m src.train_models              # real data (run src.pipeline first), about 20-40 min
    python -m src.train_models --quick      # real data, small search, a few minutes
    python -m src.train_models --sample     # synthetic sample, seconds (CI)

Model choice uses the VALIDATION days (14-15) only. The test days (16-17) are
used once, at the end, to report results; the shifted days (18-31) are a stress test.
"""
from __future__ import annotations

import argparse
import json
import logging

import joblib
import numpy as np
import pandas as pd

from src.anomaly import AnomalyScorer
from src.boosting import feature_importance, fit_early_stopping, tune
from src.config import load_config, project_path
from src.evaluation import budget_curve, ceiling_recall, evaluate_score, paired_bootstrap_pr_auc
from src.model_data import labels, load_frame, split_frames, to_matrix
from src.rules import rule_flags, rule_score

log = logging.getLogger("train_models")

CANDIDATES = ["isolation_forest", "lightgbm", "hybrid"]   # the leaky model can never be champion
LABELS = {
    "rules": "Rules (R1-R3, points then amount)",
    "isolation_forest": "Isolation Forest (no labels)",
    "lightgbm": "LightGBM",
    "hybrid": "LightGBM + anomaly score",
    "leaky_lightgbm": "LightGBM WITH post-transaction columns (leakage demo, not allowed)",
    "no_sender_balance": "LightGBM WITHOUT sender-balance features (robustness check)",
}


def run(sample: bool = False, quick: bool = False) -> dict:
    cfg = load_config()
    mcfg = cfg["models"]
    seed = cfg["project"]["random_seed"]
    fast = sample or quick
    tuning = {**mcfg["tuning"], **(mcfg["quick"] if fast else {})}
    budget = cfg["alerting"]["daily_alert_budget"]
    features = cfg["features"]["model_features"]
    leaky_cols = features + mcfg["leaky_columns"]
    suffix = "_sample" if sample else ""
    reports = project_path(cfg["reports_dir"]) / f"models{suffix}"
    models_dir = project_path(mcfg["models_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    frames = split_frames(load_frame(cfg, sample))
    tr, va = frames["train"], frames["valid"]
    eval_splits = [s for s in ("valid", "test", "shifted") if s in frames]
    log.info("Rows: %s", {s: len(f) for s, f in frames.items()})
    X = {s: to_matrix(f, features) for s, f in frames.items()}
    y = {s: labels(f) for s, f in frames.items()}
    scores: dict[str, dict[str, np.ndarray]] = {s: {} for s in eval_splits}

    # 1. Rules baseline as a ranking (same as stage 1)
    for s in eval_splits:
        scores[s]["rules"] = rule_score(frames[s], rule_flags(frames[s], cfg["rules"])).to_numpy()

    # 2. Isolation Forest, fitted on the training days without labels
    iso_cfg = mcfg["isolation_forest"]
    n_iso = mcfg["quick"]["isolation_forest_trees"] if fast else iso_cfg["n_estimators"]
    log.info("Fitting Isolation Forest (%d trees)...", n_iso)
    iso = AnomalyScorer(n_iso, iso_cfg["max_samples"], seed).fit(X["train"])
    anomaly = {s: iso.score(X[s]) for s in frames}
    for s in eval_splits:
        scores[s]["isolation_forest"] = anomaly[s]

    # 3. LightGBM on the model features
    search = dict(n_trials=tuning["n_trials"], seed=seed, max_estimators=tuning["max_estimators"],
                  patience=tuning["patience"])
    lgbm = tune(X["train"], y["train"], X["valid"], y["valid"], name="lightgbm", **search)

    # 4. Hybrid: the same features plus the anomaly score
    Xh = {s: X[s].assign(anomaly_score=anomaly[s]) for s in frames}
    hybrid = tune(Xh["train"], y["train"], Xh["valid"], y["valid"], name="hybrid", **search)

    # 5. Leakage demonstration: LightGBM's best settings, plus post-transaction columns
    XL = {s: to_matrix(frames[s], leaky_cols) for s in frames}
    leaky, _ = fit_early_stopping(lgbm["params"], XL["train"], y["train"], XL["valid"], y["valid"],
                                  seed, tuning["max_estimators"], tuning["patience"])

    # 6. Robustness check: same settings, no feature that reveals the sender's balance
    ablation_cols = [c for c in features if c not in set(mcfg["ablation_drop"])]
    XA = {s: to_matrix(frames[s], ablation_cols) for s in frames}
    ablation, _ = fit_early_stopping(lgbm["params"], XA["train"], y["train"], XA["valid"], y["valid"],
                                     seed, tuning["max_estimators"], tuning["patience"])

    for s in eval_splits:
        scores[s]["no_sender_balance"] = ablation.predict_proba(XA[s])[:, 1]
        scores[s]["lightgbm"] = lgbm["model"].predict_proba(X[s])[:, 1]
        scores[s]["hybrid"] = hybrid["model"].predict_proba(Xh[s])[:, 1]
        scores[s]["leaky_lightgbm"] = leaky.predict_proba(XL[s])[:, 1]

    # 7. Results, champion chosen on the validation days
    rows = []
    for s in eval_splits:
        for name, score in scores[s].items():
            rows.append({"split": s, "model": name, **evaluate_score(frames[s], score, budget)})
    comparison = pd.DataFrame(rows)
    valid_pr = comparison[(comparison["split"] == "valid") & comparison["model"].isin(CANDIDATES)]
    champion = valid_pr.sort_values("pr_auc", ascending=False)["model"].iloc[0]
    log.info("Champion by validation PR-AUC: %s", champion)

    test = frames.get("test")
    ci = paired_bootstrap_pr_auc(test["is_fraud"], scores["test"][champion], scores["test"]["rules"],
                                 n=mcfg["bootstrap"] if not fast else 50, seed=seed)
    curve = budget_curve(test, scores["test"], mcfg["budgets"])
    curve_ceiling = pd.DataFrame({"daily_budget": mcfg["budgets"],
                                  "ceiling_recall": [ceiling_recall(test, k) for k in mcfg["budgets"]]})
    importance = feature_importance(lgbm["model"], features)
    leaky_importance = feature_importance(leaky, leaky_cols)

    comparison.to_csv(reports / "model_comparison.csv", index=False)
    curve.merge(curve_ceiling, on="daily_budget").to_csv(reports / "budget_curve.csv", index=False)
    importance.to_csv(reports / "feature_importance.csv", index=False)
    pd.DataFrame(lgbm["trials"] + [{**t, "model": "hybrid"} for t in hybrid["trials"]]).to_csv(
        reports / "tuning_trials.csv", index=False)
    _plot_budget_curve(curve, curve_ceiling, budget, reports / "budget_curve.png", champion)

    bundle = {"features": features, "champion": champion, "anomaly": iso,
              "lightgbm": lgbm["model"], "hybrid": hybrid["model"],
              "params": {"lightgbm": lgbm["params"], "hybrid": hybrid["params"]},
              "n_trees": {"lightgbm": lgbm["n_trees"], "hybrid": hybrid["n_trees"]},
              "no_sender_balance": ablation, "no_sender_balance_features": ablation_cols}
    joblib.dump(bundle, models_dir / f"stage2_models{suffix}.joblib")

    summary = {
        "champion": champion, "daily_budget": budget,
        "ceiling_recall_at_budget": ceiling_recall(test, budget),
        "champion_vs_rules_pr_auc": ci,
        "comparison": comparison.to_dict("records"),
        "top_features": importance.head(10).to_dict("records"),
        "leaky_top_features": leaky_importance.head(5).to_dict("records"),
        "no_sender_balance_top_features": feature_importance(ablation, ablation_cols).head(5).to_dict("records"),
        "params": bundle["params"], "n_trees": bundle["n_trees"],
    }
    (reports / "stage2_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _print_summary(comparison, champion, ci, ceiling_recall(test, budget), budget, importance, leaky_importance)
    log.info("Reports in %s, models in %s", reports, models_dir)
    return summary


def _plot_budget_curve(curve: pd.DataFrame, ceiling: pd.DataFrame, budget: int, path,
                       champion: str = "lightgbm") -> None:
    """Fraud caught vs daily reviews. Models that sit on top of the champion (the
    hybrid and the leakage demo) are left out and named in the footnote."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    shown = {"rules": ("Rules", "#8a8f98", "--"),
             "isolation_forest": ("Isolation Forest (no labels)", "#c9a93a", "-"),
             "no_sender_balance": ("LightGBM without sender balance", "#7a4fb5", "-"),
             champion: (f"{'LightGBM' if champion == 'lightgbm' else LABELS.get(champion, champion)} (champion)",
                        "#1a7f5a", "-")}
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(ceiling["daily_budget"], 100 * ceiling["ceiling_recall"], ":", color="black", lw=1.4,
            zorder=5)
    last = ceiling.sort_values("daily_budget").iloc[-1]
    ends = [(100 * last["ceiling_recall"], "Best possible", "black")]
    for name, (label, color, ls) in shown.items():
        part = curve[curve["model"] == name].sort_values("daily_budget")
        if part.empty:
            continue
        ax.plot(part["daily_budget"], 100 * part["recall"], ls, color=color, marker="o", ms=4, lw=2)
        ends.append((100 * part["recall"].iloc[-1], label, color))
    # One label when the champion ends on the ceiling (a perfect model at that budget)
    ceiling_end = ends[0]
    champ_end = next((e for e in ends if e[1] == shown[champion][0]), None)
    if champ_end and abs(champ_end[0] - ceiling_end[0]) < 0.5:
        ends.remove(ceiling_end)
        ends[ends.index(champ_end)] = (champ_end[0], champ_end[1] + " = best possible", champ_end[2])
    # Label each line at its right end, nudged apart so labels never overlap
    x_end = curve["daily_budget"].max()
    previous = None
    for y, label, color in sorted(ends):
        y_text = y if previous is None else max(y, previous + 6)
        previous = y_text
        ax.annotate(label, xy=(x_end, y), xytext=(x_end * 1.12, y_text), textcoords="data",
                    va="center", fontsize=9, color=color, annotation_clip=False)
    ax.axvline(budget, color="#555", lw=0.8, alpha=0.5)
    ax.text(budget, 2, f" {budget} a day", fontsize=8, color="#555")
    ax.set_xscale("log")
    ticks = sorted(curve["daily_budget"].unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(k) for k in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Alerts reviewed per day")
    ax.set_ylabel("Fraud caught (%)")
    ax.set_title("Fraud caught vs daily review capacity (test days 16-17)", loc="left")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.01, 0.01, "The hybrid model and the leakage demo give the same curve as the champion and are not drawn.",
             fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 0.74, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _print_summary(comparison, champion, ci, ceiling, budget, importance, leaky_importance) -> None:
    pd.set_option("display.width", 170)
    pd.set_option("display.max_columns", 20)
    cols = ["model", "roc_auc", "pr_auc", "budget_frauds_caught", "frauds", "budget_recall",
            "budget_value_recall", "budget_precision"]
    for split, title in [("valid", "VALIDATION days 14-15 (used to pick the champion)"),
                         ("test", "TEST days 16-17 (headline)"),
                         ("shifted", "SHIFTED days 18-31 (stress test)")]:
        part = comparison[comparison["split"] == split]
        if part.empty:
            continue
        print(f"\n=== {title}; budget = {budget} alerts a day ===")
        print(part[cols].to_string(index=False))
    print(f"\nChampion (by validation PR-AUC): {champion}")
    print(f"Champion vs rules, test PR-AUC difference: {ci['difference']:+.4f} "
          f"(95% CI {ci['ci_low']:+.4f} to {ci['ci_high']:+.4f})")
    print(f"Best possible recall at {budget} alerts a day on the test days: {ceiling:.1%}")
    print("\nTop LightGBM features (share of gain):")
    print(importance.head(8)[["feature", "share"]].to_string(index=False))
    print("\nLeakage demo: what the leaky model leans on:")
    print(leaky_importance.head(5)[["feature", "share"]].to_string(index=False))


def replot(sample: bool = False) -> None:
    """Redraw budget_curve.png from the saved CSV, without retraining."""
    cfg = load_config()
    reports = project_path(cfg["reports_dir"]) / f"models{'_sample' if sample else ''}"
    curve = pd.read_csv(reports / "budget_curve.csv")
    champion = json.loads((reports / "stage2_summary.json").read_text(encoding="utf-8"))["champion"]
    ceiling = curve[["daily_budget", "ceiling_recall"]].drop_duplicates()
    _plot_budget_curve(curve, ceiling, cfg["alerting"]["daily_alert_budget"], reports / "budget_curve.png", champion)
    print(f"Redrew {reports / 'budget_curve.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: train and compare models")
    parser.add_argument("--sample", action="store_true", help="synthetic sample (run src.pipeline --sample first)")
    parser.add_argument("--quick", action="store_true", help="small search on the real data")
    parser.add_argument("--replot", action="store_true", help="only redraw the chart from saved results")
    args = parser.parse_args()
    if args.replot:
        replot(sample=args.sample)
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    run(sample=args.sample, quick=args.quick)


if __name__ == "__main__":
    main()
