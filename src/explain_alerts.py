"""Stage 4: reason codes for alerts, and which frauds get through.

    python -m src.explain_alerts            # real data (after src.train_models and src.alert_policy)
    python -m src.explain_alerts --sample   # synthetic sample (CI)

Everything is measured on the test days (16-17).
"""
from __future__ import annotations

import argparse
import json
import logging

import joblib
import numpy as np
import pandas as pd

from src.boosting import fit_early_stopping
from src.config import load_config, project_path
from src.explain import contributions, feature_influence, merge_columns, missed_fraud_profile, reason_codes
from src.metrics import top_k_per_day
from src.model_data import labels as label_array, load_frame, split_frames, to_matrix
from src.scoring import policy_model

log = logging.getLogger("explain_alerts")
INFLUENCE_SAMPLE = 50_000


def _matrix(bundle: dict, df: pd.DataFrame, model: str) -> pd.DataFrame:
    X = to_matrix(df, bundle["features"])
    if model == "hybrid":
        X = X.assign(anomaly_score=bundle["anomaly"].score(X))
    return X


def _robustness_model(bundle: dict, cfg: dict, frames: dict):
    """The model without sender-balance features: saved by stage 2, or refitted
    deterministically from the saved settings for bundles made before it was saved."""
    if "no_sender_balance" in bundle:
        return bundle["no_sender_balance"], bundle["no_sender_balance_features"]
    cols = [c for c in bundle["features"] if c not in set(cfg["models"]["ablation_drop"])]
    log.info("Refitting the robustness model from the saved settings...")
    t = cfg["models"]["tuning"]
    model, _ = fit_early_stopping(bundle["params"]["lightgbm"], to_matrix(frames["train"], cols),
                                  label_array(frames["train"]), to_matrix(frames["valid"], cols),
                                  label_array(frames["valid"]), cfg["project"]["random_seed"],
                                  t["max_estimators"], t["patience"])
    return model, cols


def run(sample: bool = False) -> dict:
    cfg = load_config()
    ecfg = cfg["explain"]
    suffix = "_sample" if sample else ""
    models_dir = project_path(cfg["models"]["models_dir"])
    bundle = joblib.load(models_dir / f"stage2_models{suffix}.joblib")
    calibrator_path = models_dir / f"calibrator{suffix}.joblib"
    calibrator = joblib.load(calibrator_path)["calibrator"] if calibrator_path.exists() else None
    reports = project_path(cfg["reports_dir"]) / f"explain{suffix}"
    reports.mkdir(parents=True, exist_ok=True)
    budget = cfg["alerting"]["daily_alert_budget"]
    seed = cfg["project"]["random_seed"]

    frames = split_frames(load_frame(cfg, sample, with_leaky=False))
    train, test = frames["train"], frames["test"].reset_index(drop=True)
    model_name = policy_model(bundle)
    model = bundle[model_name]

    # "Typical" = median of GENUINE training transactions, so reasons compare with normal behaviour
    X_train_genuine = _matrix(bundle, train[train["is_fraud"] == 0], model_name)
    typical = X_train_genuine.median().to_dict()

    # 1. Reason codes for the top alerts of each test day (ranked by expected loss, as stage 3 recommends)
    X_test = _matrix(bundle, test, model_name)
    p = model.predict_proba(X_test)[:, 1]
    if calibrator is not None:
        p = calibrator.predict(p)
    expected_loss = p * test["amount"].to_numpy(float)
    top = top_k_per_day(expected_loss, test["day"], ecfg["examples_per_day"])
    idx = np.flatnonzero(top)
    contrib = merge_columns(contributions(model, X_test.iloc[idx]), ecfg["merge"])
    rows = []
    for i, (_, c_row) in zip(idx, contrib.iterrows()):
        reasons = reason_codes(c_row, X_test.iloc[i], typical, ecfg["labels"], ecfg["binary"], ecfg["top_reasons"])
        rows.append({"day": int(test.loc[i, "day"]), "txn_id": int(test.loc[i, "txn_id"]),
                     "type": test.loc[i, "txn_type"], "amount": round(float(test.loc[i, "amount"]), 2),
                     "fraud_probability": round(float(p[i]), 4), "expected_loss": round(float(expected_loss[i]), 0),
                     "is_fraud": int(test.loc[i, "is_fraud"]),
                     **{f"reason_{k + 1}": r for k, r in enumerate(reasons)}})
    examples = pd.DataFrame(rows).sort_values(["day", "expected_loss"], ascending=[True, False])
    examples.to_csv(reports / "alert_examples.csv", index=False)

    # 2. What each model leans on (all test frauds plus a sample of genuine transactions)
    rng = np.random.default_rng(seed)
    fraud_idx = np.flatnonzero(test["is_fraud"].to_numpy() == 1)
    genuine_idx = np.flatnonzero(test["is_fraud"].to_numpy() == 0)
    pick = np.concatenate([fraud_idx, rng.choice(genuine_idx, min(INFLUENCE_SAMPLE, len(genuine_idx)), replace=False)])
    influence = feature_influence(merge_columns(contributions(model, X_test.iloc[pick]), ecfg["merge"]))
    influence.to_csv(reports / "feature_influence_champion.csv", index=False)

    robust, robust_cols = _robustness_model(bundle, cfg, frames)
    XR = to_matrix(test, robust_cols)
    robust_influence = feature_influence(merge_columns(contributions(robust, XR.iloc[pick]), ecfg["merge"]))
    robust_influence.to_csv(reports / "feature_influence_robustness.csv", index=False)

    # 3. Which frauds get through: the realistic model at the daily budget
    p_robust = robust.predict_proba(XR)[:, 1]
    caught = top_k_per_day(p_robust, test["day"], budget)
    profile = missed_fraud_profile(test, caught)
    profile.to_csv(reports / "missed_fraud_profile.csv", index=False)
    by_type = (test[test["is_fraud"] == 1].assign(caught=caught[test["is_fraud"].to_numpy() == 1])
               .groupby("txn_type")["caught"].agg(frauds="size", caught="sum").reset_index())
    by_type["recall"] = (by_type["caught"] / by_type["frauds"]).round(4)
    by_type.to_csv(reports / "recall_by_type_robustness.csv", index=False)

    # The champion misses frauds only for lack of review capacity: count the confident ones left out
    champ_caught = top_k_per_day(p, test["day"], budget)
    fraud = test["is_fraud"].to_numpy() == 1
    capacity_only = int((fraud & ~champ_caught & (p >= 0.5)).sum())

    _plot(robust_influence, profile, ecfg["labels"], ecfg["binary"], reports / "missed_fraud.png")
    summary = {"model": model_name, "daily_budget": budget, "champion_frauds_missed_for_capacity_only": capacity_only,
               "champion_frauds_missed": int((fraud & ~champ_caught).sum()),
               "influence_champion": influence.head(8).to_dict("records"),
               "influence_robustness": robust_influence.head(8).to_dict("records"),
               "missed_fraud_profile": profile.to_dict("records"), "recall_by_type": by_type.to_dict("records"),
               "examples": examples.head(6).to_dict("records")}
    (reports / "stage4_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _print(summary, influence, robust_influence, profile, by_type, examples)
    log.info("Reports in %s", reports)
    return summary


def _nice(feature: str, labels: dict, binary: dict) -> str:
    if feature in labels:
        return labels[feature]
    if feature in binary:
        return binary[feature][0]
    return feature.replace("_", " ")


def _plot(influence: pd.DataFrame, profile: pd.DataFrame, labels: dict, binary: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
    top = influence.head(8).iloc[::-1]
    left.barh([_nice(f, labels, binary) for f in top["feature"]], 100 * top["share"], color="#7a4fb5")
    left.set_xlabel("Share of the model's attention (%)")
    left.set_title("What the realistic model looks at", loc="left")

    names = {"share_night_0_to_6h": "At night (0-6h)", "share_amount_over_1m": "Amount over 1 million",
             "share_transfer": "Transfers", "share_drains_account": "Empties the account",
             "share_new_recipient": "New recipient", "share_recipient_zero_balance": "Recipient balance zero"}
    caught = profile.set_index("group").loc["caught"]
    missed = profile.set_index("group").loc["missed"]
    # Show the four comparisons where caught and missed frauds differ most
    gaps = sorted(names, key=lambda m: -abs((caught[m] if pd.notna(caught[m]) else 0)
                                            - (missed[m] if pd.notna(missed[m]) else 0)))
    metrics = [(m, names[m]) for m in gaps[:4]]
    y = np.arange(len(metrics))
    right.barh(y - 0.2, [100 * caught[m] for m, _ in metrics], height=0.4, color="#1a7f5a",
               label=f"Caught ({int(caught['frauds'])})")
    right.barh(y + 0.2, [100 * missed[m] for m, _ in metrics], height=0.4, color="#c9a93a",
               label=f"Missed ({int(missed['frauds'])})")
    right.set_yticks(y)
    right.set_yticklabels([name for _, name in metrics])
    right.invert_yaxis()
    right.set_xlim(0, 100)
    right.set_xlabel("Share of frauds (%)")
    right.set_title("Frauds caught vs missed", loc="left")
    for ax in (left, right):
        ax.grid(axis="x", alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.text(0.01, 0.01, "LightGBM without sender-balance features, test days 16-17, 200 reviews a day.",
             fontsize=8, color="#555")
    fig.legend(*right.get_legend_handles_labels(), loc="lower right", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _print(summary, influence, robust_influence, profile, by_type, examples) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 80)
    print(f"\n=== What the champion ({summary['model']}) leans on (share of mean |SHAP|) ===")
    print(influence.head(8)[["feature", "share"]].round(3).to_string(index=False))
    print("\n=== What the realistic model (no sender balance) leans on ===")
    print(robust_influence.head(8)[["feature", "share"]].round(3).to_string(index=False))
    print("\n=== Top alerts on the test days, with reasons ===")
    cols = [c for c in ["day", "type", "amount", "fraud_probability", "is_fraud", "reason_1", "reason_2", "reason_3"]
            if c in examples]
    print(examples.groupby("day").head(3)[cols].to_string(index=False))
    print(f"\n=== Frauds caught vs missed by the realistic model at {summary['daily_budget']} reviews a day ===")
    print(profile.round(3).to_string(index=False))
    print(by_type.to_string(index=False))
    print(f"\nChampion: misses {summary['champion_frauds_missed']} frauds at {summary['daily_budget']} a day, "
          f"{summary['champion_frauds_missed_for_capacity_only']} of them with a fraud probability of at least 50% "
          f"(missed only for lack of review capacity).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: reason codes and error analysis")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    run(sample=args.sample)


if __name__ == "__main__":
    main()
