# Real-Time Payments Fraud Detection

Detecting fraudulent transfers in a mobile and instant-payments system **before the money moves**,
and deciding which alerts a fraud team should review when it can only check a limited number per day.

![CI](https://github.com/wahu-dev/payments-fraud-detection/actions/workflows/ci.yml/badge.svg)

> **Status: all 5 stages complete.** Leakage audit, SQL behaviour features, four models compared,
> an alert policy in money, reason codes, and a real-time scoring API with drift monitoring and Docker.

## Headline results (test days 16-17, a fraud team that reviews 200 alerts a day)

| Approach | Frauds caught | Fraud value caught | PR-AUC |
| --- | --- | --- | --- |
| Existing flag in the data | 1 of 572 | 0.5% | |
| Rules (R1-R3) | 46 (8%) | 27% | 0.035 |
| Isolation Forest, no labels | 112 (20%) | 64% | 0.151 |
| **LightGBM without sender balance** (realistic expectation) | **273 (48%)** | **87%** | **0.551** |
| LightGBM, all features (champion) | 400 (70%, the ceiling) | 81% | 0.999 |

- **Rank alerts by expected loss** (fraud probability x amount): with the same 200 reviews a day,
  the team stops **98% of fraud value**, against 74% when alerts are ranked by probability alone.
- **The full model hits the ceiling because of the simulator.** PaySim fraud almost always sends the
  sender's exact balance, and the model leans on that (sender balance and the drain flag carry 68% of
  its gain). A robustness model without any sender-balance feature still catches **6 times as many
  frauds as the rules**. That is the number to expect on real payments.
- **Leakage is real but not the whole story.** A model given the post-transaction balances scores no
  better, because the drain pattern already gives the fraud away.

## Business problem

Instant payments (SEPA Instant in the EU, FedNow and Zelle in the US, mobile money in Africa) settle
in seconds and cannot be recalled. The typical fraud is an account takeover: the fraudster empties
the victim's account with a transfer to a **mule account**, then cashes out. A payments provider
must decide in real time which transfers to stop or send for review, with a fraud team that can only
investigate a few hundred alerts a day.

## Data

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1): 6.36 million mobile money transactions
over about 31 days (743 hours), simulated from the real logs of an African mobile money service. About 0.13%
are fraud, all of them transfers or cash-outs. The data is not stored in this repo; the pipeline
downloads it.

## Stage 1: data, leakage and the rules baseline

```
PaySim CSV ──► DuckDB ──► SQL features ──► validation ──► leakage audit ──► rules baseline
                          (sql/features)   (fails loudly)  (one column at     (alerts per day,
                                                            a time)            fraud value caught)
```

- **Leakage audit.** PaySim is famous for 0.99+ scores that would never hold in production. They
  come from post-transaction balances, which do not exist when a payment is being decided. The audit
  scores every column on its own and the pipeline excludes those fields, with the reason recorded in
  `config/config.yaml`. Tests fail if they ever reach the model table.
- **Behaviour features in SQL**, using only earlier hours: how many transfers the recipient received
  before and in the last 24 hours, how much money, how long the recipient has been active, whether it
  is new, whether the transfer empties the sender's account.
- **Time-based split:** train on days 1-13, tune on days 14-15, test on days 16-17. Days 18-31 are
  kept as a separate stress test, because normal traffic in the simulator almost stops after day 17
  while fraud continues (see the decision log).
- **Rules baseline:** three readable rules plus the legacy flag in the data, measured as alerts per
  day, recall and **fraud value caught**, also under a 200-alerts-per-day budget.

See the [decision log](docs/decision_log.md) for every choice and what was rejected.

## Stage 2: models

Four approaches, scored on the same days and the same daily review budget. The champion is picked on
the validation days (14-15) only; the test days (16-17) are used once, at the end.

- **Rules**: three readable rules, ranked by points then amount.
- **Isolation Forest**: fitted on the training days **without labels**, so it can flag fraud
  patterns nobody has labelled yet.
- **LightGBM**: eight seeded random-search configurations, early stopping on log loss, selected by
  PR-AUC (ROC-AUC barely separates models at 0.16% fraud).
- **Hybrid**: LightGBM plus the anomaly score as a feature.

Two extra models are reported but can never be champion (a test enforces it): a **leakage
demonstration** trained with post-transaction balances, and a **robustness check** trained without
any feature that reveals the sender's balance.

![Fraud caught vs daily review capacity](reports/models/budget_curve.png)

Champion vs rules, test PR-AUC: +0.965 (paired bootstrap 95% CI +0.951 to +0.973). On the shifted
days (18-31, where normal traffic collapses), the robustness model still catches 45% of fraud at
200 reviews a day, against 33% for the rules.

## Stage 3: alert policy in money

Probabilities are calibrated on the validation days and checked on the test days: the model predicts
a 0.163% fraud rate and the actual rate is 0.163%. Each alert is then valued as probability x amount.

| Reviews a day | Fraud value caught, ranked by probability | Ranked by expected loss |
| --- | --- | --- |
| 25 | 10% | 43% |
| 50 | 33% | 67% |
| 100 | 48% | 88% |
| 200 | 74% | 98% |
| 400 | 100% | 100% |

![Fraud value caught and the value of one more review](reports/policy/value_vs_budget.png)

**How big should the team be?** About 290 frauds arrive a day, so 400 reviews a day catch almost all
of them. With expected-loss ranking, going from 200 to 400 reviews adds about 36,000 of fraud value
stopped per extra review on the test days, far above any plausible review cost. Money is in PaySim's
own currency units, and the review cost, customer friction and share of fraud stopped are assumptions
in `config/config.yaml`.

## Stage 4: reason codes and the fraud that gets through

Every alert carries its top three reasons, computed from LightGBM's own TreeSHAP contributions and
written in plain language beside the typical value for genuine transactions, for example:

> Share of the sender's balance sent: 100% (typical 159%) · Sender's balance: 1,260,596 (typical 13,067)

**What still gets through.** At 200 reviews a day, the realistic model (no sender-balance features)
catches 273 frauds and misses 299. The two groups differ in two ways:

| | Caught | Missed |
| --- | --- | --- |
| Happens between midnight and 6am | 66% | 5% |
| Median amount | 1.7 million | 0.2 million |

So the model catches large and night-time fraud, and misses **smaller daytime fraud that blends into
heavy daytime traffic**. Every missed fraud also empties the sender's account: in production, where
the balance is known, that signal would recover many of them, provided genuine customers who move
their whole balance are handled with care. Without the sender's balance, the model relies most on the
recipient's balance, the transaction type, the amount and how new the recipient is.

**The champion misses fraud only for lack of capacity.** Of the 173 frauds it leaves out at 200 reviews
a day, 172 have a fraud probability of at least 50%: they are confident alerts the team had no time to
review. That is the case for a larger team, quantified in stage 3.

![What the realistic model looks at, and frauds caught vs missed](reports/explain/missed_fraud.png)

## Stage 5: real-time scoring API and drift monitoring

A FastAPI service decides **review or allow** for each payment before the money moves. A payments
system sends the raw transaction (type, amount, balances) and the recipient's recent history from its
feature store; the API derives every model feature itself, exactly as the SQL did in training. A test
rebuilds raw inputs from the model table and checks that the API's features match the SQL's for every
transaction, so training and serving cannot drift apart.

```bash
python -m src.build_serving          # package model, calibrator, review threshold, reason codes
uvicorn src.api:app --port 8000      # then open http://127.0.0.1:8000/docs
```

A payment that empties the sender's account at 3am, into a new recipient with a zero balance:

```json
{
  "decision": "review",
  "fraud_probability": 1.0,
  "expected_loss": 1250000.0,
  "reasons": [
    "Share of the sender's balance sent: 100% (typical 159%)",
    "Sender's balance: 1,250,000 (typical 13,067)",
    "Recipient's balance: 0 (typical 26,412)"
  ]
}
```

The review threshold is set on the validation days so that a typical day sends about 200 alerts to
the team. Payment types that never carry fraud (payments, cash-in, debit) are allowed and marked out
of scope. Bad input gets a clear 422 error, and every decision is logged without account numbers.

**Drift monitoring.** `python -m src.monitor` compares the Population Stability Index (PSI) of the
watched features and the score against the validation days, for the normal test days and for the
shifted days 18-31, where PaySim's normal traffic collapses. A useful monitor stays quiet on the
first and raises the alarm on the second, and this one does:

| | Validation days (reference) | Test days 16-17 | Shifted days 18-31 |
| --- | --- | --- | --- |
| Features flagged (PSI above 0.25) | | none | recipient's payments and money received in the last 24 hours (PSI 1.30 and 1.04) |
| Review alerts a day | 199 | 236 | 211 |
| **Share of transactions sent to review** | 0.11% | 0.13% | **1.91%** |

The alert count barely moves on the shifted days, because traffic has fallen about tenfold, but the
share sent to review jumps 17 times. The model score's own PSI stays low (0.03): PSI weighs the bulk
of transactions, and the change is in the risky tail, which is why the review share is watched too.
`--from-log` runs the same check on what the API has scored.

![Drift monitor](reports/monitoring/psi_by_period.png)

**Docker.** `docker build -t fraud-api .` then `docker run -p 8000:8000 fraud-api`. The image pins
the exact library versions that trained the model, runs as a non-root user and has a health check.
CI builds it and calls the running container on every push.

## Roadmap

1. ✅ Data load, leakage audit, SQL behaviour features, time-based split, rules baseline
2. ✅ Isolation Forest vs LightGBM vs hybrid, leakage demonstration, robustness check
3. ✅ Alert policy in money: calibration, expected-loss ranking, value of one more daily review
4. ✅ Reason codes for every alert and an analysis of the fraud that gets through
5. ✅ Real-time scoring API, drift monitoring, Docker

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pytest                           # unit tests

python -m src.pipeline --sample  # synthetic sample, a few seconds
python -m src.train_models --sample
python -m src.alert_policy --sample
python -m src.explain_alerts --sample
python -m src.build_serving --sample
python -m src.pipeline           # stage 1 on the real data (downloads PaySim with your Kaggle key)
python -m src.train_models       # stage 2: models (about 20-40 min; --quick for a few minutes)
python -m src.train_models --replot  # redraw the stage 2 chart without retraining
python -m src.alert_policy       # stage 3: alert policy in money
python -m src.explain_alerts     # stage 4: reason codes and missed-fraud analysis
python -m src.build_serving      # stage 5: package for the API
python -m src.monitor            #          drift monitoring
uvicorn src.api:app --port 8000  #          scoring API
```

## Project structure

```
config/config.yaml        paths, feature list, forbidden columns, split, rules, alert budget
sql/features/             feature logic, one SELECT per file, run in order
src/                      pipeline code for all five stages, the API and drift monitoring
tests/                    unit tests with hand-checked expected values
docs/decision_log.md      decisions and the reasons behind them
Dockerfile                serving image for the API
.github/workflows/ci.yml  tests, every stage on synthetic data, and the Docker API
```

## Author

**Ann Wahu**, data scientist. [Portfolio](https://wahu-dev.github.io) ·
[LinkedIn](https://www.linkedin.com/in/ann-wahu/) · [GitHub](https://github.com/wahu-dev)
