# Decision log

Decisions that shape the results, with the reason and what was rejected. Newest stage last.

## Stage 1: data, leakage and the rules baseline

**Score only TRANSFER and CASH_OUT.** All fraud in PaySim is in these two types. The other types
(payments, cash-in, debit) are allowed by default and monitored separately. This removes more than
half the traffic from the model's job without missing a single fraud.

**Exclude post-transaction balances and "balance errors".** `newbalanceOrig`, `newbalanceDest`
and the gap between balance change and amount separate fraud almost perfectly, which is why many
public notebooks report 0.99+ scores. A real system decides *before* the money moves, so these
values do not exist yet; in a real ledger the "error" is zero by construction, so in PaySim it is a
simulator artefact. They are kept only for the leakage audit, which shows how strong they are.

**Exclude `isFlaggedFraud` as a feature.** It is the output of the existing rule system. It is kept
as the "current system" baseline instead.

**Behaviour features use only earlier hours.** The data has no order within an hour, so a window
that included the current hour could let a transaction see activity that happened after it. Every
history feature uses `RANGE ... 1 PRECEDING`. Two tests prove it: adding a future transaction, or
another transaction in the same hour, changes no existing feature.

**History on the recipient side.** Almost every sender in PaySim appears once, so sender velocity
features carry little signal. Recipients repeat, and money mules show up as recipients that receive
from many senders in a short time. Sender history is kept (`orig_prior_txns`) so the audit shows this.

**Time-based split inside the realistic period, plus a separate stress test.** A per-day profile
showed that fraud stays steady at about 260 a day for the whole month, while normal traffic is
realistic (150,000-200,000 transactions a day) only on days 1-2 and 6-17. On days 3-5 and 18-31 it
almost stops, and day 31 is 272 transactions that are all fraud. These are simulator artefacts. A
first split that tested on days 24-31 had a 2.6% fraud rate, 14 times the normal 0.19%, which would
have flattered every precision number. So:

| Period | Days | Use |
| --- | --- | --- |
| Train | 1-13 | fit the models |
| Valid | 14-15 | tune them |
| Test | 16-17 | headline results, at a realistic fraud rate |
| Shifted | 18-31 | separate stress test: how the model behaves when traffic suddenly changes |

A random split was rejected: it would let the model learn from the same days (and the same mule
accounts) it is tested on, which overstates performance.

**The ceiling under a budget.** At about 260 frauds a day and 200 reviews a day, no method can catch
more than roughly 75% of fraud by count. Results are reported against that ceiling.

**Precision-recall metrics and alert budgets.** With fraud around 0.1% of all transactions, ROC-AUC
looks good even for weak models. The headline numbers are PR-AUC, recall and **fraud value caught**
within a **daily alert budget** (200 reviews per day), because that is how a fraud operations team
is measured.

**The existing flag barely works.** On the first run, `isFlaggedFraud` caught 10 of 2,120 frauds
in the test days. The three rules together caught 96% of fraud, but only by raising about 7,000 alerts
a day; limited to the top 200 a day, they caught about a third. This is the operational problem the
model has to solve: not finding fraud at all costs, but finding it within the team's capacity.

**A rules baseline first.** Three readable rules (large amount, account drained, large transfer to
a new recipient) set the bar. Any model in stage 2 must beat them on the same test days and the same
budget, or it has not earned its complexity.

## Stage 2: models

**Four approaches on the same footing.** Rules, Isolation Forest (no labels), LightGBM, and a hybrid
(LightGBM with the anomaly score as an extra feature) are scored on the same days, at the same daily
alert budgets, with the same metrics. The champion is chosen by PR-AUC on the validation days (14-15)
only; the test days (16-17) are used once, at the end.

**Why an unsupervised model at all.** Fraud labels arrive late and only describe fraud already seen.
An anomaly score can flag new patterns. It is fitted on the training days without labels, as it would
be in production, and kept even if it loses, because the comparison itself is the finding.

**PR-AUC for early stopping and selection.** At 0.16% fraud, ROC-AUC barely separates models.
Average precision does.

**No class re-weighting.** Stage 3 multiplies the fraud probability by the amount at risk to rank
alerts by expected loss, so probabilities must stay honest. Imbalance is handled by the metrics and
the alert budget instead.

**Random search, not Optuna.** Eight seeded configurations over conservative ranges, each with early
stopping on the validation days. It is reproducible, needs no extra dependency, and the credit
project already demonstrates Optuna.

**A deliberate leakage demonstration.** The same LightGBM settings are trained once more WITH the
post-transaction columns. It can never be chosen as champion (a test enforces this). Its score shows
how much of the "0.99" reported in public notebooks comes from information a real system would not
have at decision time.

**Statistical check.** The champion's PR-AUC gain over the rules on the test days comes with a paired
bootstrap 95% confidence interval.

## Stage 3: alert policy in money

**Rank by expected loss, not only by probability.** A 30% chance of losing 10,000 matters more than
a 90% chance of losing 100. Ranking alerts by probability x amount protects more money within the
same review budget; ranking by probability catches more individual frauds. Both are reported, because
which one a business wants is a policy choice, not a modelling one.

**Calibrate on the validation days.** Expected loss needs honest probabilities. An isotonic
calibrator is fitted on days 14-15 and checked on days 16-17; the test days never tune anything.

**Marginal value of a review.** The most robust number for sizing a fraud team is how much extra fraud
value one more daily review stops. It depends on the model and the data, not on the cost assumptions,
so it can be compared directly with what an analyst costs.

**Assumptions are explicit and editable.** Review cost, the goodwill cost of holding a genuine
payment, and the share of caught fraud actually stopped are set in `config/config.yaml`. PaySim does
not name its currency, so money is reported in its own units.

## Stage 2 revisited: a result that was too good

**What the first run showed.** Without any post-transaction column, LightGBM reached a test PR-AUC
of about 0.99 and caught 397 of 572 frauds at 200 reviews a day, against a ceiling of 400. The leaky
model was no better. Almost 60% of the model's gain came from one feature, the amount as a share of
the sender's balance.

**Why.** PaySim's fraud generator almost always sends the sender's exact balance. Emptying an
account is a real fraud signal, but real fraudsters are not this regular, and real customers do
sometimes move their whole balance. So the near-perfect score is mostly a property of the simulator,
not proof that the model would perform this well on real payments.

**What was done about it.** A robustness model is trained with every feature that reveals the
sender's balance removed (balance, zero-balance flag, amount-to-balance ratio, drain flag). It shows
what the recipient behaviour and amount features catch on their own: a more realistic expectation
for production. It is reported beside the champion and can never be chosen as champion.

**Early stopping on log loss.** On data this separable, stopping on PR-AUC halted one model after a
single tree, giving coarse probabilities with many ties, which hurt the expected-loss ranking. Trees
now stop on log loss, which keeps refining the probabilities; trials are still chosen by PR-AUC.

**Full-run results (test days 16-17, 200 reviews a day).** The champion (LightGBM, chosen on the
validation days) catches 400 of 572 frauds, the ceiling. The robustness model without sender-balance
features catches 273 (48%) and 87% of fraud value, against 46 (8%) for the rules: about six times
better, and the figure to expect on real payments. The leakage model scores no better than the
champion. Calibration is close to exact (predicted 0.163% fraud, actual 0.163%), so the expected-loss
ranking can be trusted: it stops 98% of fraud value at 200 reviews a day, against 74% when alerts are
ranked by probability.

## Stage 4: reason codes and missed fraud

**Reasons from TreeSHAP, not from a separate explainer.** LightGBM computes exact SHAP contributions
for its own trees (`pred_contrib=True`), so the reasons describe the model that made the decision.
Only features that pushed the score up become reasons, and each shows the transaction's value beside
the median of genuine training transactions, so an investigator can judge it at a glance.

**One reason per idea.** "Share of the balance sent: 100%" and "Empties the account" are the same
fact, as are the amount and its log. Their contributions are added together and shown once.

**Error analysis on the realistic model.** The champion misses fraud only for lack of review capacity,
so its misses teach little. The model without sender-balance features is the one whose blind spots
matter: the analysis compares the frauds it caught with those it missed at 200 reviews a day.

**The robustness model is now saved with the stage 2 models.** For older bundles, stage 4 refits it
from the saved settings, which reproduces it exactly (fixed seed, same early stopping).

## Stage 5: serving and monitoring

**The API takes raw transactions, not features.** A payments system knows the transaction and can
look up the recipient's recent history; it should not have to reproduce the model's feature
engineering. The API derives every feature itself, and a test checks it against the SQL for every
row of the test warehouse, so a change on one side without the other fails CI.

**A per-transaction threshold from a daily budget.** The team reviews about 200 alerts a day, but a
real-time API decides one payment at a time. The threshold is the expected loss of the 200th alert
on each validation day (median over days). In production the case queue would still rank alerts by
expected loss, so a busy day does not overflow the team.

**Reasons only for reviews.** Allowed payments need no explanation, and computing reasons for every
payment would slow the hot path.

**Which features to watch for drift.** The recipient's age and all-time payment count grow by
construction, because PaySim's history starts on day 1: PSI flagged them even on the normal test
days. The monitor watches the rolling 24-hour versions instead, which do not trend. The model still
uses the cumulative features, which is a limitation: in production they would be computed over a
fixed look-back window (say 90 days), so their distribution stays stable.

**A real shift to test the monitor.** Instead of simulating a downturn, the monitor is checked on
PaySim's own shifted days (18-31), where normal traffic collapses. A useful monitor must stay quiet
on the test days and flag this period.

**Monitor the raw score, not the calibrated probability.** After calibration almost every
transaction's probability is exactly 0, so PSI's ten bins collapsed into one and the score showed
no drift at all, even on the shifted days. The monitor now uses the model's raw score as log-odds,
which stays continuous.

**Watch the share sent to review, not only the count.** On the shifted days the team still gets
about 200 alerts a day, but out of about ten times fewer transactions. The share of transactions
sent to review is the number an operations team would notice first, so the monitor reports both.
