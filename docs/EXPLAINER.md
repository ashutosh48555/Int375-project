# Explainer: how to defend every part of this project

This is the document to read before an interview. It says what each part does, why it is there, where every number comes from, and what the honest weak spots are. All figures are from `artifacts/inspection_triage_metrics.json`, written by `python -m defect_risk.train`; the tests in `tests/` fail if the committed model stops reproducing them.

## The project in 30 seconds

A factory inspects every production batch. Most batches (84%) turn out to be high-defect, so inspection is needed, but the other 16% are fine and inspecting them is wasted work. I built a model that scores each batch's risk of being high-defect and fast-tracks the low-risk ones. Missing a bad batch is assumed to cost 10 times an unnecessary inspection, so the cut-off is tuned for cost, not accuracy. On 648 batches the model never saw, it fast-tracks 65% of the good batches and lets through 3 of 545 bad ones, which cuts expected QA cost by 36% against inspecting everything.

## The data

- 3,240 batches, 16 numeric signals per batch (production volume, sampled defect rate, quality score, maintenance hours, energy use and so on), one label `DefectStatus` (1 = high-defect batch).
- Public synthetic dataset from Kaggle ("Predicting Manufacturing Defects"). No timestamps, machines or lot IDs.
- 84.0% of batches are label 1. That imbalance shapes every decision below.

## Why each part exists

| Part | What it does | Why it is needed | What goes wrong without it |
|---|---|---|---|
| Schema with valid ranges (`config.py`, `data.py`) | Rejects missing columns, wrong types and out-of-range values | A model silently scores garbage | A typo like quality 250 gets a confident answer |
| Stratified 80/20 split, hold-out used once | Keeps 648 batches aside until the very end | The only honest estimate of new-batch performance | Every tuning choice leaks into the score you report |
| 5-fold CV on the 80% | Compares 8 candidates on 2,592 batches | 648 rows is too few to rank models reliably | You pick the model that got lucky on one split |
| Majority-class and rule baselines | "Predict defect for all" and a 4-threshold rule | Shows what the model must beat | An 84% accuracy looks good when it is free |
| Cost-based threshold | Picks the cut-off that minimises 10 × misses + 1 × false alarms on out-of-fold scores | 0.5 is arbitrary; the business cost is not symmetric | The model optimises the wrong thing |
| SMOTE inside the pipeline | Oversamples only training folds | Oversampling before CV copies validation rows into training | CV scores look better than reality |
| Bootstrap 95% intervals | Resamples the hold-out 1,000 times | Shows how much a 648-row score can move | A single number hides that 3 misses vs 6 misses is noise |
| Calibration table and ECE | Checks if "10% risk" means 10% of such batches are bad | Users read the score as a probability | A score of 0.02 could really mean 20% |
| Shuffled-label check | Re-runs CV with the labels scrambled | A leak would still find "signal" in noise | Leakage hides behind a good-looking AUC |
| SHAP reasons | Splits each score into per-signal pushes up or down | QA staff need a reason, not just a number | Nobody trusts or can debug a black box |
| FastAPI service + Docker | `/predict` returns risk, decision and top 3 reasons | How another system would call the model | The model only works inside a notebook |
| Streamlit app | Single batch, file upload, cost slider, evidence page | How a person would use and check it | The work is invisible to a recruiter |
| CI retrain check | GitHub Actions retrains and diffs the metrics | Proves the published numbers are reproducible | Numbers in the README drift from the code |

## Every number, defined with the real arithmetic

The model outputs `p` = probability the batch is high-defect. A batch goes to **full QA** if `p >= 0.11`, otherwise it is **fast-tracked**.

Hold-out confusion at 0.11 (648 batches: 545 bad, 103 good):

| | Sent to full QA | Fast-tracked |
|---|---|---|
| Really high-defect (545) | 542 | **3** (missed) |
| Really acceptable (103) | 36 (false alarm) | **67** |

- **Missed-defect rate** = 3 / 545 = **0.55%**. Bad batches that skip full QA.
- **Fast-track rate** = 67 / 103 = **65.0%**. Good batches that skip full QA. This is the saving.
- **Expected cost per 1,000 batches** = (10 × misses + 1 × false alarms) / batches × 1,000 = (10 × 3 + 36) / 648 × 1,000 = **101.9**.
- **Inspect everything** = every good batch is a false alarm = 103 / 648 × 1,000 = **159.0**. So the model is (159.0 − 101.9) / 159.0 = **36% cheaper**.
- **Rule baseline** on the same hold-out: 6 misses, 28 false alarms → (60 + 28) / 648 × 1,000 = **135.8**. The model is 25% cheaper than the rule.
- **Threshold 0.11** was chosen on out-of-fold CV scores, never on the hold-out. It is low because a miss costs 10×: the model only fast-tracks a batch when it is quite sure the batch is fine. In rough terms the break-even point is cost_fa / (cost_fa + cost_miss) = 1 / 11 ≈ 0.09, and the search landed at 0.11.
- **Accuracy 94.0%** is reported but not used to choose anything: predicting "defect" for every batch already scores 84%.
- **ROC-AUC 0.846**: pick one bad and one good batch at random; 84.6% of the time the bad one gets the higher score.
- **PR-AUC (acceptable class) 0.768**: how well the model finds the rare good batches. The no-skill level is their share, 0.159.
- **Brier 0.050**: mean squared gap between `p` and the 0/1 outcome. Lower is better; always guessing 0.84 gives 0.134.

### Cross-validation vs hold-out

| | CV (2,592 batches, out-of-fold) | Hold-out (648) |
|---|---|---|
| Missed defects | 0.23% | 0.55% |
| Good batches fast-tracked | 76.6% | 65.0% |
| Cost / 1,000 | 56.7 | 101.9 |
| Inspect everything | 159.7 | 159.0 |

The hold-out is worse mainly because of the 3 misses: at 10 cost units each they are 30 of the 66 units. With only 103 good batches, a handful of rows moves the result a lot, which is exactly what the confidence interval says.

### 95% confidence intervals (bootstrap on the hold-out, threshold fixed)

- Cost per 1,000: **57.1 to 171.3**
- Missed-defect rate: 0% to 1.3%
- Fast-track rate: 55.9% to 74.1%

The top of the cost interval (171) is above inspect-everything (159). Say this plainly if asked: the hold-out alone cannot prove at 95% that the model beats inspecting everything. The CV result on 4× more data (56.7 vs 159.7) is the steadier evidence, and both agree on the direction.

### Calibration: does "risk 10%" mean 10%?

Hold-out batches grouped by score:

| Score band | Batches | Average score | Actually high-defect |
|---|---|---|---|
| 0–10% | 69 | 2.1% | 4.3% (3 of 69) |
| 10–30% | 10 | 17.5% | 10% |
| 30–50% | 0 | – | – |
| 50–70% | 1 | 60.4% | 100% |
| 70–90% | 15 | 83.7% | 100% |
| 90–100% | 553 | 98.5% | 94.9% |

Expected calibration error (ECE) = 0.038: on average the score is about 4 percentage points off the observed rate. Two honest observations: in the fast-track zone the model is slightly optimistic (says 2%, reality 4%), and at the top it is slightly overconfident (says 98.5%, reality 95%). Few batches land in the middle, so the model is mostly sure one way or the other.

### Sanity checks

- Duplicate rows: 0. Rows in both train and test: 0.
- CV ROC-AUC with real labels: 0.912. With labels shuffled at random: **0.509**, i.e. coin-flip. If the pipeline leaked information through features, indexes or resampling, the shuffled run would still score well above 0.5.

## The model choice

Eight candidates, compared on 5-fold CV cost (lower is better): majority class 159.7, threshold rule 98.4, logistic regression 148.9, random forest 68.7, random forest + SMOTE 74.1, **HistGradientBoosting 56.7**, HGB + 10 hand-made ratio features 62.5, XGBoost 61.7.

- HistGradientBoosting won on cost and on PR-AUC (0.871 vs XGBoost's 0.868). The gap to XGBoost is small; the deciding points are that it was cheapest in CV and needs no extra library at serving time.
- Logistic regression fails because the label behaves like "any one of several thresholds is crossed", which a single linear boundary can't express.
- SMOTE did not help (74.1 vs 68.7 without it). Gradient boosting with a tuned threshold already handles the imbalance.
- The ratio features did not help either, so the shipped model uses the 16 raw signals. Reporting a feature idea that failed is a strength, not a weakness.

## What the data really says

- The label is close to a rule: `MaintenanceHours > 10 OR DefectRate > 3.01 OR QualityScore < 74.5 OR ProductionVolume > 803` already reaches 96% CV accuracy. The remaining errors look like label noise, so ~96% accuracy is a ceiling.
- The model earns its place by ranking: because it gives a graded score, the cut-off can be moved to trade misses against inspections. The rule is yes or no and cannot do that.
- SHAP ranks the same four signals highest: maintenance hours, sampled defect rate, quality score, production volume.

### The 3 missed batches

All three got scores of 0.9% to 1.6%, far below the cut-off, and the hand-written rule misses all three as well. Nothing in their 16 signals separates them from good batches. They look like the label noise above, not a bug.

### Negative result: predicting before production

The `pre_production` scenario removes the two inspection results (defect rate and quality score) to see if risk can be predicted before a run. CV ROC-AUC drops to 0.80 (hold-out 0.73), and at 10:1 costs the best threshold ends up flagging every batch, i.e. no better than inspecting everything (159.0 vs 159.0). Conclusion: this data can't support that use case; it would need machine, operator, material-lot or sensor data.

## The cost ratio is an assumption, so the app lets you move it

The trade-off tab re-picks the threshold for any miss cost from 1× to 50×, always on CV scores, then shows the result on the hold-out. Some points:

| A miss costs | Cut-off | Model cost / 1,000 | Inspect everything | Rule |
|---|---|---|---|---|
| 1× | 0.33 | 49.4 | 159.0 | 52.5 |
| 10× (default) | 0.11 | 101.9 | 159.0 | 135.8 |
| 20× | 0.11 | 148.1 | 159.0 | 228.4 |
| 50× | 0.04 | 300.9 | 159.0 | 506.2 |

At 50× both the model and the rule are more expensive than inspecting everything on the hold-out, and the app says so. The 3 bad batches that the model scores below 2% are what drive this: no cut-off above 0.02 catches them: at 50× they cost 150 units on their own. The honest reading: if a missed bad batch is that costly, inspect everything; this model pays off when a miss costs up to roughly 20 inspections.

## What the app shows, and where each number comes from

- **Check a batch**: set the 16 signals (4 main ones as sliders, 12 in a fold-out). The verdict and risk come from the saved model; "What drove this call" is the batch's SHAP values, the same numbers the API returns. Three example buttons load real hold-out batches: one clearly fine, one clearly bad, one near the cut-off.
- **Check a file**: upload a CSV with the 16 columns; every row gets risk, decision and top reason. If the file also has `DefectStatus`, the app counts misses. Bad files get a specific error message.
- **Set the trade-off**: the cost slider, the cost curve over every cut-off, and the hold-out table above.
- **Why trust it**: the protocol, baselines, intervals, calibration chart, sanity checks and limitations from this document.

## Limitations to state before you're asked

1. Synthetic data, no time or machine information, so no time-based split. The results show the method, not a real factory's savings.
2. The 10:1 cost ratio is assumed. The app shows how the answer changes.
3. 103 good batches in the hold-out → wide intervals.
4. Units of the signals are not documented in the source, so the app shows valid ranges instead of units.
5. The score is slightly optimistic in the fast-track zone (2% predicted, 4% observed). In production I would recalibrate on fresh labelled batches.

## If this went to a real factory

- Log every decision and the later QA result, then re-check misses, fast-track rate and calibration each month.
- Watch input drift: if maintenance hours or production volume move outside the training ranges, the schema already rejects the batch; gradual shifts need a drift alert.
- Start in shadow mode: score batches but inspect all of them for a few weeks, and compare.
- Get the real cost of a miss and of an inspection from the plant, and set the cut-off from those.

## Likely interview questions

**Why not just report accuracy?** 84% of batches are high-defect, so "always defect" scores 84% and saves nothing. I optimise expected cost and report the rates that matter: misses and fast-tracks.

**How do you know there's no leakage?** The hold-out is split off first and used once. Thresholds and model choice use out-of-fold CV only. SMOTE sits inside the pipeline. No row is in both sets, and with shuffled labels the same pipeline scores AUC 0.51.

**Why is the hold-out worse than CV?** Small sample. Three misses are 30 of the 66 cost units. The bootstrap interval 57–171 covers the CV figure.

**Why threshold 0.11 and not 0.5?** A miss costs 10× a false alarm, so fast-tracking only pays when the model is very sure. The threshold that minimises cost on CV scores is 0.11.

**What is SHAP doing?** For tree models it splits the model's output (in log-odds) into one contribution per signal, and the contributions add back up to the score. A test checks that they do.

**Why HistGradientBoosting?** Lowest CV cost of eight candidates, best PR-AUC for the rare class, and no extra dependency. XGBoost was close.

**What would you do with more time?** Real plant data with time and machine IDs, a time-based split, cost figures from the plant, recalibration, and a shadow-mode trial.

**What did not work?** Domain ratio features, SMOTE, and predicting before production. All three are measured and reported.
