# Defect Risk: cost-aware QA triage for manufacturing batches

![CI](https://github.com/ashutosh48555/Int375-project/actions/workflows/ci.yml/badge.svg)

A model that decides, for each production batch, whether it needs **full QA** or can be **fast-tracked**, tuned so that the rare *missed* high-defect batch is weighted 10× an unnecessary inspection. It ships with a leakage-free training pipeline, a transparent rule baseline, SHAP explanations, a FastAPI service, a Streamlit app for QA staff, tests and CI.

**Preparing to talk about it?** [`docs/EXPLAINER.md`](docs/EXPLAINER.md) explains why each part exists, defines every metric with the real arithmetic, and lists the limitations and likely interview questions.

## Results

Hold-out set: 648 batches (20%, stratified), never used for model or threshold choice. Cross-validation: 5-fold on the other 2,592.

| Policy (inspection triage) | Missed high-defect batches | Acceptable batches fast-tracked | Expected cost / 1,000 batches |
|---|---|---|---|
| Inspect every batch (status quo) | 0% | 0% | 159.0 |
| Hand-written threshold rule (learned on train) | 1.1% | 72.8% | 135.8 |
| **Gradient boosting, cost-tuned threshold** | **0.55%** (3 of 545) | **65.0%** (67 of 103) | **101.9** |

- On the hold-out, the model cuts expected QA cost by **36%** against inspecting everything and by **25%** against the rule baseline. The 95% bootstrap interval for its cost is 57 to 171 per 1,000: the hold-out has only 103 acceptable batches, so treat the cross-validated figure as the steadier estimate.
- In 5-fold CV the same model costs **56.7** per 1,000 (vs 159.7 for inspecting everything and 98.4 for the rule), missing 0.23% of high-defect batches while fast-tracking 77% of acceptable ones.
- Hold-out ROC-AUC 0.846, PR-AUC (acceptable class) 0.768, Brier 0.050. Every number above is produced by `python -m defect_risk.train` and stored in [`artifacts/inspection_triage_metrics.json`](artifacts/inspection_triage_metrics.json); a test checks the committed model still reproduces it.

![Cost vs threshold](reports/figures/inspection_triage_cost_curve.png)

### Model comparison (5-fold CV, inspection triage)

| Model | PR-AUC (acceptable) | Accuracy | Missed defects | Fast-tracked | Cost / 1,000 |
|---|---|---|---|---|---|
| Majority class | 0.159 | 0.840 | 0% | 0% | 159.7 |
| Threshold rule | – | 0.961 | 0.78% | 79.5% | 98.4 |
| Logistic regression | 0.617 | 0.851 | 0% | 6.8% | 148.9 |
| Random forest | 0.836 | 0.963 | 0.41% | 78.7% | 68.7 |
| Random forest + SMOTE (inside CV) | 0.848 | 0.957 | 0.41% | 75.4% | 74.1 |
| **HistGradientBoosting** | **0.871** | 0.961 | 0.23% | 76.6% | **56.7** |
| HistGradientBoosting + domain features | 0.865 | 0.958 | 0.28% | 75.4% | 62.5 |
| XGBoost | 0.868 | 0.952 | 0.18% | 71.0% | 61.7 |

Each model's threshold is picked on its own out-of-fold predictions; the lowest-cost model wins.

## What the data actually says

- **The label is almost a rule.** A four-threshold rule found by search on the training data, `MaintenanceHours > 10 OR DefectRate > 3.01 OR QualityScore < 74.5 OR ProductionVolume > 803`, reaches 96% accuracy in CV, the same as the best ML models. The remaining errors look like label noise, so ~96% accuracy is a ceiling, not a target. ML still earns its place by ranking batches well enough to trade misses against inspections, which the rule cannot do.
- **Accuracy is the wrong metric here.** 84% of batches are high-defect, so predicting "defect" for everything already scores 84%. The pipeline optimises expected cost and reports PR-AUC for the minority (acceptable) class.
- **Hand-made ratio features don't help.** Adding ten domain ratios (cost per unit, maintenance per unit, quality/defect ratio, …) did not improve CV cost or PR-AUC, so the shipped model uses the 16 raw signals.
- **SHAP agrees with the rule:** maintenance hours, sampled defect rate, quality score and production volume dominate.

![SHAP summary](reports/figures/inspection_triage_shap.png)

### Negative result: predicting before production

The `pre_production` scenario drops the two inspection outcomes (`DefectRate`, `QualityScore`) to ask whether risk can be predicted before a run starts. It can't, usefully: CV ROC-AUC is ~0.80 but no model beats "inspect everything" at a 10:1 cost ratio (hold-out cost 159.0 vs 159.0). Maintenance hours and production volume carry the remaining signal; a real deployment would need richer process data (sensor traces, machine IDs, operator, material lots) for this use case.

## The app

`streamlit run app/streamlit_app.py` opens a release-check tool with four tabs:

- **Check a batch**: set the signals, get *Send to full QA* or *Fast-track release*, the risk against the cut-off, and the SHAP reasons for that batch. Example buttons load real hold-out batches.
- **Check a file**: upload a CSV of batches, get a decision and top reason per row, download the results. A sample file is provided.
- **Set the trade-off**: change how much a missed bad batch costs; the cut-off is re-picked on cross-validation scores (never the hold-out) and the hold-out result updates.
- **Why trust it**: protocol, baselines, confidence intervals, calibration, sanity checks and limitations.

### Deploy it (Streamlit Community Cloud)

Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, create a new app, and point it at this repository, branch `main`, main file `app/streamlit_app.py`, Python 3.12. It installs `requirements.txt` and reads the committed model from `artifacts/`; no secrets are needed.

## How it works

```
data/                     raw dataset (3,240 batches, 16 signals + DefectStatus)
src/defect_risk/
  config.py               schema with valid ranges, scenarios, cost model
  data.py                 loading + schema validation (columns, types, ranges)
  features.py             domain ratios as a leakage-safe sklearn transformer
  rules.py                transparent threshold-rule baseline
  models.py               candidate models (SMOTE kept inside the pipeline)
  metrics.py              cost, missed-defect rate, fast-track rate, bootstrap CIs, calibration
  tradeoff.py             re-picks the cut-off for any miss cost, from saved CV scores
  explain.py              per-batch SHAP reasons (used by the API and the app)
  train.py                CV comparison -> cost-based threshold -> single hold-out eval
  report.py               cost curve, PR curve, calibration, SHAP
  predict.py              load the model bundle and score batches
api/main.py               FastAPI: /predict (risk, decision, top 3 reasons), /health, /model-info
app/streamlit_app.py      release-check app (see above); app/ui.py holds its styling
artifacts/                trained models, metrics JSON, saved CV and hold-out scores
docs/EXPLAINER.md         interview guide: why each part, every number, limitations
reports/figures/          generated plots
notebooks/                original exploration notebook
tests/                    schema, features, rules, metrics, calibration, SHAP, training, API, app (pytest)
```

Training protocol: stratified 80/20 split → 5-fold stratified CV on the 80% for every candidate → cost-minimising threshold from out-of-fold scores → pick the cheapest model → refit on the 80% → evaluate once on the 20%.

Checks recorded with every run: no duplicate rows, no row in both splits, and the same pipeline trained on shuffled labels scores CV ROC-AUC 0.51 (real labels: 0.91). Calibration on the hold-out: expected calibration error 0.038.

## Run it

Python 3.12+.

```bash
pip install -r requirements-dev.txt && pip install -e .

python -m defect_risk.train            # both scenarios, writes artifacts/
python -m defect_risk.report           # figures + SHAP
pytest -q                              # 29 tests

uvicorn api.main:app --reload          # http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py     # release-check app
docker build -t defect-risk . && docker run -p 8000:8000 defect-risk
```

Example request:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '[{
  "ProductionVolume": 500, "ProductionCost": 12000, "SupplierQuality": 90, "DeliveryDelay": 2,
  "DefectRate": 1.5, "QualityScore": 90, "MaintenanceHours": 5, "DowntimePercentage": 2.5,
  "InventoryTurnover": 6, "StockoutRate": 0.05, "WorkerProductivity": 90, "SafetyIncidents": 4,
  "EnergyConsumption": 3000, "EnergyEfficiency": 0.3, "AdditiveProcessTime": 5.5,
  "AdditiveMaterialCost": 300}]'
```

## Limitations

- The dataset is a public synthetic set ([Kaggle: Predicting Manufacturing Defects](https://www.kaggle.com/datasets/rabieelkharoua/predicting-manufacturing-defects-dataset)); there are no timestamps, machines or lots, so there is no time-based or group-based split. Results show the method, not a factory's real savings.
- The 10:1 cost ratio is an assumption; change `COST_MISSED_DEFECT` in `config.py` and retrain to see a different operating point.
- The hold-out has 103 acceptable batches, hence the wide bootstrap intervals.
- Scores are slightly optimistic in the fast-track zone (2.1% predicted vs 4.3% observed on the hold-out); a real deployment would recalibrate on fresh labelled batches.
- The source doesn't document units for the signals, so the app shows valid ranges instead of units.
