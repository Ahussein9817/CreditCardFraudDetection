# Credit Card Fraud Detection & Risk Monitoring System

## Problem

Fraud is rare — well under 1% of transactions — which makes overall accuracy a
misleading measure of model quality. A classifier that predicts "legitimate"
for every single transaction in this dataset scores **99.42% accuracy** while
catching **zero fraud**. The real operational objective is to maximize fraud
capture while controlling:

- False positives (legitimate customers wrongly flagged)
- Investigator review volume (alerts must fit within realistic capacity)
- The tradeoff between the two, at an explicitly chosen operating point —
  not a default 0.5 threshold picked by accident

This project treats fraud detection as an **operational decision problem**,
not just a classification problem: model choice, decision thresholds, false
positives, investigator capacity, explainability, and monitoring all have to
work together for a fraud system to be genuinely useful.

## Upgrade: cardholder history and XGBoost

The original model judged each transaction on its own. The upgrade adds what the
card did before (spend against its usual amount, recent transaction counts, first
time at a merchant or category), tunes three model families, calibrates the score
and alerts on expected money. All data is simulated.

**Test set, 555,719 transactions, 2,145 frauds, scored once with every choice frozen:**

| Measure | Original | Upgraded |
|---|---|---|
| PR-AUC | 0.877 | **0.976** |
| Fraud caught (recall) | 90.9% | **93.8%** |
| Precision | 42.4% | **77.6%** |
| Alerts to review | 4,604 | **2,591** |
| Fraud dollars caught | 98.9% | 99.2% |
| Money lost, assumed costs | $40,383 | **$22,848** |

**The upgrade did not pass its own adoption rule.** The rule, set before modeling,
required PR-AUC and fraud dollars caught to both improve with a 95% interval above
zero. Intervals resample whole cards (924 of them), 1,000 times.

| Difference, upgraded minus original | Value | 95% interval | Part of the rule |
|---|---|---|---|
| PR-AUC | +0.099 | +0.084 to +0.116 | yes, passed |
| Fraud dollars caught | +0.3 points | -0.17 to +0.76 points | yes, **failed** |
| Money lost | -$17,535 | -$22,815 to -$12,399 | no, secondary |

The original already caught 98.9% of fraud dollars, which left little to gain. The
scoring endpoint serves the upgraded model anyway, for its lower review load and
money lost. That is a judgement made after seeing the result, not a pass.

### How it was built

- **History features** (`src/history.py`) use only strictly earlier transactions on
  the same card and never use fraud labels. Tests check that later rows cannot
  change earlier features.
- **Most of the gain is the features.** With the same Random Forest and default
  settings, adding them moved validation PR-AUC from 0.913 to 0.971.
- **Model choice** used three 6-week folds ending before the validation window,
  tuned with Optuna and tracked in MLflow. Mean fold PR-AUC: XGBoost 0.990,
  LightGBM 0.988, Random Forest 0.978.
- **Calibration** (sigmoid) turns the score into a probability.
- **Alert rule:** alert when `probability x amount` exceeds the cost of checking
  ($5 per review, plus $2 if the customer was legitimate). These costs are
  assumptions (`src/cost.py`). On the validation window the upgraded model lost
  less money than the original in all 18 cost settings tried.

The comparison changes the model and the alert rule together, so the money figure
does not separate the two. Recorded outputs are in `results/`
(`model_comparison.json`, `threshold_decision.json`, `frozen_before_test.json`,
`test_once.json`).

### Scoring endpoint

`src/api.py` takes one transaction plus the card's earlier transactions and returns
the probability, the alert decision and the expected loss. It stores nothing. It
computes features with the training code, and a test checks that one-at-a-time
scoring matches batch scoring.

```sh
python scripts/export_model.py      # writes service/artifacts/ (needs the data)
uvicorn api:app --app-dir src       # http://localhost:8000/docs
```

```sh
docker build -t fraud-scoring .
docker run --rm -p 8000:8000 fraud-scoring
```

It has no authentication and is a demonstration, not something to expose publicly
as it is.

The dashboard and the sections below describe the **original** model.

## Dataset

- **Source:** [Kaggle — Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (`fraudTrain.csv` / `fraudTest.csv`), a Sparkov-simulated dataset of synthetic cardholders and merchants with injected fraud.
- **Size:** 1,296,675 training transactions + 555,719 test transactions (1,852,394 total).
- **Fraud prevalence:** 0.579% in train, 0.386% in test (~1:173 to ~1:259 imbalance).
- **Time period:** 2019-01-01 through 2020-12-31. `fraudTest.csv` is not a random sample — it's Kaggle's own temporal continuation of `fraudTrain.csv`, picking up exactly where training data ends.
- **Features:** transaction amount, merchant category, cardholder demographics (age, gender, job, city population), cardholder and merchant geolocation, and timestamps. Unlike the classic anonymized `V1`–`V28` PCA fraud dataset, every feature here is genuinely interpretable.
- **Important limitation:** this is a *simulated* dataset. The fraud label reflects the simulator's own fraud-injection logic, not real-world chargebacks or investigator confirmations — see [Limitations](#limitations).

### Why this dataset, not the original

This repository originally used the classic anonymized ULB/Kaggle dataset
(`V1`–`V28` PCA features). That dataset could not be recovered (never
committed, though still available at
[kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)),
and the original pipeline had a real bug: SMOTE was applied in a way that
leaked information into evaluation, producing "perfect" Decision Tree scores
that were actually overfitting. Rather than resurrect a flawed baseline, this
project was rebuilt from scratch on a richer dataset — one whose interpretable
features unlock fraud rules and genuine explainability that anonymized PCA
components structurally cannot support. The original notebook, results, and a
detailed rationale are preserved in [`archive/old-2019-repo/`](archive/old-2019-repo/).

## Methodology

```
Data Audit → Split → Baseline → Model Comparison → Threshold Optimization
→ Risk Ranking → Error Analysis → Explainability → Fraud Rules → Monitoring
```

- **Split:** `fraudTest.csv` is held out until final evaluation (once for the original model, once for the upgrade). Validation is the last 6 weeks of `fraudTrain.csv` (2020-05-10 to 2020-06-21, 111,581 transactions); everything before that is training data (1,185,094 transactions).
- **Preprocessing:** row-local feature engineering (hour, day-of-week, age from date of birth, haversine distance between cardholder and merchant) plus a `ColumnTransformer` (scaling + one-hot encoding) fit only on the training split.
- **Imbalance handling:** compared empirically, not assumed. For Logistic Regression, class weighting and SMOTE (train-only, 10% target) barely moved PR-AUC (0.263 untouched vs. 0.183 class-weighted vs. 0.255 SMOTE) — the real effect was on threshold calibration, not ranking quality.

Full analysis lives in [`notebooks/`](notebooks/):
[`01_eda.ipynb`](notebooks/01_eda.ipynb) ·
[`02_modeling.ipynb`](notebooks/02_modeling.ipynb) ·
[`03_threshold_analysis.ipynb`](notebooks/03_threshold_analysis.ipynb) ·
[`04_error_analysis.ipynb`](notebooks/04_error_analysis.ipynb) (also covers explainability, fraud rules, and monitoring).

## Model Comparison

Evaluated on the validation split, class weighting applied to all three:

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.183 | 0.912 | 0.037 | 0.755 | 0.070 | 0.1190 |
| **Random Forest** | **0.913** | 0.992 | 0.908 | 0.837 | **0.871** | 0.0005 |
| XGBoost | 0.915 | **0.999** | 0.434 | 0.948 | 0.595 | 0.0075 |

Logistic Regression is decisively out. Random Forest and XGBoost are close —
threshold analysis (below) was used to make the final call rather than PR-AUC
alone.

## Selected Operating Point

Threshold chosen via **Option A: maximize recall subject to False Positive
Rate ≤ 0.5%**:

| Model | Threshold | Precision | Recall | FPR | Alerts |
|---|---|---|---|---|---|
| **Random Forest (selected)** | **0.12** | 0.539 | 0.918 | 0.0047 | 1,139 (1.02% of transactions) |
| XGBoost (alternative) | 0.68 | 0.530 | 0.931 | 0.0050 | 1,175 (1.05% of transactions) |

At this operating point the two models are close enough to call a tie.
**Random Forest was carried forward**: its threshold (0.12) sits in a flatter,
less sensitive part of its precision/recall curve than XGBoost's (0.68, near
the steep top end), and it's simpler to explain to investigators and via SHAP.
XGBoost remains a documented, nearly-tied alternative — this was a close call,
not a decisive win.

> At threshold 0.12, the model captures **91.8%** of fraudulent transactions
> while flagging only **1.02%** of all transactions for review.

![Confusion matrix at threshold 0.12](docs/screenshots/confusion_matrix.png)

*614 true positives, 525 false positives, 55 false negatives, 110,387 true negatives — pulled live from the Threshold Simulator page of the dashboard, which redraws this at whatever threshold the slider is set to.*

## Investigator Capacity

Ranking transactions by risk score (rather than a fixed threshold) concentrates
fraud sharply:

| Review capacity | Fraud captured | Precision@K | Recall@K |
|---|---|---|---|
| Top 0.5% | 530 / 669 | 94.98% | 79.22% |
| Top 1% | 614 / 669 | 55.02% | 91.78% |
| Top 2% | 648 / 669 | 29.03% | 96.86% |
| Top 5% | 658 / 669 | 11.79% | 98.36% |

> Reviewing the highest-risk **0.5%** of transactions captures **79%** of
> observed fraud at **95%** precision. An investigator team limited to
> reviewing just **1%** of transaction volume would still catch **over 90%**
> of fraud — the practical bottleneck is review capacity, not model quality.

## False-Positive Analysis

- **False positives are genuinely high-value**: mean $367 (median $112) vs.
  $66 for true negatives — confirmed by measurement, not assumed.
- **FP rate concentrates in card-not-present categories** (`grocery_net` 0.86%,
  `shopping_net` 0.74%, `misc_net` 0.73%) — the same categories that carry the
  most real fraud signal, per the EDA. The model isn't wrong to weight these
  categories heavily; it's imprecise about which specific transaction within
  them is fraud.
- **The model's real blind spot is low-amount fraud.** Missed fraud (false
  negatives) averages **$94** vs. **$584** for caught fraud. In three
  categories — `kids_pets`, `personal_care`, `travel` — the model actually
  **misses more fraud than it catches**. SHAP confirms this at the individual
  level: a $145.21 missed fraud case scored only 0.11, with amount itself
  being the single largest reason it wasn't flagged (SHAP contribution −0.25).
- **Geographic distance carries no signal on this dataset** — confirmed three
  independent ways: no separation in the raw EDA distributions, near-bottom
  SHAP importance (0.021, vs. amount's 0.247), and a standalone
  geographic-anomaly rule that performs *worse than the base fraud rate*
  (0.65% precision vs. 0.58% baseline). Real-world card-not-present fraud
  often shows geographic anomalies; this simulator doesn't encode that pattern.

### Fraud rules, tested empirically

| Rule | Precision | Recall |
|---|---|---|
| Unusual amount for this cardholder (z > 3) | **20.8%** | 52.6% |
| Odd hour (midnight–4am) | 1.1% | 30.5% |
| Velocity (≥3 transactions/hour) | 4.8% | 18.2% |
| Geographic anomaly (>p95 distance) | 0.65% | 5.5% |

A simple per-cardholder amount rule is genuinely strong on its own — no model
needed. But OR-ing rules together to match the model's recall requires
flagging **19.64%** of all transactions (vs. the model's 1.02%) — concretely
why hand-written rules don't replace a trained ranking model. Rules do add a
little on top of the model: of the fraud cases the model misses, the four
rules together recover 29% of them, with the velocity rule (an orthogonal
signal to amount/category) recovering the most.

## Explainability

Because every feature here is genuinely interpretable — unlike the anonymized
`V1`–`V28` PCA features in the original 2019 iteration — SHAP explanations
translate directly into investigator-facing reasoning.

![SHAP global feature importance](docs/screenshots/shap_global_importance.png)

Amount dominates (mean |SHAP| 0.247), 2.5x the next feature (hour, 0.098).
Category indicators and age are secondary factors.

![SHAP summary plot](docs/screenshots/shap_summary_plot.png)

## Monitoring

The Streamlit dashboard ([`app/app.py`](app/app.py)) provides six pages:
Overview, Risk Distribution, Investigator Queue, Threshold Simulator, Model
Monitoring, and Explainability. Run it locally with:

```sh
source .venv/bin/activate
streamlit run app/app.py
```

![Risk score distribution](docs/screenshots/risk_distribution_chart.png)

*93.6% of risk scores are exactly 0.0 — this Random Forest's output is
heavily zero-inflated, which required fixed-tier bins (rather than quantile
bins) for meaningful drift detection.*

![Model monitoring: weekly batches on the held-out test period](docs/screenshots/model_monitoring_chart.png)

`fraudTest.csv` was replayed as 29 weekly batches. This was the original model's
first and only use of the test set; its modeling decisions used the validation
split exclusively.

> On genuinely unseen future data, recall and false-positive rate hold up
> almost exactly (0.909 vs. validation's 0.918 recall; 0.0048 vs. 0.0047
> FPR), while precision degrades somewhat (0.424 vs. 0.539) — an honest
> generalization gap, not a cherry-picked result.

No meaningful drift was detected across the 6.5-month test period —
risk-score PSI stayed between 0.0002 and 0.0175, an order of magnitude under
the 0.1 "moderate shift" guideline. A real seasonal dip in fraud rate during
late December did surface in the monitoring charts as a precision dip —
exactly the kind of pattern this setup exists to catch.

## Limitations

- **Simulated data.** Labels come from a transaction simulator's fraud-injection logic, not real chargebacks, investigator confirmations, or cardholder disputes. Patterns learned here (e.g., "amount dominates, geography doesn't matter") reflect this simulator's generation process and may not transfer to real-world fraud, which is often geographically anomalous in ways this data isn't.
- **History features may not carry over.** The simulator may make each card's habits more regular than real ones, so the gain from history could be smaller on real data.
- **The test set has now been used twice**, once per model. It should not be used to choose anything further.
- **Historical, not live.** All evaluation is retrospective on a fixed 2019–2020 window; no feedback loop with real investigator outcomes exists.
- **No real investigator feedback loop.** Precision/recall are measured against the simulator's ground truth, not against what investigators would actually confirm as fraud after review.
- **No device- or session-level signal.** No IP address, device fingerprint, or session behavior data is available — features real fraud systems often rely on heavily.
- **Credit-card fraud ≠ identity fraud.** This system detects anomalous card transactions. Results should not be assumed to generalize to account takeover, stolen PII, or social-engineering fraud, which have very different behavioral signatures.
- **A known model blind spot exists**: low-amount fraud, particularly in `kids_pets`, `personal_care`, and `travel` categories, is under-detected — documented in [False-Positive Analysis](#false-positive-analysis) rather than hidden.
- **Validation-set metrics overstate real-world precision** by a measurable margin (0.539 vs. 0.424 on held-out test data) — plan for the lower number in any capacity/staffing decision, not the validation number.

## Repository Structure

```
FraudDetection/
├── README.md
├── requirements.txt
├── data/                        (not committed — see Dataset section)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_modeling.ipynb
│   ├── 03_threshold_analysis.ipynb
│   └── 04_error_analysis.ipynb
├── src/
│   ├── history.py                (past-only cardholder features)
│   ├── scoring.py, api.py        (scoring endpoint)
│   ├── cost.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── threshold.py              (sweep + FPR-capped selection, extracted from notebook 03)
│   ├── monitoring.py
│   └── build_deploy_assets.py
├── app/
│   └── app.py
├── scripts/                     (experiments, export, reports)
├── results/                     (recorded outputs)
├── service/artifacts/           (model served by the endpoint)
├── Dockerfile
├── models/                      (not committed — generated by notebooks)
├── tests/
│   ├── conftest.py
│   ├── test_preprocessing.py
│   ├── test_evaluate.py
│   ├── test_threshold.py
│   ├── test_monitoring.py
│   └── test_train.py
├── docs/screenshots/
└── archive/old-2019-repo/       (prior iteration, preserved for reference)
```

## Running This Project

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run notebooks 01-04 in order (regenerates models/ artifacts)
jupyter notebook notebooks/

# Reproduce the upgrade (needs data/ and requirements-train.txt)
pip install -r requirements-train.txt
python scripts/compare_models.py
python scripts/decide_threshold.py
python scripts/export_model.py
# scripts/test_once.py refuses to run while results/test_once.json exists

# Run the test suite and lint (56 tests collected, 1 skipped by default; also run by GitHub Actions on push)
pytest -q --cov=src
ruff check src tests app

# Run the dashboard (needs models/ from the notebooks above)
streamlit run app/app.py
```

## Testing and reproducibility notes

- `requirements.txt` pins the versions the suite was run against (Python 3.12).
  `.github/workflows/ci.yml` runs lint and tests; **a workflow file alone is not evidence of a passing run** - see the Actions tab for actual results.
- Tests cover preprocessing, evaluation metrics, threshold sweep/selection, PSI/KS/batch monitoring, and model builders. `app/app.py` and `src/build_deploy_assets.py` are not unit tested.
- `src/threshold.py` is a tested copy of the threshold logic in notebook 03; the notebook and its saved outputs remain the source of the README numbers.
- Bug fixed while writing tests: `fraud_metrics` previously raised on a batch containing a single class (e.g. a weekly monitoring batch with no fraud). It now returns NaN for PR-AUC/ROC-AUC in that case. Reported README metrics are unaffected (their batches contain both classes).

## Statistical evaluation, cost analysis and app check

These additions use only the committed scored files `app/assets/{val,test}_scored.parquet` (Random Forest risk scores plus labels). They do not retrain anything and do not change the results above.

- **Bootstrap CIs** (`scripts/bootstrap_report.py` -> `results/bootstrap_ci.md`): 95% percentile intervals, row-level bootstrap, threshold 0.12 fixed from validation. Point estimates reproduce the README (validation PR-AUC 0.9126 [0.8935, 0.9306], recall 0.9178 [0.8977, 0.9383], FPR 0.0047; test recall 0.9091 [0.8978, 0.9210], precision 0.4235 [0.4096, 0.4381], PR-AUC 0.8767 [0.8652, 0.8900]). One difference: Precision@0.5% on validation computes as 0.9516 (531/558 frauds) here versus 0.9498 (530/558) in the README, a one-transaction tie-breaking difference among equal scores. No cardholder id is in the committed files, so correlation within cardholders is ignored and the intervals are probably somewhat too narrow.
- **Paired comparison:** Random Forest vs an amount-only ranking baseline (PR-AUC difference about +0.71 on validation and +0.74 on test, intervals excluding zero). **The paired comparison between the leading models (Random Forest vs XGBoost) has not been done**: XGBoost scores are not committed, and producing them needs the Kaggle data and retraining.
- **Cost-sensitive thresholds** (`src/cost.py`, `scripts/cost_report.py` -> `results/cost_sensitivity.md`): expected cost = unrecovered missed-fraud amount + review cost per alert + friction cost per false alert, with an optional review-capacity cap. **Every cost value is an assumption** (simulated data has no real costs). Thresholds are chosen on validation and costed on test. Across the 24 assumption sets without a cap, the cost-optimal threshold ranges from 0.04 to 0.44 (README point: 0.12), so the fixed-FPR operating point is near-optimal for some assumptions and costs noticeably more than the optimum for others (see the table).
- **App check:** `git lfs pull` fetches both model files from the remote (random forest 70 MB, so the LFS objects are present). All six pages of `app/app.py` render without exceptions under the pinned dependencies (`RUN_SLOW=1 pytest tests/test_app_smoke.py`, headless Streamlit AppTest, about 100 s). No hosted copy of the app is deployed.
- The RF vs XGBoost comparison and time-ordered folds are covered by the upgrade above, on the history features.
