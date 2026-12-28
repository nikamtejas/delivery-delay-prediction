# Late Delivery Prediction

Predicts whether a supplier shipment will arrive **late** (delivered after the scheduled date)
from the **supplier, the material and the planned lead time**, and compares the model against
simple baselines. Python, pandas, scikit-learn.

## Data

SCMS Delivery History Dataset: 10,324 shipment lines from 2006-2015 with vendor, product group,
shipment mode, destination country, PQ/PO/scheduled/delivered dates and quantities. It is a public
dataset originally published by USAID. data.usaid.gov is offline, so `scripts/download_data.py`
pulls the same file from its Kaggle mirror.

- Target: `is_late = delivered_to_client_date > scheduled_delivery_date` → 11.5 % of lines
- The late rate moves a lot between years (2 % in 2007, 24 % in 2011, 8 % in 2012, 12 % in 2015),
  so a random train/test split would be misleading.
- Cleaning: two date formats in the same file (`2-Jun-06` and `6/2/06`), text in numeric columns
  (`"Weight Captured Separately"`, `"See ASN-…"`), placeholders like `"Pre-PQ Process"`.

## Approach

**Features** (only what is known when the order is reviewed, see `src/delay_model/features.py`)

| group | features |
|---|---|
| supplier | vendor, fulfil via (direct / regional distribution centre), INCO term, manufacturing site |
| material | product group, sub-classification, dosage form, brand |
| lead time | planned lead time (scheduled − PO date), quote lead time (scheduled − PQ date) |
| order | quantity, line value, unit price, units per pack |
| supplier history | late rate and volume of the vendor, vendor × mode and country over the last 365 days, overall late rate of the last 90 days |

Delivery date, actual weight, freight and insurance cost are excluded because they are only known
after shipping. History features only count shipments that were delivered at least 30 days before
the scheduled date of the shipment being scored; a test changes future outcomes and checks that
earlier features stay identical.

**Baselines**

1. *Majority*: always "on time".
2. *Historical rate*: late rate of the same vendor × shipment mode in the training data
   (fallback: vendor, then overall). This is what a planner would build with a pivot table and
   it turned out to be a strong baseline.

**Models**: logistic regression (one-hot) and histogram gradient boosting (native categorical
splits). Vendors with fewer than 20 shipments, and vendors that appear for the first time, are mapped
to a shared `other` level. Without that, new vendors were encoded as missing and sent down an
arbitrary tree branch: with training data up to 2013, 23 % of the 2015 lines came from a distributor
first used in 2014, and the boosted model fell from 0.80 to 0.61 ROC-AUC on the same features as the
baseline.

**Evaluation**

1. Rolling backtest 2011-2014: each year is scored by a model trained on all earlier years.
   Feature set and hyperparameters are chosen on the mean backtest PR-AUC only.
2. Decision threshold: best F1 on the 2014 fold.
3. Hold-out: train on 2006-2014, evaluate once on 2015, with bootstrap confidence intervals.

PR-AUC is the main metric because late deliveries are the rare class.

## Results

Full output: [`reports/results.md`](reports/results.md), [`reports/metrics.json`](reports/metrics.json).

**Backtest 2011-2014 (mean)**

| model | PR-AUC | ROC-AUC |
|---|---:|---:|
| majority baseline | 0.162 | 0.500 |
| historical rate baseline | 0.246 | 0.662 |
| logistic regression (core + history) | 0.247 | 0.673 |
| **gradient boosting (core + history)** | **0.296** | **0.725** |

**Hold-out 2015** (late rate 11.8 %)

| model | PR-AUC [95 % CI] | ROC-AUC [95 % CI] | precision | recall |
|---|---:|---:|---:|---:|
| historical rate baseline | 0.268 [0.221, 0.316] | 0.809 [0.780, 0.835] | 0.30 | 0.79 |
| logistic regression | 0.388 [0.301, 0.482] | 0.795 [0.750, 0.838] | 0.24 | 0.87 |
| gradient boosting (selected) | 0.306 [0.238, 0.389] | 0.766 [0.719, 0.812] | 0.29 | 0.64 |

![backtest](reports/figures/backtest_pr_auc.png)
![test curves](reports/figures/test_curves.png)

**What this means**

- Over four backtest years, gradient boosting ranks late shipments better than the historical-rate
  baseline (PR-AUC +0.05, ROC-AUC +0.06 on average).
- On the 2015 hold-out the picture is mixed: the selected boosting model is only slightly better
  in PR-AUC (+0.04, interval includes 0) and worse in ROC-AUC (−0.04). Logistic regression did
  better on 2015 (PR-AUC +0.12 vs. baseline, interval above 0), but it was not the backtest winner,
  and picking it after seeing 2015 would be fitting to the test year.
- The baseline is hard to beat because most of the signal sits in *who* delivers *how*. The models
  add value mainly at the top of the ranking (higher precision for the most at-risk shipments),
  which is what matters if planners can only follow up on a short list.
- Most important features on 2015: destination country, vendor, quote lead time and the rolling
  vendor history.

Scores are risk rankings, not calibrated probabilities (models use balanced class weights).

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python scripts/download_data.py                 # -> data/raw/SCMS_Delivery_History_Dataset.csv
PYTHONPATH=src python -m delay_model.train      # backtest, hold-out report, figures, model
PYTHONPATH=src python -m delay_model.predict --input open_orders.csv --output scored.csv
pytest -q
```

`predict` takes open orders in the source layout (delivery date empty) and returns a
`late_risk_score` and a `flag_late` column, sorted by risk. Supplier history is computed from the
delivery log saved with the model.

## Layout

```
src/delay_model/
  data.py        loading, cleaning, target
  features.py    feature sets, time folds
  history.py     leak-free rolling supplier late rates
  baselines.py   majority and historical-rate baselines
  models.py      logistic regression / gradient boosting pipelines, rare category grouping
  evaluate.py    metrics, threshold, bootstrap intervals
  train.py       backtest, model selection, hold-out report
  predict.py     scoring open orders
tests/           synthetic data, leakage test, end-to-end run
reports/         results, metrics and figures from the last training run
```

## Next steps

- Calibrate scores (isotonic on the backtest folds) so they can be read as probabilities
- Predict delay in days (regression / quantiles) instead of only late vs. on time
- Retrain monthly and monitor drift of the late rate per vendor
