# Results

10324 delivered shipment lines (2006-05-02 .. 2015-12-31), 11.5% late.

## Rolling backtest 2011-2014

Each year is scored by a model trained on all earlier years. Model choice uses only these numbers.

| model | config | PR-AUC 2011 | PR-AUC 2012 | PR-AUC 2013 | PR-AUC 2014 | mean PR-AUC | mean ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| majority baseline | - | 0.235 | 0.079 | 0.179 | 0.154 | **0.162** | 0.500 |
| historical rate baseline | - | 0.291 | 0.101 | 0.251 | 0.343 | **0.246** | 0.662 |
| logistic regression | core+history | 0.299 | 0.161 | 0.284 | 0.242 | **0.247** | 0.673 |
| gradient boosting | core+history; learning_rate=0.03,max_leaf_nodes=15,min_samples_leaf=100,max_iter=150 | 0.372 | 0.156 | 0.329 | 0.327 | **0.296** | 0.725 |

## Hold-out year 2015

Trained on all years before, threshold = best F1 on the 2014 backtest fold. 95 % bootstrap intervals in brackets.

| model | ROC-AUC | PR-AUC | precision | recall | F1 | flagged |
|---|---:|---:|---:|---:|---:|---:|
| majority baseline | 0.500 | 0.118 | 0.000 | 0.000 | 0.000 | 0.0% |
| historical rate baseline | 0.809 [0.780, 0.835] | 0.268 [0.221, 0.316] | 0.299 | 0.792 | 0.434 | 31.3% |
| logistic regression | 0.795 [0.750, 0.838] | 0.388 [0.301, 0.482] | 0.238 | 0.867 | 0.374 | 42.9% |
| gradient boosting | 0.766 [0.719, 0.812] | 0.306 [0.238, 0.389] | 0.292 | 0.642 | 0.401 | 26.0% |

Difference to the historical-rate baseline on the hold-out year (paired bootstrap, 95 %):

- logistic regression: PR-AUC +0.120 [+0.048, +0.208], ROC-AUC -0.014 [-0.050, +0.023]
- gradient boosting: PR-AUC +0.038 [-0.018, +0.112], ROC-AUC -0.042 [-0.080, -0.004]

Selected model: **gradient boosting**

## Permutation importance (hold-out year, top 10)

| feature | PR-AUC drop |
|---|---:|
| country | 0.0605 |
| vendor | 0.0234 |
| quote_lead_time_days | 0.0221 |
| hist_vendor_shipment_mode_365d_n | 0.0197 |
| hist_vendor_365d_late_rate | 0.0191 |
| hist_all_90d_n | 0.0142 |
| hist_vendor_shipment_mode_365d_late_rate | 0.0135 |
| units_per_pack | 0.0041 |
| unit_price | 0.0040 |
| product_group | 0.0000 |
