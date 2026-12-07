# Model card: final model (four initial-record attributes)

Rafiul Haider and Shadman Rahman · CS667 Practical Data Science, Final Project

## Intended use

The model ranks cycle re-inspections of NYC restaurants by how likely they are to end with a B or C grade instead of an A. The intended use is a classroom study of whether a restaurant's borough, cuisine and location help prioritise re-inspection visits when inspector capacity is limited. It is **not** ready for operational use: it is only slightly better than chance, it was evaluated retrospectively, and its inputs are not point-in-time.

## Data

NYC DOHMH Restaurant Inspection Results (dataset 43nn-pn8j), snapshot sha256 `3aa2e3c6f648b7382933e2278b43b61b7945d5d29c7430ee7348ed76b717dff2`, 294,754 rows. Cohort: re-inspections whose paired earlier initial inspection scored at least 14 (13,160 rows across all years, as printed by notebook 03). The link between a re-inspection and its initial inspection is a candidate match by restaurant and date, not a cycle identifier, and there is no maximum-gap rule. Only grades A, B and C are kept (grade-pending and missing grades are excluded). The target is 1 when the re-inspection grade is B or C and 0 when it is A.

**Chronological split.** Train: inspections before 2024 (789 rows). Validation: 2024 (3,794 rows). Test: 2025 and later (8,577 rows), reduced to **8,269 rows** by a recentness cutoff that drops rows from 2026-11-01 on, because the most recent months mostly lack a final grade. We set this cutoff after seeing that about 91.8% of the November and December 2026 visits still had a pending grade (as recorded in our run log). It was based on the grade mix, not on model scores, but it was chosen after we had seen test-window labels. A side variant also drops October 2026 (7,942 rows).

## Inputs

Four establishment attributes taken from the paired initial inspection row (never the re-inspection row): borough, cuisine, latitude and longitude. The city revises these fields in place, so they are current-as-recorded, not point-in-time. We dropped the six time-keyed inputs (month terms, weekday, days since the prior visit, prior visit count, history flag) and the inspection type.

Preprocessing is fitted on training rows only: median imputation with a missing indicator and standardisation for the numeric inputs; most-frequent imputation and one-hot encoding for the categorical inputs, with categories seen fewer than 10 times grouped and unseen categories ignored.

## Model settings (hand-set; the search in notebook 03b did not feed them)

| Model | Settings |
|---|---|
| Logistic regression | C = 1, max_iter = 2000 |
| Gradient boosting | max_iter 200, learning rate 0.05, 31 leaves, min samples per leaf 20, L2 1.0, early stopping (validation fraction 0.1, 10 rounds without improvement) |
| Multilayer perceptron | hidden layers (64, 32), ReLU, alpha 1e-3, batch 200, max_iter 1000, early stopping (validation fraction 0.1, 10 rounds without improvement) |

Seed 20261101. Compute: Google Colab, CPU only. The F2 thresholds, chosen on validation only, are 0.08 (logistic), 0.20 (gradient boosting) and 0.24 (multilayer perceptron). At these thresholds the models flag 99.7% to 100% of test rows, so the threshold is not usable as an alarm and only the ranking is informative.

## Results: main test window (8,269 rows, base rate 0.3304)

One fixed final run from notebook 03. 95% intervals come from a 1,000-replicate restaurant-clustered bootstrap.

| Model | ROC-AUC [95% CI] | AP [95% CI] | p@500 | Lift at 500 |
|---|---|---|---|---|
| Logistic (baseline) | 0.5677 [0.5536, 0.5815] | 0.3697 [0.3541, 0.3870] | 0.3480 | 1.05x |
| Gradient boosting | 0.5149 [0.4998, 0.5284] | 0.3451 [0.3290, 0.3634] | 0.3760 | 1.14x |
| Multilayer perceptron | 0.5223 [0.5079, 0.5365] | 0.3502 [0.3349, 0.3660] | 0.3700 | 1.12x |

Precision at k uses a stable sort because gradient boosting produces tied probabilities. The main run reported no interval for p@500. A post-hoc check (notebook 03c, from the stored predictions) adds a restaurant-clustered 95% interval for the baseline's p@500 of 0.3059 to 0.3920, which includes the base rate of 0.3304. The p@500 point estimates are all above the base rate (+0.018 to +0.046), but we do not call that a demonstrated gain, and neither advanced model beats the logistic baseline on ROC-AUC or AP. We do not use precision at 5% for gradient boosting as a result: an 89-row block of tied scores straddles the cut, so the value depends on tie order (notebook 03 prints it for transparency only).

Side variant (also drop October, 7,942 rows, base rate 0.3361): ROC-AUC 0.5682 / 0.5144 / 0.5232 and p@500 0.3680 / 0.3820 / 0.3800 for logistic / gradient boosting / multilayer perceptron.

## Fit check (train versus validation ROC-AUC)

| Model | Train | Validation | Reading |
|---|---|---|---|
| Logistic | 0.6173 | 0.5626 | mild train optimism |
| Gradient boosting | 0.7668 | 0.5031 | overfits: train far above validation |
| Multilayer perceptron | 0.5144 | 0.5160 | no gap, but both near chance |

## Post-hoc larger-training check (notebook 03d, not the headline)

After the main result we refitted each model on all 4,583 pre-2025 rows (more data, and also data closer in time to the test window) and scored the same 8,269 test rows. We did this twice, so these are two further looks at a test window we had already scored many times.

- Look 1, hand-set settings (notebook 03d): test ROC-AUC logistic 0.6001 [0.5868, 0.6140], gradient boosting 0.5821, multilayer perceptron 0.5891.
- Look 2, search-picked settings (recorded in our run log, not run in these notebooks): logistic 0.6007, gradient boosting 0.5806, multilayer perceptron 0.5877.

All three models improved on the same test rows compared with the main run, and logistic regression still led. We cannot separate the effect of more data from the effect of more recent data, so we do not claim that more data alone explains the gain. These are post-hoc experiments and do not replace the table above.

## Fit improvements on pre-2025 development folds

Tuning reduced boosting's mean train–validation ROC-AUC gap from 0.2326 to 0.1061 and improved mean validation ROC-AUC from 0.5363 to 0.5424. The tuned MLP improved from 0.5061 to 0.5633, with a higher training score and a train–validation gap. Hand-set logistic led at 0.5765 across the same four folds.

## First feature extension (notebook 04)

Adding the paired initial score and month to logistic regression (C=0.5) raised precision at 500 from 42.8% to 49.0% on the same 3,435 out-of-fold visits across three expanding pre-2025 splits. The paired gain was 6.2 percentage points (restaurant-clustered 95% interval 2.2 to 10.0). ROC-AUC increased from 0.5786 to 0.6028. This supplementary analysis evaluated pre-2025 visits only. A fresh evaluation needs the original score as recorded at decision time and a later cohort with mature grades.

## Limitations

- All three models are close to chance on test ROC-AUC (0.51 to 0.57 in the headline run). Borough, cuisine and location carry little information about re-inspection outcomes.
- **The 2025-and-later test window was scored more than once during development** (about 22 scoring passes are logged). The headline table is one fixed final run, but the window is not an untouched or prospective test.
- The training set is small (789 rows) and gradient boosting overfits it.
- The cohort link is a candidate match, not a cycle identifier, and the four inputs are current-as-recorded, not point-in-time.
- The recentness cutoff was chosen after looking at the grade mix of recent months, which are inside the test window (see Data); the October-dropped variant is the sensitivity check.
- The final settings are hand-set; the search in notebook 03b (pre-2025 folds, no test rows) did not beat the hand-set logistic model.

## Ethics and fairness

Fairness across boroughs and cuisines, and calibration, were **not measured at training time** and are not part of the headline run. Post-hoc diagnostics for both are in notebook 03c; they were not part of the original plan. Because inspection outcomes affect small businesses, any real use would need those checks first, a point-in-time version of the inputs, and human review of every flagged restaurant.

AI assistance: AI tools were used to help with coding, analysis, drafting and figures.
