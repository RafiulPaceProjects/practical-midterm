# Model card: final model (four initial-record attributes)

Rafiul Haider, Shadman Rahman

CS667

Dataset: NYC DOHMH Restaurant Inspection Results, 43nn-pn8j, snapshot 3aa2e3c6f648b7382933e2278b43b61b7945d5d29c7430ee7348ed76b717dff2, 294,754 rows.

## Inputs

Four establishment attributes, taken from the paired initial inspection row (never the re-inspection row): borough, cuisine, latitude and longitude. These are read from the snapshot as recorded; the city revises them in place, so they are current-as-recorded, not point-in-time.

Preprocessing: median imputation and standardisation for the two numeric features; most-frequent imputation and one-hot encoding for the two categorical features, grouping cuisines below ten occurrences. Dropped: the six time-keyed inputs (month terms, weekday, days since the prior visit, prior visit count, history flag) and inspection type.

## Target

The target is 1 when the re-inspection grade is B or C, and 0 when it is A.

## Cohort and grade selection

- Re-inspections whose paired earlier initial scored at least 14. The link is a candidate match by restaurant and date, not a cycle identifier, and there is no maximum-gap constraint; a re-inspection may pair to an initial far in the past. 13,160 rows across all years.
- Keep rate against the unpaired A/B/C re-inspection cohort: 35% train, 78% validation, 95% test.
- Only A, B and C grades are kept; grade-pending (Z) and null rows are excluded. In 2025-01 to 2026-10 the mix is B+C 76.3%, Z 16.7%, null 6.9%; in November-December 2026 it is 890 rows and 171 restaurants, 91.8% Z, 16 B and 0 C. The recentness cutoff removes the Z-dominated window.

## Splits

- Train: inspection date before 2024-01-01 and grade date at or before 2023-12-31, 789 rows.
- Validation: 2024 and grade date at or before 2024-12-31, 3,794 rows.
- Test: 2025 and later, 8,577 rows before the recentness cutoff.
- The grade-date rule removed 0 rows from the score at least 14 cohort.
- Recentness cutoff, fixed before results: drop test rows from 2026-11-01, leaving 8,269 rows (308 dropped). The side analysis also drops October (from 2026-10-01), leaving 7,942 rows (635 dropped).

## Models and thresholds

- Logistic regression: regularisation strength 1, 2,000 iterations.
- Gradient boosting: 200 iterations, learning rate 0.05, 31 leaves, at least 20 samples per leaf, L2 penalty 1.0, early stopping on 10% of the training rows after 10 rounds without improvement.
- Multilayer perceptron: hidden layers 64 and 32, ReLU activation, L2 penalty 1e-3, batch 200, up to 1,000 iterations, early stopping.

The F2 threshold is chosen on validation only: 0.08 for logistic, 0.20 for gradient boosting, 0.24 for the multilayer perceptron. At these thresholds all three models mark 99.7-100% of the test (recall near 100%, precision near the base rate), so the threshold is not usable as an alarm; the ranking is the only usable signal.

## Metrics: main test

Cutoff 2026-11-01; test n = 8,269; base rate 0.3304.

| model | ROC-AUC (95% CI) | AP (95% CI) | precision@threshold | recall@threshold | p@500 | p@5% |
|---|---|---|---|---|---|---|
| logistic | 0.5677 [0.5536, 0.5815] | 0.3697 [0.3541, 0.3870] | 0.3310 | 0.9989 | 0.3480 | 0.3462 |
| gradient boosting | 0.5149 [0.4998, 0.5284] | 0.3451 [0.3290, 0.3634] | 0.3304 | 1.0000 | 0.3760 | 0.3826 |
| multilayer perceptron | 0.5223 [0.5079, 0.5365] | 0.3502 [0.3349, 0.3660] | 0.3304 | 1.0000 | 0.3700 | 0.3632 |

Precision@k uses a stable sort because the gradient-boosting model emits tied probabilities.

The p@500 point estimates are all above the base rate (+0.018 to +0.046), but no bootstrap interval was computed for p@500, so the models are not reliably ordered at that capacity.

## Side analysis: also drop October

Cutoff 2026-10-01; test n = 7,942; base rate 0.3361.

| model | ROC-AUC | AP | p@500 | p@5% |
|---|---|---|---|---|
| logistic | 0.5682 | 0.3766 | 0.3680 | 0.3577 |
| gradient boosting | 0.5144 | 0.3506 | 0.3820 | 0.3854 |
| multilayer perceptron | 0.5232 | 0.3568 | 0.3800 | 0.3778 |

## Fit check (train versus validation, same threshold)

| model | train ROC-AUC | validation ROC-AUC | reading |
|---|---|---|---|
| logistic | 0.6173 | 0.5626 | mild train optimism |
| gradient boosting | 0.7668 | 0.5031 | overfits (train much higher than validation) |
| multilayer perceptron | 0.5144 | 0.5160 | no overfit |

## Limitations

- With only four establishment attributes, all three models are near chance on test ROC-AUC (0.51-0.57); the alarm threshold marks almost every visit.
- An earlier 0.5789 result comes from a different cohort and is not comparable one-to-one with this model's 0.5677.
- The 2025+ test is retrospective and has been scored repeatedly; it is not a single, prospective test read.
- The link between initial and re-inspection is a candidate match, not a cycle identifier.
- The four inputs are current-as-recorded, not point-in-time.
- Fairness and calibration were not measured.
- Gradient boosting overfits the 789 training rows.

AI assistance: AI tools were used to help with coding, analysis, drafting and figures.
