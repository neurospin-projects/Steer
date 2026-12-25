## Difference by label fraction
| difference | seed | 1 % | 5 % | 10 % | 25 % | 100 % |
|---|---|---|---|---|---|---|
| 54E - P | 42 | -0.2 (-0.7, +0.2) | -1.1 (-1.7, -0.6) | -0.6 (-1.1, -0.0) | -0.7 (-1.2, -0.2) | -1.1 (-1.8, -0.4) |
| 54E - A1 | 42 | +0.6 (+0.1, +1.1) | -1.0 (-1.5, -0.5) | -0.5 (-0.9, -0.0) | -0.4 (-0.9, +0.1) | -1.6 (-2.4, -0.7) |

## Against the Exp53 models (seed 42), 5 and 10 % labels
| difference | value |
|---|---|
| P - vision | +6.6 (+5.6, +7.5) * |
| P - text | -1.5 (-2.1, -0.9) |
| P - joint | +0.5 (+0.0, +0.9) |
| P - shared_controlled | +0.3 (-0.1, +0.8) |
| P - untrained | +2.6 (+1.9, +3.3) * |
| P - length | +9.2 (+8.2, +10.0) * |
| 54E - vision | +5.7 (+4.8, +6.6) * |
| 54E - text | -2.3 (-3.0, -1.7) |
| 54E - joint | -0.4 (-0.9, +0.1) |
| 54E - shared_controlled | -0.5 (-1.0, -0.0) |
| 54E - untrained | +1.7 (+1.0, +2.4) * |
| 54E - length | +8.3 (+7.4, +9.1) * |

## Other metrics, seed 42, mean over tasks, 5 and 10 % labels (selection still on balanced accuracy)
| model | accuracy | macro-F1 | AUROC |
|---|---|---|---|
| raw | 67.0 | 57.9 | 65.3 |
| SimCLR | 64.3 | 57.3 | 66.3 |
| CoMM | 63.8 | 56.7 | 65.8 |
| FactorCL | 63.6 | 56.9 | 66.5 |
| P | 63.3 | 56.2 | 64.9 |
| A1 | 63.6 | 56.3 | 64.8 |
| 54E | 63.1 | 55.7 | 63.7 |
