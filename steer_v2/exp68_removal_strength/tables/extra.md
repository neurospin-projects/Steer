# Exp68, post hoc checks (test AP; exploratory)

## 5-10 % of the labels (19 genres)

| Strength | Best point of the grid, mean AP minus A1's best (test, optimistic) | Worst point minus A1's worst | Preferences above the same preference of A1 | Genres whose chosen preference beats A1's in 3 seeds | Worse in 3 seeds | AUROC at the chosen preference, minus A1 |
|---|---|---|---|---|---|---|
| 0 | +0.00 | +0.00 | 0 of 16 | 0 | 0 | +0.00 (+0.00, +0.00, +0.00) |
| 0.1 | -0.43 | -0.62 | 1 of 16 | 1 | 15 | -0.38 (-0.37, -0.33, -0.45) |
| 0.25 | -0.29 | -1.46 | 5 of 16 | 0 | 11 | -0.20 (-0.21, -0.13, -0.27) |
| 0.5 | -0.83 | -4.63 | 0 of 16 | 0 | 13 | -0.64 (-0.78, -0.53, -0.62) |
| 1 | -1.28 | -5.82 | 0 of 16 | 0 | 16 | -0.65 (-0.71, -0.63, -0.61) |

## 100 % of the labels (23 genres)

| Strength | Best point of the grid, mean AP minus A1's best (test, optimistic) | Worst point minus A1's worst | Preferences above the same preference of A1 | Genres whose chosen preference beats A1's in 3 seeds | Worse in 3 seeds | AUROC at the chosen preference, minus A1 |
|---|---|---|---|---|---|---|
| 0 | +0.00 | +0.00 | 0 of 16 | 0 | 0 | +0.00 (+0.00, +0.00, +0.00) |
| 0.1 | -0.19 | -0.40 | 1 of 16 | 0 | 11 | -0.09 (-0.06, -0.09, -0.12) |
| 0.25 | -0.16 | -0.61 | 0 of 16 | 0 | 12 | -0.11 (-0.10, -0.11, -0.12) |
| 0.5 | -0.47 | -3.06 | 0 of 16 | 0 | 13 | -0.29 (-0.30, -0.19, -0.37) |
| 1 | -0.80 | -3.24 | 0 of 16 | 1 | 15 | -0.35 (-0.50, -0.31, -0.25) |

## Released probe (weighted-F1 / macro-F1), encoders joined, centroid

- strength 0: macro_f1 54.26, weighted_f1 60.69, micro_f1 61.71, accuracy 92.43, subset_accuracy 18.03, cost 100.00, validation_macro_f1 54.04
- strength 0.1: macro_f1 53.84, weighted_f1 60.71, micro_f1 61.74, accuracy 92.47, subset_accuracy 18.13, cost 336700.00, validation_macro_f1 54.01
- strength 0.25: macro_f1 52.75, weighted_f1 60.51, micro_f1 61.78, accuracy 92.62, subset_accuracy 19.03, cost 3400.00, validation_macro_f1 52.45
- strength 0.5: macro_f1 48.73, weighted_f1 57.65, micro_f1 59.33, accuracy 92.27, subset_accuracy 17.76, cost 670000.00, validation_macro_f1 48.49
- strength 1: macro_f1 53.01, weighted_f1 60.30, micro_f1 61.51, accuracy 92.50, subset_accuracy 18.68, cost 670000.00, validation_macro_f1 53.02
