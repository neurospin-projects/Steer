# STEER_EXP50 on MOSEI multitask: tables (A, B, seed 42)

M1 = vision, M2 = text. L_R, L_U1, L_U2 are ordinary contrastive losses on held-out views (lower = the information is easier to recover). No factor labels exist here.

## mosei_multitask: does each preference improve its own objective?

| run | objective | at R | at U1 | at U2 | at centroid | gain of the own vertex | 2 seed SD | rank correlation with its preference | steers |
|---|---|---|---|---|---|---|---|---|---|
| A, control | R | 2.547 | 2.955 | 2.923 | 2.465 | -0.082 | 0.133 | +0.46 | False |
| A, control | U1 | 0.320 | 0.462 | 0.333 | 0.365 | -0.097 | 0.045 | -0.99 | False |
| A, control | U2 | 0.116 | 0.107 | 0.093 | 0.101 | +0.009 | 0.002 | +0.98 | True |
| B, removal | R | 2.558 | 2.793 | 2.726 | 2.548 | -0.010 | 0.133 | +0.82 | False |
| B, removal | U1 | 0.372 | 0.557 | 0.447 | 0.468 | -0.088 | 0.045 | -0.93 | False |
| B, removal | U2 | 0.128 | 0.109 | 0.103 | 0.108 | +0.005 | 0.002 | +0.86 | True |
| Exp39 B, same model without conditional negatives | R | 2.618 | 2.684 | 2.734 | 2.543 | -0.075 | 0.133 | -0.07 | False |
| Exp39 B, same model without conditional negatives | U1 | 0.278 | 0.330 | 0.286 | 0.285 | -0.045 | 0.045 | -0.91 | False |
| Exp39 B, same model without conditional negatives | U2 | 0.146 | 0.139 | 0.110 | 0.123 | +0.013 | 0.002 | +0.99 | True |

## mosei_multitask: similarity of the encoders between vertices (linear CKA)

| run | pair | vision h1 | text h2 |
|---|---|---|---|
| A, control | R - U1 | 0.779 | 0.917 |
| A, control | R - U2 | 0.983 | 0.793 |
| A, control | U1 - U2 | 0.803 | 0.846 |
| A, control | R - C | 0.960 | 0.954 |
| B, removal | R - U1 | 0.723 | 0.833 |
| B, removal | R - U2 | 0.954 | 0.737 |
| B, removal | U1 - U2 | 0.838 | 0.921 |
| B, removal | R - C | 0.923 | 0.890 |
| Exp39 B, same model without conditional negatives | R - U1 | 0.868 | 0.970 |
| Exp39 B, same model without conditional negatives | R - U2 | 0.988 | 0.880 |
| Exp39 B, same model without conditional negatives | U1 - U2 | 0.883 | 0.893 |
| Exp39 B, same model without conditional negatives | R - C | 0.976 | 0.972 |

## mosei_multitask: shared information left in the unique heads (R2 of predicting u from the other modality's r, linear / MLP; test)

| run | preference | u1 from r2 | u2 from r1 | similarity r1-u1 | r2-u2 | r1-r2 | rank h1 | rank h2 | rank r1 | rank r2 | rank u1 | rank u2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A, control | C | 0.018 / -0.035 | 0.021 / -0.039 | 0.130 | 0.130 | 0.574 | 28.7 | 27.8 | 25.1 | 24.7 | 37.1 | 35.0 |
| A, control | U1 | 0.005 / -0.045 | 0.021 / -0.029 | 0.147 | 0.139 | 0.480 | 26.3 | 27.4 | 26.1 | 24.2 | 36.9 | 35.0 |
| A, control | U2 | 0.023 / -0.028 | 0.009 / -0.048 | 0.144 | 0.121 | 0.462 | 29.0 | 26.3 | 24.7 | 25.6 | 37.1 | 35.0 |
| A, control | R | 0.032 / -0.021 | 0.033 / -0.032 | 0.154 | 0.162 | 0.551 | 29.5 | 28.5 | 24.7 | 24.6 | 37.0 | 34.9 |
| B, removal | C | 0.001 / -0.026 | 0.007 / -0.030 | 0.052 | 0.050 | 0.767 | 26.6 | 25.6 | 15.7 | 15.4 | 34.3 | 31.9 |
| B, removal | U1 | -0.002 / -0.036 | 0.003 / -0.031 | 0.052 | 0.050 | 0.722 | 25.0 | 24.9 | 16.1 | 15.0 | 34.2 | 31.9 |
| B, removal | U2 | 0.005 / -0.032 | 0.004 / -0.037 | 0.062 | 0.049 | 0.733 | 26.4 | 24.8 | 15.6 | 16.2 | 34.3 | 31.9 |
| B, removal | R | 0.022 / -0.010 | 0.026 / -0.001 | 0.083 | 0.080 | 0.763 | 26.6 | 25.7 | 15.6 | 15.2 | 34.2 | 31.7 |
| Exp39 B, same model without conditional negatives | C | 0.109 / 0.062 | 0.102 / 0.049 | 0.311 | 0.335 | 0.559 | 28.3 | 27.1 | 25.0 | 25.2 | 39.2 | 38.8 |
| Exp39 B, same model without conditional negatives | U1 | 0.084 / 0.036 | 0.097 / 0.061 | 0.305 | 0.341 | 0.505 | 26.2 | 27.2 | 25.4 | 25.1 | 39.2 | 38.7 |
| Exp39 B, same model without conditional negatives | U2 | 0.125 / 0.081 | 0.086 / 0.032 | 0.331 | 0.300 | 0.507 | 28.7 | 25.8 | 24.9 | 25.6 | 39.1 | 38.9 |
| Exp39 B, same model without conditional negatives | R | 0.126 / 0.079 | 0.107 / 0.044 | 0.336 | 0.354 | 0.539 | 28.9 | 27.8 | 24.8 | 25.3 | 39.1 | 38.7 |

## mosei_multitask: tasks, balanced accuracy on test, linear / MLP

| run | task | preference | h1 | h2 | r1 | r2 | u1 | u2 | fused |
|---|---|---|---|---|---|---|---|---|---|
| A, control | sentiment | R | 61.9 / 60.4 | 64.1 / 63.1 | 60.1 / 59.3 | 63.2 / 63.1 | 60.1 / 59.4 | 58.4 / 59.4 | 63.5 / 61.8 |
| A, control | happy | R | 65.3 / 63.6 | 60.3 / 60.1 | 61.5 / 60.5 | 60.2 / 59.5 | 63.6 / 61.9 | 54.7 / 57.8 | 65.4 / 64.4 |
| A, control | sad | R | 50.5 / 50.8 | 50.1 / 50.5 | 50.4 / 51.6 | 50.0 / 50.4 | 50.2 / 51.5 | 50.0 / 50.0 | 50.9 / 51.9 |
| A, control | anger | R | 50.0 / 50.2 | 50.0 / 50.0 | 50.0 / 49.9 | 50.0 / 50.9 | 50.0 / 51.0 | 50.0 / 51.1 | 50.3 / 50.6 |
| A, control | disgust | R | 50.7 / 50.8 | 53.5 / 54.1 | 50.3 / 52.1 | 50.5 / 52.9 | 50.0 / 51.3 | 50.2 / 51.2 | 52.3 / 52.5 |
| A, control | sentiment | U1 | 60.4 / 60.3 | 63.4 / 62.9 | 59.7 / 59.8 | 63.3 / 63.0 | 59.5 / 57.5 | 57.4 / 59.1 | 64.0 / 62.1 |
| A, control | happy | U1 | 64.2 / 63.1 | 60.4 / 59.8 | 62.8 / 61.9 | 60.3 / 59.4 | 62.2 / 63.7 | 55.2 / 56.2 | 66.2 / 65.9 |
| A, control | sad | U1 | 50.1 / 50.8 | 50.1 / 50.1 | 50.1 / 51.0 | 50.0 / 50.4 | 50.0 / 50.2 | 50.0 / 50.0 | 50.5 / 51.7 |
| A, control | anger | U1 | 50.0 / 50.2 | 50.0 / 50.8 | 50.0 / 50.0 | 50.0 / 50.3 | 50.0 / 51.9 | 50.0 / 50.1 | 50.3 / 51.4 |
| A, control | disgust | U1 | 50.1 / 51.1 | 52.4 / 54.1 | 50.3 / 50.6 | 50.6 / 56.4 | 50.0 / 50.9 | 50.1 / 50.8 | 51.4 / 53.8 |
| A, control | sentiment | U2 | 61.3 / 59.9 | 62.9 / 62.7 | 60.3 / 60.4 | 62.2 / 61.3 | 59.8 / 58.8 | 55.0 / 58.8 | 64.2 / 61.8 |
| A, control | happy | U2 | 65.3 / 61.9 | 59.1 / 58.4 | 61.9 / 61.1 | 58.9 / 58.5 | 63.2 / 62.7 | 53.8 / 55.6 | 65.2 / 64.4 |
| A, control | sad | U2 | 50.6 / 51.1 | 50.1 / 50.4 | 50.4 / 51.3 | 50.0 / 50.4 | 50.1 / 51.5 | 50.0 / 50.0 | 50.8 / 51.4 |
| A, control | anger | U2 | 50.0 / 50.4 | 50.2 / 50.3 | 50.0 / 50.2 | 50.0 / 50.2 | 50.0 / 51.2 | 50.0 / 50.1 | 50.2 / 51.0 |
| A, control | disgust | U2 | 50.4 / 51.1 | 52.4 / 53.9 | 50.0 / 50.7 | 51.2 / 55.7 | 50.0 / 50.6 | 50.1 / 53.9 | 52.1 / 52.2 |
| A, control | sentiment | C | 61.2 / 60.6 | 63.5 / 63.6 | 60.0 / 59.9 | 62.7 / 63.1 | 60.3 / 58.7 | 56.8 / 59.2 | 63.7 / 62.0 |
| A, control | happy | C | 64.5 / 62.5 | 60.3 / 59.9 | 61.3 / 61.6 | 60.3 / 59.2 | 63.2 / 63.6 | 55.5 / 57.3 | 65.7 / 64.8 |
| A, control | sad | C | 50.5 / 50.8 | 50.1 / 50.4 | 50.6 / 50.6 | 50.0 / 50.0 | 50.0 / 51.1 | 50.0 / 50.2 | 50.5 / 52.3 |
| A, control | anger | C | 49.9 / 50.5 | 50.0 / 50.0 | 50.0 / 50.0 | 50.0 / 50.1 | 50.0 / 51.6 | 50.0 / 50.1 | 50.4 / 51.2 |
| A, control | disgust | C | 50.5 / 52.3 | 53.6 / 54.2 | 50.2 / 51.2 | 50.3 / 53.4 | 50.0 / 50.4 | 50.0 / 53.9 | 51.6 / 52.2 |
| B, removal | sentiment | R | 59.8 / 60.3 | 62.9 / 62.9 | 59.4 / 58.7 | 63.4 / 62.7 | 58.8 / 56.3 | 59.3 / 60.2 | 63.3 / 61.6 |
| B, removal | happy | R | 64.9 / 64.3 | 58.3 / 58.9 | 58.0 / 57.6 | 58.8 / 58.0 | 61.5 / 61.5 | 55.6 / 55.6 | 63.7 / 61.4 |
| B, removal | sad | R | 50.1 / 50.6 | 50.0 / 50.3 | 50.0 / 50.2 | 50.0 / 50.0 | 50.0 / 50.7 | 50.0 / 50.0 | 50.4 / 51.2 |
| B, removal | anger | R | 50.1 / 50.1 | 50.0 / 50.0 | 50.0 / 49.9 | 50.0 / 50.0 | 50.0 / 50.2 | 50.0 / 50.5 | 50.2 / 51.2 |
| B, removal | disgust | R | 50.2 / 50.7 | 51.3 / 55.3 | 50.3 / 50.1 | 50.6 / 51.0 | 50.0 / 50.8 | 50.5 / 55.0 | 51.8 / 52.3 |
| B, removal | sentiment | U1 | 60.4 / 60.1 | 63.5 / 63.7 | 59.5 / 58.4 | 63.3 / 63.2 | 57.0 / 55.2 | 58.2 / 59.1 | 63.8 / 59.4 |
| B, removal | happy | U1 | 64.2 / 64.4 | 59.6 / 59.5 | 59.8 / 60.7 | 59.1 / 59.6 | 61.0 / 61.4 | 54.5 / 55.1 | 64.1 / 61.3 |
| B, removal | sad | U1 | 50.2 / 50.4 | 50.0 / 50.2 | 50.0 / 50.3 | 50.0 / 50.5 | 50.0 / 51.2 | 50.0 / 50.7 | 50.3 / 51.4 |
| B, removal | anger | U1 | 50.0 / 51.9 | 50.0 / 50.0 | 50.0 / 49.9 | 50.0 / 50.0 | 50.0 / 50.5 | 50.0 / 50.0 | 50.1 / 51.3 |
| B, removal | disgust | U1 | 50.1 / 50.9 | 53.8 / 55.3 | 50.1 / 50.0 | 50.1 / 53.6 | 50.0 / 50.0 | 50.1 / 52.1 | 51.8 / 52.1 |
| B, removal | sentiment | U2 | 60.5 / 59.8 | 63.2 / 63.2 | 58.9 / 57.8 | 62.6 / 62.8 | 58.1 / 57.2 | 56.4 / 58.9 | 63.7 / 61.1 |
| B, removal | happy | U2 | 65.0 / 64.7 | 59.6 / 59.2 | 57.2 / 58.1 | 58.6 / 58.5 | 60.9 / 60.8 | 56.2 / 54.1 | 64.2 / 61.1 |
| B, removal | sad | U2 | 50.2 / 50.3 | 50.0 / 50.1 | 50.0 / 50.1 | 50.0 / 50.5 | 50.0 / 51.0 | 50.0 / 50.0 | 50.2 / 50.7 |
| B, removal | anger | U2 | 50.1 / 50.0 | 50.0 / 50.6 | 50.0 / 49.8 | 50.0 / 50.0 | 50.0 / 50.5 | 50.0 / 50.0 | 50.3 / 51.3 |
| B, removal | disgust | U2 | 50.0 / 51.2 | 54.4 / 54.4 | 50.2 / 50.0 | 50.0 / 53.2 | 50.0 / 50.1 | 50.0 / 55.1 | 51.5 / 52.8 |
| B, removal | sentiment | C | 60.3 / 59.4 | 63.3 / 63.5 | 59.0 / 57.2 | 63.1 / 62.5 | 57.8 / 56.3 | 58.3 / 59.1 | 63.8 / 61.4 |
| B, removal | happy | C | 65.0 / 65.4 | 58.9 / 59.1 | 58.0 / 56.6 | 58.7 / 59.4 | 61.1 / 61.1 | 55.1 / 54.5 | 63.7 / 60.2 |
| B, removal | sad | C | 50.3 / 50.9 | 50.0 / 50.0 | 50.1 / 50.2 | 50.0 / 50.2 | 50.0 / 50.7 | 50.0 / 50.0 | 50.5 / 51.2 |
| B, removal | anger | C | 50.1 / 50.1 | 50.0 / 50.1 | 50.0 / 49.9 | 50.0 / 50.0 | 50.0 / 50.5 | 50.0 / 50.1 | 50.1 / 50.5 |
| B, removal | disgust | C | 50.1 / 50.4 | 53.7 / 54.6 | 50.0 / 50.1 | 50.2 / 51.4 | 50.0 / 50.0 | 50.1 / 55.7 | 51.8 / 52.4 |
| Exp39 B, same model without conditional negatives | sentiment | R | 61.6 / 60.4 | 63.4 / 63.5 | 60.0 / 59.0 | 62.8 / 62.6 | 60.5 / 58.3 | 62.9 / 61.8 | 64.2 / 62.4 |
| Exp39 B, same model without conditional negatives | happy | R | 65.6 / 63.1 | 59.9 / 60.2 | 62.6 / 62.3 | 60.0 / 60.2 | 65.2 / 64.9 | 58.7 / 59.6 | 65.4 / 62.8 |
| Exp39 B, same model without conditional negatives | sad | R | 50.7 / 51.6 | 50.0 / 50.3 | 50.2 / 50.9 | 49.8 / 50.3 | 50.8 / 52.3 | 50.0 / 50.7 | 50.7 / 50.5 |
| Exp39 B, same model without conditional negatives | anger | R | 50.0 / 50.0 | 50.1 / 51.2 | 50.0 / 50.3 | 50.0 / 50.3 | 50.2 / 51.3 | 50.0 / 50.1 | 50.6 / 50.8 |
| Exp39 B, same model without conditional negatives | disgust | R | 50.9 / 50.9 | 52.2 / 53.0 | 50.7 / 51.5 | 51.5 / 55.5 | 50.7 / 51.2 | 52.5 / 54.0 | 52.5 / 52.5 |
| Exp39 B, same model without conditional negatives | sentiment | U1 | 61.0 / 60.3 | 64.0 / 63.7 | 59.7 / 58.4 | 62.8 / 63.5 | 60.7 / 59.8 | 62.5 / 61.9 | 64.2 / 63.6 |
| Exp39 B, same model without conditional negatives | happy | U1 | 65.5 / 63.2 | 59.9 / 61.0 | 63.6 / 63.0 | 59.9 / 60.3 | 65.4 / 63.1 | 58.7 / 59.4 | 66.2 / 63.1 |
| Exp39 B, same model without conditional negatives | sad | U1 | 50.8 / 51.1 | 50.0 / 50.3 | 50.5 / 50.4 | 50.0 / 50.0 | 50.2 / 51.7 | 50.0 / 50.7 | 50.6 / 51.1 |
| Exp39 B, same model without conditional negatives | anger | U1 | 50.0 / 50.0 | 50.3 / 50.6 | 50.1 / 50.0 | 50.0 / 50.1 | 50.2 / 50.8 | 50.0 / 50.4 | 50.6 / 53.0 |
| Exp39 B, same model without conditional negatives | disgust | U1 | 50.2 / 51.2 | 52.7 / 54.9 | 50.1 / 51.8 | 52.0 / 56.5 | 50.1 / 50.5 | 53.3 / 54.8 | 53.6 / 56.1 |
| Exp39 B, same model without conditional negatives | sentiment | U2 | 61.8 / 61.1 | 62.4 / 62.4 | 60.1 / 58.6 | 62.1 / 62.8 | 60.6 / 59.7 | 61.1 / 61.2 | 63.6 / 61.3 |
| Exp39 B, same model without conditional negatives | happy | U2 | 65.9 / 63.3 | 58.9 / 59.7 | 62.7 / 62.3 | 58.9 / 59.7 | 65.4 / 65.0 | 58.0 / 57.6 | 66.1 / 62.5 |
| Exp39 B, same model without conditional negatives | sad | U2 | 50.8 / 50.9 | 50.1 / 50.5 | 50.3 / 50.3 | 50.0 / 50.0 | 50.7 / 52.4 | 50.1 / 50.5 | 50.9 / 51.3 |
| Exp39 B, same model without conditional negatives | anger | U2 | 50.0 / 49.9 | 50.0 / 50.1 | 50.0 / 50.0 | 50.0 / 50.9 | 50.2 / 50.8 | 50.0 / 50.3 | 50.3 / 52.1 |
| Exp39 B, same model without conditional negatives | disgust | U2 | 50.7 / 51.1 | 53.0 / 57.2 | 50.5 / 51.3 | 50.5 / 56.2 | 50.6 / 50.9 | 52.2 / 54.9 | 53.0 / 52.9 |
| Exp39 B, same model without conditional negatives | sentiment | C | 61.7 / 60.3 | 63.2 / 63.4 | 59.6 / 59.3 | 63.3 / 63.0 | 60.8 / 59.8 | 62.8 / 61.5 | 63.9 / 62.1 |
| Exp39 B, same model without conditional negatives | happy | C | 65.8 / 64.2 | 59.1 / 60.9 | 62.4 / 61.1 | 60.0 / 60.2 | 65.3 / 64.8 | 58.7 / 58.5 | 65.7 / 61.2 |
| Exp39 B, same model without conditional negatives | sad | C | 50.8 / 51.7 | 50.1 / 50.3 | 50.3 / 50.3 | 50.0 / 50.6 | 50.7 / 51.7 | 50.0 / 50.3 | 50.7 / 51.4 |
| Exp39 B, same model without conditional negatives | anger | C | 50.0 / 50.1 | 50.0 / 50.9 | 50.0 / 50.7 | 50.0 / 51.0 | 50.3 / 51.5 | 50.0 / 50.4 | 50.5 / 51.7 |
| Exp39 B, same model without conditional negatives | disgust | C | 50.5 / 51.4 | 52.5 / 57.9 | 50.3 / 51.4 | 51.6 / 55.4 | 50.7 / 51.5 | 52.6 / 53.1 | 53.7 / 52.9 |

## mosei_multitask: fixed representation, preference chosen on validation

| run | task | test balanced accuracy | chosen preference | span over preferences | 2 standard errors |
|---|---|---|---|---|---|
| A, control | anger | 59.2 | [0.0, 1.0, 0.0] | 2.2 | 1.5 |
| A, control | disgust | 66.3 | [0.0, 0.0, 1.0] | 1.3 | 1.5 |
| A, control | happy | 66.2 | [0.0, 1.0, 0.0] | 1.1 | 1.5 |
| A, control | sad | 60.2 | [0.5, 0.0, 0.5] | 1.4 | 1.5 |
| A, control | sentiment | 64.0 | [0.0, 1.0, 0.0] | 0.9 | 1.5 |
| B, removal | anger | 59.7 | [0.33, 0.33, 0.33] | 1.3 | 1.5 |
| B, removal | disgust | 66.6 | [0.75, 0.0, 0.25] | 1.7 | 1.5 |
| B, removal | happy | 64.2 | [0.0, 0.5, 0.5] | 1.3 | 1.5 |
| B, removal | sad | 60.0 | [0.0, 0.25, 0.75] | 1.5 | 1.5 |
| B, removal | sentiment | 63.7 | [0.0, 0.0, 1.0] | 0.9 | 1.5 |
| Exp39 B, same model without conditional negatives | anger | 60.7 | [0.0, 1.0, 0.0] | 1.0 | 1.5 |
| Exp39 B, same model without conditional negatives | disgust | 68.0 | [0.0, 0.75, 0.25] | 1.7 | 1.5 |
| Exp39 B, same model without conditional negatives | happy | 65.5 | [0.0, 0.75, 0.25] | 0.8 | 1.5 |
| Exp39 B, same model without conditional negatives | sad | 60.4 | [0.0, 0.75, 0.25] | 1.1 | 1.5 |
| Exp39 B, same model without conditional negatives | sentiment | 64.1 | [0.25, 0.75, 0.0] | 1.1 | 1.5 |

## mosei_multitask: groups, penalties and gradients (median over the last 20 % of training)

| run | quantity | value |
|---|---|---|
| A, control | groups: agreement r1-r2, first / last | 0.52 / 0.46 |
| A, control | number of groups for M1 / M2, last | 15 / 20 |
| A, control | conflict_base/M1_LR_vs_DB | -0.041 |
| A, control | conflict_base/M1_LR_vs_DW | +0.112 |
| A, control | conflict_base/M1_LR_vs_LU | +0.137 |
| A, control | conflict_base/M1_LU_vs_DB | +0.369 |
| A, control | conflict_base/M1_LU_vs_DW | -0.040 |
| A, control | conflict_base/M2_LR_vs_DB | +0.041 |
| A, control | conflict_base/M2_LR_vs_DW | +0.033 |
| A, control | conflict_base/M2_LR_vs_LU | -0.067 |
| A, control | conflict_base/M2_LU_vs_DB | +0.421 |
| A, control | conflict_base/M2_LU_vs_DW | -0.037 |
| A, control | penalty/r1 | +0.770 |
| A, control | penalty/r2 | +0.740 |
| A, control | penalty/u1 | +0.005 |
| A, control | penalty/u2 | +0.006 |
| A, control | removal_over_acquisition_encoder/r1_adapters | +0.221 |
| A, control | removal_over_acquisition_encoder/r1_base | +0.191 |
| A, control | removal_over_acquisition_encoder/r2_adapters | +0.255 |
| A, control | removal_over_acquisition_encoder/r2_base | +0.147 |
| A, control | removal_over_acquisition_encoder/u1_adapters | +0.529 |
| A, control | removal_over_acquisition_encoder/u1_base | +0.513 |
| A, control | removal_over_acquisition_encoder/u2_adapters | +0.501 |
| A, control | removal_over_acquisition_encoder/u2_base | +0.469 |
| A, control | removal_over_acquisition_head/r1 | +0.501 |
| A, control | removal_over_acquisition_head/r2 | +0.507 |
| A, control | removal_over_acquisition_head/u1 | +0.499 |
| A, control | removal_over_acquisition_head/u2 | +0.503 |
| B, removal | groups: agreement r1-r2, first / last | 0.52 / 0.80 |
| B, removal | number of groups for M1 / M2, last | 12 / 10 |
| B, removal | conflict_base/M1_LR_vs_DB | -0.153 |
| B, removal | conflict_base/M1_LR_vs_DW | +0.623 |
| B, removal | conflict_base/M1_LR_vs_LU | -0.121 |
| B, removal | conflict_base/M1_LU_vs_DB | +0.327 |
| B, removal | conflict_base/M1_LU_vs_DW | -0.074 |
| B, removal | conflict_base/M2_LR_vs_DB | -0.042 |
| B, removal | conflict_base/M2_LR_vs_DW | -0.570 |
| B, removal | conflict_base/M2_LR_vs_LU | -0.039 |
| B, removal | conflict_base/M2_LU_vs_DB | +0.366 |
| B, removal | conflict_base/M2_LU_vs_DW | +0.069 |
| B, removal | penalty/r1 | +0.433 |
| B, removal | penalty/r2 | +0.529 |
| B, removal | penalty/u1 | +0.001 |
| B, removal | penalty/u2 | +0.001 |
| B, removal | removal_over_acquisition_encoder/r1_adapters | +0.262 |
| B, removal | removal_over_acquisition_encoder/r1_base | +0.240 |
| B, removal | removal_over_acquisition_encoder/r2_adapters | +0.173 |
| B, removal | removal_over_acquisition_encoder/r2_base | +0.158 |
| B, removal | removal_over_acquisition_encoder/u1_adapters | +0.548 |
| B, removal | removal_over_acquisition_encoder/u1_base | +0.532 |
| B, removal | removal_over_acquisition_encoder/u2_adapters | +0.561 |
| B, removal | removal_over_acquisition_encoder/u2_base | +0.526 |
| B, removal | removal_over_acquisition_head/r1 | +0.498 |
| B, removal | removal_over_acquisition_head/r2 | +0.498 |
| B, removal | removal_over_acquisition_head/u1 | +0.501 |
| B, removal | removal_over_acquisition_head/u2 | +0.502 |

