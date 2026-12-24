# EXP53: downstream results of the acquisition models

Official test split, seed 42. Linear probe with balanced class weights, balanced accuracy (guessing = 50). Strict budget: the classifier and the single representation are chosen by 5-fold cross-validation inside the labelled training rows (whole videos kept together on MOSEI). Intervals resample videos on MOSEI and clips on UR-FUNNY. `*`: at least 1 point and the interval excludes 0. No preference is involved here.

## UR-FUNNY

| model | 5 % | 10 % | 5 and 10 % (95 % interval) | 100 % | 100 %: accuracy | macro-F1 | AUROC |
|---|---|---|---|---|---|---|---|
| length | 50.8 | 51.6 | 51.2 (50.2, 52.1) | 52.4 | 52.3 | 51.7 | 53.4 |
| raw | 58.0 | 60.0 | 59.0 (57.1, 60.8) | 61.9 | 61.9 | 61.9 | 66.6 |
| untrained | 54.8 | 55.6 | 55.2 (53.2, 57.0) | 58.7 | 58.7 | 58.7 | 60.4 |
| shared_standard | 56.3 | 57.3 | 56.8 (54.7, 58.7) | 57.7 | 57.7 | 57.7 | 61.9 |
| shared_controlled | 56.7 | 57.1 | 56.9 (55.0, 58.8) | 59.4 | 59.4 | 59.3 | 62.0 |
| vision | 53.9 | 54.5 | 54.2 (52.0, 56.3) | 57.3 | 57.3 | 57.3 | 58.9 |
| text | 60.2 | 61.7 | 60.9 (58.9, 63.1) | 61.4 | 61.3 | 61.3 | 67.9 |
| joint | 61.1 | 62.3 | 61.7 (59.6, 63.9) | 62.9 | 62.9 | 62.9 | 67.9 |

| difference | 5 and 10 % labels | 100 % labels |
|---|---|---|
| text - raw | +2.0 (+0.5, +3.4) * | -0.5 (-3.3, +2.2) |
| vision - raw | -4.8 (-7.5, -2.4) | -4.6 (-8.6, -0.9) |
| joint - raw | +2.7 (+1.2, +4.2) * | +1.0 (-1.8, +3.7) |
| joint - text | +0.7 (-0.1, +1.7) | +1.5 (-0.5, +3.5) |
| shared_controlled - untrained | +1.7 (-0.0, +3.4) | +0.7 (-2.7, +4.1) |
| joint - shared_controlled | +4.8 (+2.8, +6.9) * | +3.5 (+0.7, +6.3) * |
| text - untrained | +5.8 (+3.2, +8.5) * | +2.7 (-0.6, +6.1) |

One representation at a time, 5 and 10 % labels (no choice made):

| model | h1 (vision) | h2 (text) | r1 | r2 | u1 | u2 |
|---|---|---|---|---|---|---|
| untrained | 55.0 | 55.0 | - | - | - | - |
| shared_controlled | 56.4 | 57.6 | 56.1 | 57.0 | - | - |
| vision | 54.3 | - | - | - | 53.7 | - |
| text | - | 60.7 | - | - | - | 61.1 |
| joint | 55.0 | 61.5 | 55.5 | 60.0 | 54.2 | 62.2 |

## MOSEI

| model | 5 % | 10 % | 5 and 10 % (95 % interval) | 100 % | 100 %: accuracy | macro-F1 | AUROC |
|---|---|---|---|---|---|---|---|
| length | 51.4 | 52.1 | 51.7 (51.3, 52.2) | 53.7 | 54.4 | 48.5 | 55.0 |
| raw | 59.9 | 61.8 | 60.9 (60.0, 61.6) | 66.0 | 67.2 | 60.4 | 71.8 |
| untrained | 57.4 | 59.2 | 58.3 (57.4, 59.1) | 62.2 | 62.1 | 56.0 | 66.7 |
| shared_standard | 60.7 | 62.1 | 61.4 (60.4, 62.3) | 64.1 | 64.9 | 58.1 | 68.9 |
| shared_controlled | 59.4 | 61.7 | 60.5 (59.7, 61.4) | 63.4 | 64.4 | 57.6 | 68.5 |
| vision | 53.7 | 54.9 | 54.3 (53.5, 55.1) | 57.5 | 59.0 | 52.8 | 60.7 |
| text | 61.4 | 63.3 | 62.4 (61.4, 63.2) | 65.4 | 64.0 | 58.4 | 70.5 |
| joint | 59.7 | 61.1 | 60.4 (59.5, 61.2) | 63.9 | 63.7 | 57.5 | 69.0 |

| difference | 5 and 10 % labels | 100 % labels |
|---|---|---|
| text - raw | +1.5 (+0.9, +2.1) * | -0.5 (-1.4, +0.3) |
| vision - raw | -6.6 (-7.3, -5.7) | -8.4 (-9.9, -7.0) |
| joint - raw | -0.5 (-1.1, +0.1) | -2.0 (-3.1, -1.0) |
| joint - text | -2.0 (-2.7, -1.3) | -1.5 (-2.5, -0.5) |
| shared_controlled - untrained | +2.3 (+1.5, +3.0) * | +1.2 (+0.1, +2.2) * |
| joint - shared_controlled | -0.2 (-0.6, +0.3) | +0.6 (-0.2, +1.4) |
| text - untrained | +4.1 (+3.3, +4.8) * | +3.3 (+2.2, +4.3) * |

Per task, balanced accuracy, 5 and 10 % labels | 100 %:

| model | sentiment | happy | sad | anger | surprise | disgust | fear |
|---|---|---|---|---|---|---|---|
| length | 52.4 \| 55.4 | 51.8 \| 54.7 | 51.4 \| 52.1 | 49.7 \| 51.8 | 50.3 \| 51.8 | 51.1 \| 51.3 | 55.5 \| 59.1 |
| raw | 68.8 \| 72.0 | 66.0 \| 69.0 | 58.1 \| 64.2 | 57.5 \| 65.0 | 56.1 \| 61.2 | 67.5 \| 71.4 | 51.9 \| 59.0 |
| untrained | 61.3 \| 63.1 | 61.8 \| 65.2 | 56.2 \| 60.2 | 54.6 \| 60.1 | 57.4 \| 61.6 | 63.3 \| 67.0 | 53.5 \| 58.1 |
| shared_controlled | 66.2 \| 69.2 | 61.2 \| 63.0 | 58.3 \| 58.7 | 59.8 \| 58.9 | 57.9 \| 62.0 | 66.4 \| 71.4 | 54.1 \| 60.4 |
| vision | 55.4 \| 58.7 | 61.2 \| 65.6 | 56.5 \| 59.8 | 52.4 \| 54.7 | 49.5 \| 52.7 | 53.1 \| 58.0 | 52.0 \| 53.3 |
| text | 68.3 \| 70.0 | 61.9 \| 64.6 | 58.9 \| 61.8 | 59.7 \| 65.2 | 60.2 \| 62.5 | 69.8 \| 71.9 | 57.9 \| 62.1 |
| joint | 69.1 \| 70.4 | 60.7 \| 64.7 | 56.4 \| 59.6 | 58.4 \| 57.0 | 55.4 \| 61.4 | 67.0 \| 72.1 | 55.7 \| 62.5 |

One representation at a time, 5 and 10 % labels (no choice made):

| model | h1 (vision) | h2 (text) | r1 | r2 | u1 | u2 |
|---|---|---|---|---|---|---|
| untrained | 55.1 | 58.4 | - | - | - | - |
| shared_controlled | 56.9 | 62.6 | 56.6 | 62.5 | - | - |
| vision | 54.4 | - | - | - | 53.5 | - |
| text | - | 62.6 | - | - | - | 61.9 |
| joint | 55.4 | 63.2 | 55.5 | 63.1 | 53.6 | 62.2 |

## Reading

- Length alone is close to guessing for the labels: it is a shortcut for L_R, not for the tasks.
- Text carries almost everything: with few labels the vision encoder is 6 to 8 points behind the text encoder in `joint` and in the specialists. Models without L_U2 have a weaker text encoder, so the gap is smaller there.
- With few labels, `text` is above raw features on both datasets (+2.0, +1.5) and `joint` on UR-FUNNY only (+2.7). With all labels, no model is reliably above raw features.
- Training L_R does not make the vision encoder useful for these tasks.
