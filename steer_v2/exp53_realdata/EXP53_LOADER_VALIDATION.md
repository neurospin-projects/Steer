# EXP53 loader validation

Repaired loader (`data53.py`), masked encoder (`enc53.py`), checks (`validate53.py`, `check53.py`). Every job on Jean Zay repeats all checks before training and stops if one fails.

## Checks

All 25 loader checks pass on both datasets:

- adding padding, or writing noise into padded positions, changes the output by less than 1e-6; a sample gives the same output alone and in a batch;
- masks are independent between modalities and between views (overlap equal to what random positions give; correlation of kept fractions below 0.13);
- no view is empty, one observed frame always stays, only valid positions are used;
- samples without any observed video frame give a finite output that does not depend on their length;
- no video (MOSEI) or sample id (UR-FUNNY) is in two splits; labels are not read by views or samplers;
- losses and gradients are finite; same seed gives the same batches and views.

`check53.py`: the one-pass losses and routed gradients equal the validated Exp54 code (largest relative difference 5e-4), the penalty cancels at the centroid, the probe equals scikit-learn. An interrupted run ends with exactly the same weights as an uninterrupted one.

**Not solved by the loader:** some texts occur in two official splits (UR-FUNNY: {'train-valid': 11, 'train-test': 11, 'valid-test': 2}; MOSEI: {'train-valid': 2, 'train-test': 10, 'valid-test': 2}). The splits are official and were left as they are. The UR-FUNNY file has no speaker or video identifier, so grouping cannot be controlled there.

## Data

| | UR-FUNNY | MOSEI multitask |
|---|---|---|
| samples kept, train / validation / test | 8074 / 1034 / 1058 | 16265 / 1869 / 4643 |
| samples with an observed frame in both modalities | 7655 / 978 / 999 | 16183 / 1867 / 4594 |
| training length, 5 / 50 / 95 % percentiles | 3 / 13 / 20 | 9 / 22 / 50 |
| vision features (constant ones) | 371 (168) | 35 (0) |
| observed share of valid vision frames | 0.26 | 0.97 |

## Augmentation

| | UR-FUNNY vision | UR-FUNNY text | MOSEI vision | MOSEI text |
|---|---|---|---|---|
| valid frames removed | 0.40 | 0.40 | 0.41 | 0.40 |
| observed frames removed | 0.30 | 0.40 | 0.41 | 0.40 |
| observed frames left, median | 2 | 7 | 12 | 12 |
| views with one observed frame left | 0.43 | 0.04 | 0.02 | 0.00 |
| signal to noise, dB | 5.7 | 8.7 | 9.0 | 8.6 |
| similarity of the two views (mean-pooled input) | 0.82 | 0.57 | 0.95 | 0.58 |
| view found among 512 from mean-pooled input | 0.51 | 0.72 | 0.95 | 0.69 |

On UR-FUNNY, 43 % of the vision views keep a single observed frame: there is little left to match, and this cannot be repaired by the loader. On MOSEI the mean-pooled raw video already finds its own second view in 95 % of cases among 512, so the vision unique loss is nearly solved by the input statistics.

## Sampling

| | UR-FUNNY standard | UR-FUNNY controlled | MOSEI standard | MOSEI controlled |
|---|---|---|---|---|
| batches per epoch | 59 | 59 | 126 | 126 |
| coverage of usable samples | 0.987 | 0.987 | 0.997 | 0.997 |
| batches of one exact length | 0.00 | 0.81 | 0.00 | 0.81 |
| length range inside a batch, mean | 18.12 | 0.32 | 45.19 | 0.39 |
| negatives of equal length (of 127) | 15 | 116 | 4 | 114 |
| matching loss from the true length alone | 2.31 | 4.72 | 1.41 | 4.69 |
| the same, from the number of frames left in each view | 4.66 | 4.93 | 4.72 | 5.01 |
| different videos in a batch of 128 | 128 | 128 | 122 | 120 |

Chance loss is ln 128 = 4.85. With the old loader the true length was visible and gave a loss of 2.3 (UR-FUNNY) and about 1.2 (MOSEI) without any content. Masked, independently dropped views remove most of it (4.66 or more); controlled batches remove the rest.
