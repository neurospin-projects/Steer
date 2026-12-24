# EXP51CPT report: compactness strengthens texture but does not push shape out of the unique heads

Trifeature V2, seed 42, one run per variant. Rules fixed in the protocol before the results. Linear / MLP accuracy, held-out 3,000 [test 200], %. Chance: shape 6.7, deformation and texture 10. Full numbers: `EXP51CPT_tables.md`.

Start = Exp51BAL B. A = continued unchanged. B = A + within-group compactness on u1 and u2. Encoders, r1 and r2 are frozen (largest probe change 0.00).

## Answer

**The hypothesis is not supported, for u1 or for u2.** Compactness does not make PCA effective on the unique heads, and neither head is clean.

| after PCA (99.5 %) | shape in u1, strongest | deformation in u1 | shape in u2, strongest | texture in u2 | components u1 / u2 |
|---|---|---|---|---|---|
| start | 38.6 / 69.4 [41.0 / 70.0] | 74.6 / 79.9 | 16.0 / 33.8 [11.0 / 27.5] | 57.8 / 62.7 | 92 / 106 |
| A, continued | 36.4 / 67.5 [35.5 / 70.5] | 75.2 / 79.5 | 13.8 / 27.8 [11.0 / 24.5] | 55.5 / 64.1 | 87 / 104 |
| B, + compactness | 31.8 / 67.1 [34.5 / 72.0] | 76.7 / 81.0 | 12.9 / 24.4 [11.5 / 18.5] | 69.0 / 66.7 | 74 / 97 |

- **PCA is not effective in B:** the strongest shape reading (MLP) falls by 3.8 points in u1 and 3.2 in u2; the rule asked for 10.
- **B is not better than A:** -0.5 points in u1 and -3.4 in u2 (MLP), below the 5 points that we interpret.
- u2 counts as "reduced" against the start in B, but also in A: more training alone does most of it. The MLP still reads 24.4 %, above our limit of 20.

Shape in the heads as saved, without PCA: B u1 45.1 / 58.4 [46.0 / 58.5], u2 18.2 / 19.6 [10.0 / 12.5]; A u1 45.2 / 53.7 [46.5 / 53.5], u2 16.1 / 17.3 [13.5 / 14.0]. The u2 values look clean only in these coordinates: the same function in PCA coordinates gives up to 27.6 (B) and 31.8 (A) with the MLP.

## What compactness did

- **It strengthened texture:** 69.0 / 66.7 against 55.5 / 64.1 in A after PCA (+13.5 linear, +2.6 MLP). It is easier to read linearly; the MLP gain is too small to interpret.
- **It concentrated the heads, but not enough:** effective rank 31 to 16 (u1) and 62 to 44 (u2); PCA still keeps 74 and 97 of 128 components.
- **It cost acquisition:** L_U1 5.14 to 5.38, L_U2 0.21 to 0.36. Its gradient opposes acquisition (cosine -0.27 and -0.56 at the end).

## Why PCA does not help

Shape is mostly in the **middle** of the spectrum (from 90 to 99.5 % of the variance), which the 99.5 % rule keeps.

| B | dominant (first 90 %) | middle (90 to 99.5 %) | discarded |
|---|---|---|---|
| u1, components | 18 | 56 | 54 |
| u1, shape | 15.2 / 34.6 | 29.1 / 63.7 | 29.8 / 56.6 |
| u1, deformation | 76.2 / 81.3 | 28.3 / 62.0 | 20.1 / 52.6 |
| u2, components | 43 | 54 | 31 |
| u2, shape | 9.8 / 12.1 | 12.3 / 20.5 | 14.1 / 19.1 |
| u2, texture | 68.7 / 68.1 | 24.0 / 49.5 | 18.1 / 31.4 |

In the shared heads the wanted factor fills 13 strong directions and the unwanted ones are tiny. In the unique heads there is no such gap.

**Observation made after the results, not a finding:** the dominant part of u2 alone reads shape at 9.8 / 12.1 [7.0 / 8.5] and keeps the texture. At the start it was already 10.9 / 16.5, so this does not come from compactness alone. A 90 % threshold would be chosen with the labels in view, which the PCA rule forbids. It needs a label-free criterion fixed in advance and another seed. It would not solve u1 (shape 34.6 with the MLP).

## Limits

- One seed. The start weights are the same for A and B.
- The partners come from descriptors made for this synthetic data; 74 % share the unique factor.
- The critic between u and the shared head of the other modality still finds dependence in B after PCA: AUC 0.745 (u1) and 0.573 (u2).
