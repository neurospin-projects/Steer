# EXP51 balanced kernel extension: a balanced Gaussian + polynomial penalty strongly reduces shape in u2 and keeps texture, but fails on u1, r1 and r2

2026-12-24. Trifeature V2, seed 42, pilot. Rules: [protocol](EXP51BAL_protocol_gradient_balanced_gaussian_and_polynomial_kernel_removal_on_all_four_heads.md), frozen before any run. Runs match Exp51KERNEL (same settings, bandwidths and first-step losses). Two earlier jobs (280662, 283124) froze at start on a storage fault and trained nothing; the results come from a later complete job.

> **Correction, 2026-12-24 (later the same day).** In PCA coordinates, the MLP reads 37.5 % of shape from the same u2 head of B, not 19.4 %, and 72.1 % from u1, not 62.0 %. Quote about 37 % for u2. The verdicts below already used the strongest reading (37.1 %) and do not change. The comparison with Exp49 CLUB below is withdrawn. Details: [report on PCA for all heads](EXP51PCA4_report_PCA_on_all_heads_cleans_shared_heads_but_not_unique_heads_and_no_variant_is_selective_in_all_four.md).

All values: linear / MLP, held-out 3,000 [test 200], in %. Linear = primary probe. Chance: shape 6.7, deformation and texture 10. Encoders frozen; 1,000 updates.

## Main result

1. **u2 works with B.** Shape falls from 21.8 / 87.6 to 18.3 / 19.4 [15.5 / 12.5]; texture stays at 59.1 / 66.3 (start 60.4 / 64.7). Fresh critics agree: AUC(u2, r1) 0.800 -> 0.580, AUC(u2, r2) 0.887 -> 0.603.
2. **It is "reduced", not removed.** An MLP trained only on the directions with variance of at least 1e-4 still reads 37.1 % of shape.
3. **u1 fails.** Shape falls only from 52.6 / 75.1 to 45.6 / 62.0 [44.5 / 59.5], although 78 % of the excess penalty was removed. Deformation 77.9 / 81.7 (start 80.1 / 83.7).
4. **r1 and r2 are not solved.** Their main directions are cleaner than without a penalty, but the tiny directions still hold deformation (45.6 / 57.1) and texture (46.8 / 43.8).
5. **The unified framework does not succeed** by the prespecified rule: one head of four is reduced.

## Unique heads

| configuration | shape <- u1 | deformation <- u1 | shape <- u2 | texture <- u2 |
|---|---|---|---|---|
| start (B-linear strong) | 52.6 / 75.1 [50.0 / 75.5] | 80.1 / 83.7 [83.0 / 89.0] | 21.8 / 87.6 [19.0 / 89.0] | 60.4 / 64.7 [60.5 / 67.0] |
| control, no penalty | 69.7 / 75.8 [63.0 / 73.0] | 80.3 / 83.5 [84.0 / 87.0] | 50.9 / 89.4 [48.5 / 84.5] | 57.9 / 66.2 [59.0 / 66.5] |
| linear, weight 5 | 48.7 / 73.9 [51.5 / 72.0] | 80.2 / 83.6 [86.0 / 88.5] | 21.9 / 82.0 [20.5 / 81.5] | 60.1 / 66.3 [59.5 / 65.5] |
| Gaussian, weight 5 | 62.0 / 75.0 [56.5 / 76.0] | 80.5 / 84.3 [83.5 / 89.0] | 22.6 / 80.9 [20.0 / 80.0] | 59.4 / 65.5 [58.0 / 65.0] |
| **A: Gaussian, balanced** | 43.9 / 69.3 [43.0 / 68.5] | 79.1 / 81.3 [83.0 / 85.0] | 18.1 / 47.8 [15.5 / 39.5] | 57.0 / 66.0 [58.5 / 61.0] |
| **B: Gaussian + polynomial, balanced** | 45.6 / 62.0 [44.5 / 59.5] | 77.9 / 81.7 [82.0 / 89.5] | **18.3 / 19.4 [15.5 / 12.5]** | 59.1 / 66.3 [55.0 / 64.5] |

## Shared heads

| configuration | shape <- r1 | deformation <- r1 | shape <- r2 | texture <- r2 |
|---|---|---|---|---|
| start | 98.2 / 98.2 [96.5 / 96.5] | 44.1 / 29.0 [51.5 / 26.0] | 100 / 100 [100 / 100] | 38.7 / 26.9 [35.5 / 24.0] |
| control, no penalty | 98.3 / 98.2 [98.0 / 96.5] | 65.9 / 68.6 [70.0 / 74.0] | 100 / 100 [100 / 100] | 63.5 / 60.1 [56.5 / 54.0] |
| **A** | 98.2 / 98.2 [98.0 / 97.0] | 39.2 / 22.2 [40.5 / 24.0] | 100 / 100 [100 / 100] | 40.4 / 12.8 [38.0 / 11.5] |
| **B** | 98.2 / 98.0 [98.0 / 97.0] | 40.0 / 21.4 [39.0 / 21.5] | 100 / 100 [100 / 100] | 40.5 / 15.8 [36.5 / 14.0] |

## Prespecified verdicts (update 1,000, held-out)

Highest reading of the unwanted factor over the whole head, the main and the tiny directions.

| head | A: highest reading | A: verdict | B: highest reading | B: verdict |
|---|---|---|---|---|
| r1 | 45.6 / 58.7 | no sufficient reduction; penalty not minimised (55 % left) | 45.6 / 57.1 | no sufficient reduction; penalty not minimised (55 % left) |
| r2 | 46.7 / 47.0 | no sufficient reduction; penalty not minimised (55 % left) | 46.8 / 43.8 | no sufficient reduction; penalty not minimised (58 % left) |
| u1 | 43.9 / 72.7 | no sufficient reduction (48 % left) | 45.6 / 70.9 | no sufficient reduction (22 % left) |
| u2 | 19.2 / 64.4 | reduced, wanted factor lost (texture -3.4, limit -3) | **18.3 / 37.1** | **reduced**, texture kept (-1.3) (11 % left) |

| question (highest MLP reading, 10 points needed) | u1 | u2 |
|---|---|---|
| strength: A minus Gaussian weight 5 | -4.5: no | **-19.9: yes** |
| nonlinear sensitivity: B minus A | -1.8: no | **-27.3: yes** |

## Reading

- **Both ingredients matter for u2:** a removal gradient of about half the contrastive one, and a kernel sensitive to second-order structure. Before training, the B gradient was almost orthogonal to the linear one on u2 (cosine 0.17), against 0.86 for the Gaussian mean.
- **u1 is a different problem.** For B on u1 the penalty was largely minimised, so weak optimisation is not the main explanation. Two explanations remain and this experiment does not separate them: the shape that is left is in structure this kernel does not see at these bandwidths, or deformation and shape are entangled in the frozen encoder 1.
- **r1, r2:** as expected beforehand, nothing in this penalty removes information from tiny directions.
- **Comparison with Exp49 CLUB on u2** (shape 35.5 / 40.4, texture 68.2 / 66.6): B leaves less shape over the whole head, but the starts differ and texture is lower for the linear probe. It is not a matched comparison.

## Limits

One seed; centroid only; frozen encoders; no preference-conditioned training here. The last common update is reported and no other setting was tried.

## Consequence for steer_exp50

steer_exp50 B uses the same kernel combination and the same target ratio of 0.5, with trained encoders. This supports its choice of kernel for u2. It predicts difficulty on u1 and in the tiny directions of r1 and r2; whether training the encoder changes this is what steer_exp50 tests. Its protocol stays unchanged.
