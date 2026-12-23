# EXP51 PCA extension: adaptive PCA keeps shape and brings the unique factors close to chance without training; further training brings part of them back

2026-12-23. Trifeature V2, seed 42, pilot (job 275876, complete). Start = B-linear strong; encoders and u1, u2 frozen. [Protocol](EXP51PCA_protocol_adaptive_PCA_and_smaller_shared_heads_from_B_linear_strong.md); full numbers in `EXP51PCA_tables.md`. Accuracy in %, **linear (primary) / MLP (secondary), held-out 3,000 [test 200]**. Chance: shape 6.7, deformation and texture 10.

## Verdict

**No method meets the prespecified success rule on both heads. Adaptive PCA is the closest and the simplest.**

- It selected **14 components** without labels, keeping 99.53 % (r1) and 99.72 % (r2) of the variance.
- **r2: near chance**, texture 10.3 / 15.8. **r1: partial**, deformation 12.5 / 18.5 for the whole head, but the highest reading of the MLP is 23.4, above the limit of 20.
- Shape is kept: 97.8 in r1, 100 in r2. Validation InfoNCE is unchanged (2.664).
- **1,000 more updates did not help.** In the 16-d heads, the unique factors became more readable for the linear probe.

## Shared heads

| model | shape in r1 | deformation in r1 | shape in r2 | texture in r2 |
|---|---|---|---|---|
| B-linear strong, 128, as saved | 98.2 / 98.2 [96.5 / 96.5] | 44.1 / 29.0 [51.5 / 26.0] | 100.0 / 100.0 [100.0 / 100.0] | 38.7 / 26.9 [35.5 / 24.0] |
| same model, PCA coordinates | 98.0 / 95.8 [96.5 / 96.0] | 45.0 / 57.6 [52.0 / 62.5] | 100.0 / 99.8 [100.0 / 99.5] | 45.2 / 48.6 [40.0 / 42.5] |
| continued 128, 1,000 updates | 98.0 / 97.5 [97.5 / 97.0] | 40.9 / 25.8 [43.0 / 25.5] | 100.0 / 100.0 [100.0 / 100.0] | 47.1 / 31.8 [42.5 / 31.5] |
| PCA 32, no training | 98.0 / 96.8 [97.5 / 96.0] | 27.6 / 44.6 [27.5 / 43.0] | 100.0 / 100.0 [100.0 / 100.0] | 28.8 / 34.4 [27.0 / 31.5] |
| shared 32, 1,000 updates | 97.9 / 97.7 [97.5 / 97.0] | 31.6 / 22.9 [32.0 / 26.0] | 100.0 / 100.0 [100.0 / 100.0] | 38.1 / 32.2 [37.5 / 32.0] |
| PCA 16, no training | 97.6 / 97.6 [96.5 / 96.5] | 14.9 / 25.7 [15.5 / 26.5] | 100.0 / 100.0 [100.0 / 100.0] | 13.5 / 16.6 [14.5 / 15.0] |
| shared 16, 1,000 updates | 97.9 / 97.9 [97.0 / 97.0] | 21.0 / 15.3 [21.0 / 16.5] | 100.0 / 100.0 [100.0 / 100.0] | 17.7 / 21.0 [15.5 / 22.0] |
| **adaptive PCA, 14, no training** | 97.8 / 97.9 [96.5 / 96.0] | **12.5 / 18.5** [12.5 / 22.5] | 100.0 / 99.9 [100.0 / 100.0] | **10.3 / 15.8** [12.0 / 16.5] |

## Unique heads (frozen, identical in every model)

| shape in u1 | deformation in u1 | shape in u2 | texture in u2 |
|---|---|---|---|
| 52.6 / 75.1 [50.0 / 75.5] | 80.1 / 83.7 [83.0 / 89.0] | 21.8 / 87.6 [19.0 / 89.0] | 60.4 / 64.7 [60.5 / 67.0] |

Shape is still readable in both unique heads. This experiment did not address it.

## Prespecified reading: highest reading of the unwanted factor

Highest accuracy over the whole head, its directions with variance of at least 1e-4 and those below.

| model | r1, deformation | r2, texture | verdict r1 / r2 |
|---|---|---|---|
| start, PCA coordinates | 45.0 / 57.6 | 47.0 / 48.6 | reference |
| continued 128 | 50.4 / 60.7 | 53.6 / 49.5 | insufficient / insufficient |
| PCA 32, no training | 27.6 / 44.6 | 28.8 / 34.4 | partial / partial |
| shared 32, trained | 31.6 / 34.2 | 39.0 / 40.8 | insufficient / insufficient |
| PCA 16, no training | 14.9 / 25.7 | 13.5 / 16.6 | partial / near chance |
| shared 16, trained | 21.0 / 20.5 | 18.8 / 21.0 | partial / partial |
| **adaptive PCA, 14** | **12.5 / 23.4** | **10.9 / 15.8** | **partial / near chance** |

The miss on r1 is narrow. The 23.4 comes from an MLP on 13 of the 14 directions, while the MLP on all 14 reads 18.5. The smaller set contains no extra information, so this gap reflects the variability of the MLP probe. A small nonlinear trace of deformation probably remains: both values are above 10.

## What we learn

1. **The remainder was removable.** Cutting the directions that hold 0.3-0.5 % of the variance lowers deformation in r1 from 45.0 / 57.6 to 12.5 / 18.5 and texture in r2 from 45.2 / 48.6 to 10.3 / 15.8. Shape loses 0.2 points in r1 and none in r2. Unlike shrinkage, the cut directions are gone from the output.
2. **Spare directions are the problem.** From 14 to 16 to 32 dimensions, without training, the linear reading of deformation goes 12.5, 14.9, 27.6. Fifteen groups need at most 14 directions; whatever is added can carry unique information.
3. **Training refills the spare directions.** The within-group penalty keeps falling during the 1,000 updates (r1 0.0157 to 0.0108 with 16 dimensions), yet the highest linear reading rises by 6.1 (r1) and 5.4 (r2) points with 16 dimensions, and by 4.0 and 10.1 with 32. By the prespecified rule (5 points for either probe), unique information returns in both 16-d heads and in r2 with 32. The MLP changes are mixed (-10.4 to +6.4). The penalty value is therefore not a reliable measure of removal.
4. **The MLP value of B-linear strong was too optimistic.** Rotating the same model to PCA coordinates changes its MLP reading of deformation from 29.0 to 57.6. The information is the same; only its accessibility to a standardised MLP changes. The 29.0 / 26.9 in the previous report understate what was left.

## Checks

- Encoders and unique heads unchanged: probe change 0.00, parameter change 0. Folding the PCA into the head is exact to 2e-7.
- No collapse; same-shape retrieval 98.1 % as before. Matched-instance retrieval stays at the level expected without instance information shared between modalities (R@1 0.5 %).
- Dependence between u1 and r2 is unchanged (AUC 0.88), as expected: u1 still contains shape.

## Limits

- **PCA alone is not the mechanism.** It works after the strong penalty has separated the variances: the common spectrum falls from 4.6e-3 (component 13) to 1.1e-3 (14) and 6.6e-4 (15). It was not tested on Exp48 F without the penalty.
- **The threshold matters:** 99 % gives 12 components, 99.5 % gives 14, 99.9 % gives 32. The 99.5 % value was fixed beforehand, but it happens to land on the number of shape directions.
- One seed, and shape is very clearly clustered here.

## Options for discussion (nothing launched)

1. **Adopt B-linear strong followed by adaptive PCA as the shared-head step**, applied once at the end, without further training of r1 and r2. *Recommended*, to be confirmed on other seeds later.
2. Choose the dimension as (number of discovered groups - 1), also without labels. Here it gives the same 14 and avoids the variance threshold.
3. **The unique heads are now the main obstacle.** The B-nonlinear experiment tests them directly; read it before deciding on u1 and u2.
