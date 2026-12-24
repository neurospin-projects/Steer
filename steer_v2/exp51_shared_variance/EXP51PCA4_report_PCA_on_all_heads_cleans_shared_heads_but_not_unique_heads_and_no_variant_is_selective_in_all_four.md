# EXP51: adaptive PCA on all four heads cleans the shared heads, not the unique heads; no variant is selective in all four

2026-12-24. Trifeature V2, seed 42, pilot. Nothing was trained. Rules: [protocol with its amendment](EXP51PCAX_protocol_adaptive_PCA_after_nonlinear_kernel_removal_on_the_shared_heads.md); [full tables](EXP51PCA4_tables.md). The four variants were projected and evaluated in one job; the shared heads of B-linear are those of Exp51PCA (probe difference 0.00).

All values: linear / MLP, held-out 3,000 [test 200], in %. Linear = primary probe. Chance: shape 6.7, deformation and texture 10.

**Procedure:** one common basis for r1 and r2, one basis for u1 and one for u2; smallest k keeping at least 99.5 % of the variance, on the 9,600 training images, no labels. **Before** = all 128 components in PCA coordinates, the same function as the source model. **Strongest leakage** = highest reading of the unwanted factor over the whole head, its directions with variance of at least 1e-4 and those below.

## Answers

1. **Shared heads: PCA works for every variant.** Leakage falls by 33-39 points (linear) and 33-51 (MLP), and shape stays at 97.8 or more in r1 and 100 in r2 (linear). B-nonlinear and Balanced Gaussian reach chance in both heads and improve on Exp51PCA by the prespecified rule.
2. **Unique heads: PCA does not remove shape.** The 99.5 % rule keeps 90-115 of 128 components. In u1 the linear reading falls by 6-9 points but the MLP reading by only 1-3. In u2 no change reaches 5 points.
3. **Balanced combined (B), the variant of interest:**
   - **Shared heads improve:** r2 reaches chance; r1 falls from 47.6 / 61.6 to 12.6 / 21.1 and misses "near chance" by 1.1 points on the MLP.
   - **u2 is not compromised:** shape 18.4 / 37.5 -> 16.0 / 33.8, texture 58.0 / 65.1 -> 57.8 / 62.7. It stays "reduced"; PCA adds no interpretable gain.
   - **u1 is not solved:** shape stays readable (68.7 with the MLP). PCA costs 2.2 points of linear deformation (76.8 -> 74.6), within the 3-point limit for PCA alone, and nothing with the MLP (79.6 -> 79.9). Against the common start (80.2), the total loss is 5.6 points, so the verdict is "wanted factor lost"; it was already 3.4 before PCA.
4. **No variant is selective in all four heads.** u1 fails in all four.

## Correction to the balanced kernel report

In the [balanced kernel report](EXP51BAL_report_balanced_gaussian_and_polynomial_kernel_strongly_reduces_shape_in_u2_and_keeps_texture_but_not_in_u1_or_shared_heads.md), the headline for u2 of Balanced B was shape 18.3 / 19.4 over the whole head. The same head, rotated to PCA coordinates, gives **18.4 / 37.5**. The rotation loses nothing; the probes standardise each coordinate, which probably makes the information easier for the MLP to find in PCA coordinates. That report already gave 37.1 as the strongest reading and based its verdict on it, so the verdict "reduced" holds, but **about 37 %, not 19 %, is the figure to quote**. The same applies to u1 of Balanced B (62.0 as saved, 72.1 in PCA coordinates) and to u2 of Balanced Gaussian (47.8 and 68.9). The informal comparison with Exp49 CLUB in that report (19.4 against 40.4 in u2) is withdrawn: the CLUB model was never probed in PCA coordinates.

## Each head, before and after PCA

### r1: deformation unwanted, shape wanted

| variant | stage | components | variance kept (%) | deformation (unwanted) | shape (wanted) | strongest leakage | verdict |
|---|---|---|---|---|---|---|---|
| B-linear | before | 128 | 100 | 45.0 / 57.6 [52.0 / 62.5] | 98.0 / 95.8 [96.5 / 96.0] | 45.0 / 57.6 [52.0 / 62.5] | reference |
| B-linear | after | **14** | 99.53 | 12.5 / 18.5 [12.5 / 22.5] | 97.8 / 97.9 [96.5 / 96.0] | 12.5 / 23.4 [13.0 / 23.5] | partial |
| B-nonlinear | before | 128 | 100 | 48.8 / 57.1 [50.5 / 62.0] | 97.8 / 97.6 [97.5 / 97.5] | 48.8 / 58.2 [50.5 / 65.5] | reference |
| B-nonlinear | after | **12** | 99.76 | 11.1 / 11.6 [11.5 / 11.0] | 98.1 / 97.7 [97.5 / 97.5] | 11.1 / 11.8 [12.0 / 13.0] | at chance |
| Balanced Gaussian (A) | before | 128 | 100 | 49.6 / 62.1 [49.0 / 62.0] | 97.8 / 96.2 [97.0 / 96.5] | 49.6 / 62.1 [49.0 / 62.0] | reference |
| Balanced Gaussian (A) | after | **12** | 99.68 | 10.1 / 11.3 [10.0 / 12.0] | 98.0 / 96.7 [97.5 / 96.0] | 10.1 / 11.3 [10.0 / 12.0] | at chance |
| Balanced combined (B) | before | 128 | 100 | 47.6 / 61.6 [54.5 / 66.5] | 97.9 / 97.5 [97.0 / 97.0] | 47.6 / 61.6 [54.5 / 66.5] | reference |
| Balanced combined (B) | after | **13** | 99.60 | 12.2 / 21.1 [14.0 / 19.5] | 98.1 / 97.9 [98.0 / 96.5] | 12.6 / 21.1 [15.0 / 19.5] | partial |

### r2: texture unwanted, shape wanted

| variant | stage | components | variance kept (%) | texture (unwanted) | shape (wanted) | strongest leakage | verdict |
|---|---|---|---|---|---|---|---|
| B-linear | before | 128 | 100 | 45.2 / 48.6 [40.0 / 42.5] | 100.0 / 99.8 [100.0 / 99.5] | 47.0 / 48.6 [40.0 / 42.5] | reference |
| B-linear | after | **14** | 99.72 | 10.3 / 15.8 [12.0 / 16.5] | 100.0 / 99.9 [100.0 / 100.0] | 10.9 / 15.8 [14.0 / 16.5] | near chance |
| B-nonlinear | before | 128 | 100 | 45.1 / 48.2 [45.5 / 44.0] | 100.0 / 99.9 [100.0 / 100.0] | 45.1 / 48.2 [45.5 / 45.0] | reference |
| B-nonlinear | after | **12** | 99.75 | 10.4 / 10.5 [10.5 / 11.5] | 100.0 / 100.0 [100.0 / 100.0] | 10.4 / 10.5 [11.0 / 11.5] | at chance |
| Balanced Gaussian (A) | before | 128 | 100 | 46.8 / 49.8 [42.5 / 42.5] | 100.0 / 99.1 [100.0 / 99.0] | 46.8 / 49.8 [42.5 / 42.5] | reference |
| Balanced Gaussian (A) | after | **12** | 99.67 | 10.5 / 10.2 [10.0 / 9.5] | 100.0 / 100.0 [100.0 / 100.0] | 10.5 / 10.2 [10.0 / 10.5] | at chance |
| Balanced combined (B) | before | 128 | 100 | 46.9 / 48.0 [43.0 / 46.0] | 100.0 / 99.9 [100.0 / 100.0] | 46.9 / 48.8 [43.0 / 46.0] | reference |
| Balanced combined (B) | after | **13** | 99.65 | 10.1 / 10.4 [11.0 / 11.0] | 100.0 / 100.0 [100.0 / 100.0] | 10.1 / 11.2 [11.0 / 11.0] | at chance |

### u1: shape unwanted, deformation wanted

| variant | stage | components | variance kept (%) | shape (unwanted) | deformation (wanted) | strongest leakage | verdict |
|---|---|---|---|---|---|---|---|
| B-linear | before | 128 | 100 | 54.2 / 74.5 [49.0 / 74.0] | 80.2 / 81.8 [83.0 / 81.5] | 54.2 / 78.3 [49.0 / 75.5] | start |
| B-linear | after | **95** | 99.50 | 46.2 / 73.2 [44.5 / 70.5] | 79.0 / 81.7 [85.0 / 87.0] | 46.2 / 77.2 [44.5 / 75.0] | no sufficient reduction |
| B-nonlinear | before | 128 | 100 | 61.3 / 77.5 [57.5 / 75.0] | 79.5 / 81.2 [81.5 / 83.5] | 61.3 / 77.5 [57.5 / 79.0] | no sufficient reduction |
| B-nonlinear | after | **90** | 99.51 | 54.2 / 76.5 [54.5 / 73.5] | 78.5 / 81.7 [82.0 / 85.0] | 54.2 / 76.5 [54.5 / 75.0] | no sufficient reduction |
| Balanced Gaussian (A) | before | 128 | 100 | 44.6 / 74.4 [43.0 / 70.5] | 78.8 / 80.6 [81.5 / 80.5] | 44.6 / 74.4 [44.5 / 71.5] | no sufficient reduction |
| Balanced Gaussian (A) | after | **94** | 99.52 | 38.0 / 71.0 [42.5 / 78.0] | 77.3 / 80.7 [81.5 / 82.0] | 38.0 / 72.0 [42.5 / 78.0] | no sufficient reduction |
| Balanced combined (B) | before | 128 | 100 | 47.5 / 72.1 [43.0 / 67.5] | 76.8 / 79.6 [78.0 / 79.5] | 47.5 / 72.1 [43.0 / 67.5] | no sufficient reduction, wanted factor lost |
| Balanced combined (B) | after | **92** | 99.53 | 38.4 / 68.7 [40.0 / 70.0] | 74.6 / 79.9 [78.0 / 82.5] | 38.6 / 69.4 [41.0 / 70.0] | no sufficient reduction, wanted factor lost |

### u2: shape unwanted, texture wanted

| variant | stage | components | variance kept (%) | shape (unwanted) | texture (wanted) | strongest leakage | verdict |
|---|---|---|---|---|---|---|---|
| B-linear | before | 128 | 100 | 22.0 / 87.4 [18.5 / 88.0] | 59.9 / 63.1 [62.0 / 64.0] | 22.0 / 87.4 [18.5 / 88.0] | start |
| B-linear | after | **112** | 99.51 | 20.3 / 86.2 [19.5 / 83.5] | 59.2 / 63.5 [60.5 / 67.0] | 20.3 / 87.9 [19.5 / 86.5] | no sufficient reduction |
| B-nonlinear | before | 128 | 100 | 23.0 / 82.4 [20.0 / 83.5] | 60.3 / 63.5 [58.5 / 60.5] | 23.0 / 83.0 [21.0 / 83.5] | no sufficient reduction |
| B-nonlinear | after | **115** | 99.54 | 19.5 / 84.2 [19.0 / 84.0] | 58.3 / 63.8 [59.5 / 65.0] | 19.5 / 85.4 [19.0 / 86.5] | no sufficient reduction |
| Balanced Gaussian (A) | before | 128 | 100 | 19.3 / 68.9 [17.0 / 70.0] | 58.1 / 63.0 [58.0 / 62.0] | 19.3 / 68.9 [17.0 / 70.0] | reduced |
| Balanced Gaussian (A) | after | **113** | 99.50 | 17.7 / 66.2 [16.5 / 67.5] | 55.9 / 64.8 [58.5 / 60.5] | 17.7 / 67.2 [16.5 / 67.5] | reduced, wanted factor lost |
| Balanced combined (B) | before | 128 | 100 | 18.4 / 37.5 [15.5 / 30.5] | 58.0 / 65.1 [55.5 / 58.0] | 18.4 / 38.2 [16.0 / 35.0] | reduced |
| Balanced combined (B) | after | **106** | 99.51 | 16.0 / 33.8 [11.0 / 27.5] | 57.8 / 62.7 [56.5 / 58.5] | 16.0 / 33.8 [11.0 / 27.5] | reduced |

## Unique heads in their original coordinates, for reference

| variant | shape <- u1 | deformation <- u1 | shape <- u2 | texture <- u2 |
|---|---|---|---|---|
| B-linear | 52.6 / 75.1 [50.0 / 75.5] | 80.1 / 83.7 [83.0 / 89.0] | 21.8 / 87.6 [19.0 / 89.0] | 60.4 / 64.7 [60.5 / 67.0] |
| B-nonlinear | 62.0 / 75.0 [56.5 / 76.0] | 80.5 / 84.3 [83.5 / 89.0] | 22.6 / 80.9 [20.0 / 80.0] | 59.4 / 65.5 [58.0 / 65.0] |
| Balanced Gaussian (A) | 43.9 / 69.3 [43.0 / 68.5] | 79.1 / 81.3 [83.0 / 85.0] | 18.1 / 47.8 [15.5 / 39.5] | 57.0 / 66.0 [58.5 / 61.0] |
| Balanced combined (B) | 45.6 / 62.0 [44.5 / 59.5] | 77.9 / 81.7 [82.0 / 89.5] | 18.3 / 19.4 [15.5 / 12.5] | 59.1 / 66.3 [55.0 / 64.5] |

## Effect of PCA (after minus before, strongest leakage; wanted factor), points

| variant | r1 | r2 | u1 | u2 |
|---|---|---|---|---|
| B-linear | -32.6 / -34.2; -0.1 / +2.1 | -36.1 / -32.8; +0.0 / +0.1 | -8.0 / -1.1; -1.2 / -0.1 | -1.7 / +0.5; -0.7 / +0.4 |
| B-nonlinear | -37.7 / -46.4; +0.3 / +0.1 | -34.7 / -37.7; +0.0 / +0.1 | -7.0 / -1.0; -1.0 / +0.4 | -3.5 / +2.4; -2.0 / +0.3 |
| Balanced Gaussian (A) | -39.4 / -50.8; +0.2 / +0.5 | -36.3 / -39.6; +0.0 / +0.9 | -6.5 / -2.4; -1.5 / +0.1 | -1.5 / -1.7; -2.2 / +1.8 |
| Balanced combined (B) | -35.0 / -40.5; +0.2 / +0.5 | -36.8 / -37.6; +0.0 / +0.1 | -8.9 / -2.8; -2.2 / +0.3 | -2.3 / -4.4; -0.3 / -2.5 |

The prespecified rule "PCA helps a head" (5 points for one probe) is met in u1 for all variants through the linear probe only. Since the MLP reading barely changes, this is not removal.

## Reading

- **Why the shared heads and not the unique ones:** the within-group penalty concentrates r1 and r2 into about 12-14 strong directions that carry shape, and leaves the unique factors in tiny ones, which PCA discards. In u1 and u2 variance is spread over most directions, and shape is read from the strong ones, which PCA keeps.
- **Shared and unique heads favour different variants:** the cleanest shared heads come from B-nonlinear and Balanced Gaussian, the cleanest u2 from Balanced B. In r1, Balanced B differs from the pass limit by 1.1 points on one seed, so this difference should not be over-read.
- **Fresh critics** move little with PCA: for Balanced B, AUC(u2, r1) 0.611 -> 0.580 and AUC(u1, r2) 0.821 -> 0.832.
- **PCA acts on the output of the heads.** The frozen encoders still contain all factors.

## Limits

One seed, centroid only, frozen encoders. MLP readings can move by several points for the same function (a repeated evaluation of the same projected r2 gave 15.8 and 12.5), hence the 5-point limit. The threshold was not lowered for the unique heads: choosing it from these probes would use the labels.

## Status

Stop for discussion. No new objective is introduced, and steer_exp50 is unchanged.
