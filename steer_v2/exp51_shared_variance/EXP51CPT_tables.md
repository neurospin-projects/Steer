# EXP51 compactness on the unique heads: tables, seed 42

Linear / MLP, held-out 3,000 [test 200], %. Linear = primary. Chance: shape 6.7, deformation and texture 10. Encoders, r1 and r2 are frozen.

**saved** = original coordinates; **before** = all 128 components in PCA coordinates (the same function); **after** = adaptive PCA, 99.5 %.

## Components kept

| model | r1, r2 | u1 | u2 | u1 at 90 / 95 / 99 % | u2 at 90 / 95 / 99 % |
|---|---|---|---|---|---|
| start (Exp51BAL B) | 13 | **92** | **106** | 32 / 46 / 80 | 51 / 65 / 96 |
| A: continued unchanged | 13 | **87** | **104** | 31 / 43 / 75 | 50 / 64 / 94 |
| B: + compactness | 13 | **74** | **97** | 18 / 29 / 60 | 43 / 55 / 86 |

## Unique heads

| model | stage | shape <- u1 | deformation <- u1 | shape <- u2 | texture <- u2 |
|---|---|---|---|---|---|
| start (Exp51BAL B) | saved | 45.6 / 62.0 [44.5 / 59.5] | 77.9 / 81.7 [82.0 / 89.5] | 18.3 / 19.4 [15.5 / 12.5] | 59.1 / 66.3 [55.0 / 64.5] |
| start (Exp51BAL B) | before | 47.5 / 72.1 [43.0 / 67.5] | 76.8 / 79.6 [78.0 / 79.5] | 18.4 / 37.5 [15.5 / 30.5] | 58.0 / 65.1 [55.5 / 58.0] |
| start (Exp51BAL B) | after | 38.4 / 68.7 [40.0 / 70.0] | 74.6 / 79.9 [78.0 / 82.5] | 16.0 / 33.8 [11.0 / 27.5] | 57.8 / 62.7 [56.5 / 58.5] |
| A: continued unchanged | saved | 45.2 / 53.7 [46.5 / 53.5] | 77.3 / 81.6 [82.5 / 87.0] | 16.1 / 17.3 [13.5 / 14.0] | 55.0 / 67.4 [51.0 / 64.5] |
| A: continued unchanged | before | 47.0 / 72.0 [46.0 / 71.5] | 75.7 / 78.7 [77.0 / 80.0] | 16.3 / 31.8 [14.5 / 26.0] | 57.6 / 63.0 [55.5 / 62.5] |
| A: continued unchanged | after | 36.4 / 66.6 [32.5 / 68.5] | 75.2 / 79.5 [77.0 / 83.5] | 13.6 / 27.8 [11.0 / 22.0] | 55.5 / 64.1 [55.0 / 60.0] |
| B: + compactness | saved | 45.1 / 58.4 [46.0 / 58.5] | 77.1 / 82.0 [82.5 / 88.5] | 18.2 / 19.6 [10.0 / 12.5] | 70.4 / 70.6 [72.0 / 70.0] |
| B: + compactness | before | 46.3 / 70.8 [47.5 / 69.5] | 78.1 / 79.8 [82.0 / 84.5] | 18.4 / 26.3 [11.0 / 20.0] | 69.1 / 66.3 [69.0 / 66.0] |
| B: + compactness | after | 31.6 / 65.5 [34.5 / 72.0] | 76.7 / 81.0 [80.5 / 86.0] | 12.7 / 24.4 [11.5 / 16.0] | 69.0 / 66.7 [67.5 / 66.5] |

## Shared heads

| model | stage | shape <- r1 | deformation <- r1 | shape <- r2 | texture <- r2 |
|---|---|---|---|---|---|
| start (Exp51BAL B) | saved | 98.2 / 98.0 [98.0 / 97.0] | 40.0 / 21.4 [39.0 / 21.5] | 100.0 / 100.0 [100.0 / 100.0] | 40.5 / 15.8 [36.5 / 14.0] |
| start (Exp51BAL B) | before | 97.9 / 97.5 [97.0 / 97.0] | 47.6 / 61.6 [54.5 / 66.5] | 100.0 / 99.9 [100.0 / 100.0] | 46.9 / 48.0 [43.0 / 46.0] |
| start (Exp51BAL B) | after | 98.1 / 97.9 [98.0 / 96.5] | 12.2 / 21.1 [14.0 / 19.5] | 100.0 / 100.0 [100.0 / 100.0] | 10.1 / 10.4 [11.0 / 11.0] |
| A: continued unchanged | saved | 98.2 / 98.0 [98.0 / 97.0] | 40.0 / 21.4 [39.0 / 21.5] | 100.0 / 100.0 [100.0 / 100.0] | 40.5 / 15.8 [36.5 / 14.0] |
| A: continued unchanged | before | 97.9 / 97.5 [97.0 / 97.0] | 47.6 / 61.6 [54.5 / 66.5] | 100.0 / 99.9 [100.0 / 100.0] | 46.9 / 48.0 [43.0 / 46.0] |
| A: continued unchanged | after | 98.1 / 97.9 [98.0 / 96.5] | 12.2 / 21.1 [14.0 / 19.5] | 100.0 / 100.0 [100.0 / 100.0] | 10.1 / 10.4 [11.0 / 11.0] |
| B: + compactness | saved | 98.2 / 98.0 [98.0 / 97.0] | 40.0 / 21.4 [39.0 / 21.5] | 100.0 / 100.0 [100.0 / 100.0] | 40.5 / 15.8 [36.5 / 14.0] |
| B: + compactness | before | 97.9 / 97.5 [97.0 / 97.0] | 47.6 / 61.6 [54.5 / 66.5] | 100.0 / 99.9 [100.0 / 100.0] | 46.9 / 48.0 [43.0 / 46.0] |
| B: + compactness | after | 98.1 / 97.9 [98.0 / 96.5] | 12.2 / 21.1 [14.0 / 19.5] | 100.0 / 100.0 [100.0 / 100.0] | 10.1 / 10.4 [11.0 / 11.0] |

## Strongest leakage and verdicts

Highest reading of the unwanted factor over the whole head, its directions with variance >= 1e-4 and those below.

| model | stage | head | strongest leakage | wanted factor | verdict |
|---|---|---|---|---|---|
| start (Exp51BAL B) | before | u1 | **47.5 / 72.1** [43.0 / 67.5] | 76.8 / 79.6 | start |
| start (Exp51BAL B) | before | u2 | **18.4 / 38.2** [16.0 / 35.0] | 58.0 / 65.1 | start |
| start (Exp51BAL B) | before | r1 | **47.6 / 61.6** [54.5 / 66.5] | 97.9 / 97.5 | above |
| start (Exp51BAL B) | before | r2 | **46.9 / 48.8** [43.0 / 46.0] | 100.0 / 99.9 | above |
| start (Exp51BAL B) | after | u1 | **38.6 / 69.4** [41.0 / 70.0] | 74.6 / 79.9 | no sufficient reduction |
| start (Exp51BAL B) | after | u2 | **16.0 / 33.8** [11.0 / 27.5] | 57.8 / 62.7 | no sufficient reduction |
| start (Exp51BAL B) | after | r1 | **12.6 / 21.1** [15.0 / 19.5] | 98.1 / 97.9 | above |
| start (Exp51BAL B) | after | r2 | **10.1 / 11.2** [11.0 / 11.0] | 100.0 / 100.0 | at chance |
| A: continued unchanged | before | u1 | **47.0 / 72.0** [46.0 / 71.5] | 75.7 / 78.7 | no sufficient reduction |
| A: continued unchanged | before | u2 | **16.3 / 31.8** [14.5 / 26.0] | 57.6 / 63.0 | no sufficient reduction |
| A: continued unchanged | before | r1 | **47.6 / 61.6** [54.5 / 66.5] | 97.9 / 97.5 | above |
| A: continued unchanged | before | r2 | **46.9 / 48.8** [43.0 / 46.0] | 100.0 / 99.9 | above |
| A: continued unchanged | after | u1 | **36.4 / 67.5** [35.5 / 70.5] | 75.2 / 79.5 | no sufficient reduction |
| A: continued unchanged | after | u2 | **13.8 / 27.8** [11.0 / 24.5] | 55.5 / 64.1 | reduced |
| A: continued unchanged | after | r1 | **12.6 / 21.1** [15.0 / 19.5] | 98.1 / 97.9 | above |
| A: continued unchanged | after | r2 | **10.1 / 11.2** [11.0 / 11.0] | 100.0 / 100.0 | at chance |
| B: + compactness | before | u1 | **46.3 / 70.8** [47.5 / 69.5] | 78.1 / 79.8 | no sufficient reduction |
| B: + compactness | before | u2 | **18.4 / 27.6** [11.0 / 23.0] | 69.1 / 66.3 | reduced |
| B: + compactness | before | r1 | **47.6 / 61.6** [54.5 / 66.5] | 97.9 / 97.5 | above |
| B: + compactness | before | r2 | **46.9 / 48.8** [43.0 / 46.0] | 100.0 / 99.9 | above |
| B: + compactness | after | u1 | **31.8 / 67.1** [34.5 / 72.0] | 76.7 / 81.0 | no sufficient reduction |
| B: + compactness | after | u2 | **12.9 / 24.4** [11.5 / 18.5] | 69.0 / 66.7 | reduced |
| B: + compactness | after | r1 | **12.6 / 21.1** [15.0 / 19.5] | 98.1 / 97.9 | above |
| B: + compactness | after | r2 | **10.1 / 11.2** [11.0 / 11.0] | 100.0 / 100.0 | at chance |

## Main question: is PCA effective on the unique heads?

Effective: strongest shape leakage falls by at least 10 points with the MLP from before to after, does not rise by more than 3 with the linear probe, and the wanted factor loses at most 3 (linear). Supported: effective in B, not in A, and after PCA B is at least 10 points below A (MLP) with the wanted factor at most 3 below the start.

| head | model | leakage, after - before | wanted, after - before | PCA effective |
|---|---|---|---|---|
| u1 | start (Exp51BAL B) | -8.9 / -2.8 | -2.2 / +0.3 | no |
| u1 | A: continued unchanged | -10.6 / -4.5 | -0.5 / +0.8 | no |
| u1 | B: + compactness | -14.5 / -3.8 | -1.4 / +1.2 | no |
| u2 | start (Exp51BAL B) | -2.3 / -4.4 | -0.3 / -2.5 | no |
| u2 | A: continued unchanged | -2.5 / -4.0 | -2.1 / +1.1 | no |
| u2 | B: + compactness | -5.5 / -3.2 | -0.1 / +0.4 | no |

| head | B - A after PCA: leakage (linear / MLP) | hypothesis supported | unique head clean (both probes <= 20, wanted kept) |
|---|---|---|---|
| u1 | -4.6 / -0.5 | **no** | no |
| u2 | -0.9 / -3.4 | **no** | no |

## Where the information is along the spectrum

Dominant = components holding 90 % of the variance; middle = 90 to 99.5 %; discarded = what adaptive PCA removes.

| head | model | band | components | shape | wanted factor |
|---|---|---|---|---|---|
| u1 | start (Exp51BAL B) | dominant | 32 | 18.1 / 46.3 [15.5 / 47.0] | 73.2 / 79.6 [80.5 / 84.0] |
| u1 | start (Exp51BAL B) | middle | 60 | 34.6 / 60.9 [32.0 / 60.5] | 26.8 / 53.8 [27.5 / 56.5] |
| u1 | start (Exp51BAL B) | discarded | 36 | 22.9 / 45.9 [19.0 / 44.0] | 19.2 / 43.4 [19.5 / 45.0] |
| u1 | A: continued unchanged | dominant | 31 | 18.1 / 44.1 [17.5 / 42.5] | 73.2 / 78.5 [80.0 / 85.0] |
| u1 | A: continued unchanged | middle | 56 | 31.1 / 60.7 [31.5 / 58.5] | 25.4 / 53.0 [30.5 / 58.5] |
| u1 | A: continued unchanged | discarded | 41 | 25.6 / 44.3 [26.0 / 39.5] | 19.7 / 41.7 [15.5 / 39.0] |
| u1 | B: + compactness | dominant | 18 | 15.2 / 34.6 [7.5 / 35.0] | 76.2 / 81.3 [82.5 / 86.5] |
| u1 | B: + compactness | middle | 56 | 29.1 / 63.7 [30.0 / 63.5] | 28.3 / 62.0 [28.5 / 60.0] |
| u1 | B: + compactness | discarded | 54 | 29.8 / 56.6 [24.0 / 50.0] | 20.1 / 52.6 [28.0 / 51.0] |
| u2 | start (Exp51BAL B) | dominant | 51 | 10.9 / 16.5 [8.5 / 13.0] | 52.1 / 62.3 [51.0 / 60.5] |
| u2 | start (Exp51BAL B) | middle | 55 | 13.6 / 32.0 [9.5 / 29.0] | 29.5 / 49.1 [29.5 / 47.5] |
| u2 | start (Exp51BAL B) | discarded | 22 | 12.8 / 19.6 [13.0 / 18.0] | 19.2 / 27.1 [18.5 / 26.0] |
| u2 | A: continued unchanged | dominant | 50 | 10.6 / 15.4 [7.0 / 13.0] | 49.0 / 63.3 [51.5 / 62.5] |
| u2 | A: continued unchanged | middle | 54 | 12.2 / 28.0 [9.5 / 25.0] | 28.3 / 47.1 [24.5 / 49.5] |
| u2 | A: continued unchanged | discarded | 24 | 12.7 / 18.5 [10.0 / 14.5] | 21.6 / 31.7 [22.0 / 31.5] |
| u2 | B: + compactness | dominant | 43 | 9.8 / 12.1 [7.0 / 8.5] | 68.7 / 68.1 [68.0 / 67.5] |
| u2 | B: + compactness | middle | 54 | 12.3 / 20.5 [10.5 / 19.5] | 24.0 / 49.5 [19.0 / 49.0] |
| u2 | B: + compactness | discarded | 31 | 14.1 / 19.1 [15.0 / 17.5] | 18.1 / 31.4 [18.5 / 33.0] |

## Mining (labels used only for these scores)

| head | groups | partners per image | precision | shape differs | descriptor similarity | distinct partners | lowest class precision |
|---|---|---|---|---|---|---|---|
| u1 | 15 | 5 | 74.3 | 100.0 | 0.826 | 6600 | 61.2 |
| u2 | 15 | 5 | 74.4 | 99.9 | 0.826 | 8625 | 49.7 |

## Gradients (medians over the logged updates; first 200 / last 200)

In A the compactness is monitored, not applied.

| head | model | removal / acquisition | compactness / acquisition | cos acquisition, compactness | cos removal, compactness | cos acquisition, removal | coefficients removal; compactness (last) |
|---|---|---|---|---|---|---|---|
| u1 | A: continued unchanged | +0.49 / +0.50 | +0.00 / +0.00 | +0.07 / +0.02 | +0.04 / -0.01 | -0.10 / -0.07 | 90.4; 0.000 |
| u1 | B: + compactness | +0.54 / +0.48 | +0.48 / +0.46 | -0.25 / -0.27 | -0.16 / -0.17 | -0.09 / -0.08 | 63.1; 6.039 |
| u2 | A: continued unchanged | +0.49 / +0.49 | +0.00 / +0.00 | -0.04 / -0.01 | -0.11 / -0.14 | -0.03 / -0.03 | 83.1; 0.000 |
| u2 | B: + compactness | +0.50 / +0.51 | +0.69 / +0.51 | -0.47 / -0.56 | -0.15 / +0.06 | -0.04 / -0.04 | 108.5; 1.074 |

## Training monitors (first -> last)

| head | model | compactness (random partners) | kernel penalty (random groups) | effective rank | k at 99.5 % | L_U |
|---|---|---|---|---|---|---|
| u1 | A: continued unchanged | 0.541 -> 0.539 (1.00) | 0.0125 -> 0.0117 (0.0069) | 31 -> 30 | 92 -> 87 | 5.144 -> 5.147 |
| u1 | B: + compactness | 0.541 -> 0.363 (1.00) | 0.0125 -> 0.0138 (0.0067) | 31 -> 16 | 92 -> 74 | 5.144 -> 5.377 |
| u2 | A: continued unchanged | 0.887 -> 0.890 (1.01) | 0.0087 -> 0.0085 (0.0073) | 62 -> 63 | 106 -> 104 | 0.214 -> 0.238 |
| u2 | B: + compactness | 0.887 -> 0.638 (1.00) | 0.0087 -> 0.0083 (0.0071) | 62 -> 44 | 106 -> 97 | 0.214 -> 0.355 |

## Fresh critics (held-out AUC)

| model | stage | u1, r2 | u2, r1 |
|---|---|---|---|
| start (Exp51BAL B) | before | 0.821 | 0.611 |
| start (Exp51BAL B) | after | 0.832 | 0.580 |
| A: continued unchanged | before | 0.790 | 0.611 |
| A: continued unchanged | after | 0.788 | 0.595 |
| B: + compactness | before | 0.825 | 0.611 |
| B: + compactness | after | 0.745 | 0.573 |

Largest probe change in the frozen encoders and shared heads: 0.00 points.
