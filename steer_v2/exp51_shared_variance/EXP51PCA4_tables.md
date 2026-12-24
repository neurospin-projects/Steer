# EXP51 adaptive PCA on the four heads: tables, seed 42

Linear / MLP, held-out 3,000 [test 200], %. Linear = primary. Chance: shape 6.7, deformation and texture 10. Nothing is trained.

- **before:** all 128 components, in PCA coordinates (the same function as the source model; standardised probes then treat before and after alike). **as saved:** original coordinates.
- **after:** adaptive PCA (common basis for r1 and r2; own basis for u1 and for u2).

## Components

| source | r1, r2: k | variance kept r1 / r2 (%) | u1: k | kept (%) | u2: k | kept (%) | k for 90 / 95 / 99 / 99.9 %: shared; u1; u2 |
|---|---|---|---|---|---|---|---|
| B-linear strong (Exp51PCA) | **14** | 99.53 / 99.72 | **95** | 99.50 | **112** | 99.51 | 8 / 9 / 12 / 32; 34 / 48 / 83 / 115; 66 / 80 / 105 / 123 |
| B-nonlinear, Gaussian weight 5 | **12** | 99.76 / 99.75 | **90** | 99.51 | **115** | 99.54 | 9 / 10 / 11 / 15; 33 / 46 / 78 / 112; 71 / 84 / 108 / 124 |
| balanced A: Gaussian | **12** | 99.68 / 99.67 | **94** | 99.52 | **113** | 99.50 | 8 / 9 / 11 / 18; 36 / 50 / 82 / 114; 66 / 80 / 106 / 124 |
| balanced B: Gaussian + polynomial | **13** | 99.60 / 99.65 | **92** | 99.53 | **106** | 99.51 | 9 / 10 / 12 / 19; 32 / 46 / 80 / 112; 51 / 65 / 96 / 120 |

## Shared heads

| source | stage | shape <- r1 | deformation <- r1 | shape <- r2 | texture <- r2 |
|---|---|---|---|---|---|
| B-linear strong (Exp51PCA) | as saved | 98.2 / 98.2 [96.5 / 96.5] | 44.1 / 29.0 [51.5 / 26.0] | 100.0 / 100.0 [100.0 / 100.0] | 38.7 / 26.9 [35.5 / 24.0] |
| B-linear strong (Exp51PCA) | before | 98.0 / 95.8 [96.5 / 96.0] | 45.0 / 57.6 [52.0 / 62.5] | 100.0 / 99.8 [100.0 / 99.5] | 45.2 / 48.6 [40.0 / 42.5] |
| B-linear strong (Exp51PCA) | **after** | 97.8 / 97.9 [96.5 / 96.0] | 12.5 / 18.5 [12.5 / 22.5] | 100.0 / 99.9 [100.0 / 100.0] | 10.3 / 15.8 [12.0 / 16.5] |
| B-nonlinear, Gaussian weight 5 | as saved | 98.4 / 98.2 [98.0 / 97.5] | 35.4 / 13.9 [32.0 / 16.5] | 100.0 / 100.0 [100.0 / 100.0] | 39.3 / 11.1 [41.0 / 7.5] |
| B-nonlinear, Gaussian weight 5 | before | 97.8 / 97.6 [97.5 / 97.5] | 48.8 / 57.1 [50.5 / 62.0] | 100.0 / 99.9 [100.0 / 100.0] | 45.1 / 48.2 [45.5 / 44.0] |
| B-nonlinear, Gaussian weight 5 | **after** | 98.1 / 97.7 [97.5 / 97.5] | 11.1 / 11.6 [11.5 / 11.0] | 100.0 / 100.0 [100.0 / 100.0] | 10.4 / 10.5 [10.5 / 11.5] |
| balanced A: Gaussian | as saved | 98.2 / 98.2 [98.0 / 97.0] | 39.2 / 22.2 [40.5 / 24.0] | 100.0 / 100.0 [100.0 / 100.0] | 40.4 / 12.8 [38.0 / 11.5] |
| balanced A: Gaussian | before | 97.8 / 96.2 [97.0 / 96.5] | 49.6 / 62.1 [49.0 / 62.0] | 100.0 / 99.1 [100.0 / 99.0] | 46.8 / 49.8 [42.5 / 42.5] |
| balanced A: Gaussian | **after** | 98.0 / 96.7 [97.5 / 96.0] | 10.1 / 11.3 [10.0 / 12.0] | 100.0 / 100.0 [100.0 / 100.0] | 10.5 / 10.2 [10.0 / 9.5] |
| balanced B: Gaussian + polynomial | as saved | 98.2 / 98.0 [98.0 / 97.0] | 40.0 / 21.4 [39.0 / 21.5] | 100.0 / 100.0 [100.0 / 100.0] | 40.5 / 15.8 [36.5 / 14.0] |
| balanced B: Gaussian + polynomial | before | 97.9 / 97.5 [97.0 / 97.0] | 47.6 / 61.6 [54.5 / 66.5] | 100.0 / 99.9 [100.0 / 100.0] | 46.9 / 48.0 [43.0 / 46.0] |
| balanced B: Gaussian + polynomial | **after** | 98.1 / 97.9 [98.0 / 96.5] | 12.2 / 21.1 [14.0 / 19.5] | 100.0 / 100.0 [100.0 / 100.0] | 10.1 / 10.4 [11.0 / 11.0] |

## Unique heads

| source | stage | shape <- u1 | deformation <- u1 | shape <- u2 | texture <- u2 |
|---|---|---|---|---|---|
| B-linear strong (Exp51PCA) | as saved | 52.6 / 75.1 [50.0 / 75.5] | 80.1 / 83.7 [83.0 / 89.0] | 21.8 / 87.6 [19.0 / 89.0] | 60.4 / 64.7 [60.5 / 67.0] |
| B-linear strong (Exp51PCA) | before | 54.2 / 74.5 [49.0 / 74.0] | 80.2 / 81.8 [83.0 / 81.5] | 22.0 / 87.4 [18.5 / 88.0] | 59.9 / 63.1 [62.0 / 64.0] |
| B-linear strong (Exp51PCA) | **after** | 46.2 / 73.2 [44.5 / 70.5] | 79.0 / 81.7 [85.0 / 87.0] | 20.3 / 86.2 [19.5 / 83.5] | 59.2 / 63.5 [60.5 / 67.0] |
| B-nonlinear, Gaussian weight 5 | as saved | 62.0 / 75.0 [56.5 / 76.0] | 80.5 / 84.3 [83.5 / 89.0] | 22.6 / 80.9 [20.0 / 80.0] | 59.4 / 65.5 [58.0 / 65.0] |
| B-nonlinear, Gaussian weight 5 | before | 61.3 / 77.5 [57.5 / 75.0] | 79.5 / 81.2 [81.5 / 83.5] | 23.0 / 82.4 [20.0 / 83.5] | 60.3 / 63.5 [58.5 / 60.5] |
| B-nonlinear, Gaussian weight 5 | **after** | 54.2 / 76.5 [54.5 / 73.5] | 78.5 / 81.7 [82.0 / 85.0] | 19.5 / 84.2 [19.0 / 84.0] | 58.3 / 63.8 [59.5 / 65.0] |
| balanced A: Gaussian | as saved | 43.9 / 69.3 [43.0 / 68.5] | 79.1 / 81.3 [83.0 / 85.0] | 18.1 / 47.8 [15.5 / 39.5] | 57.0 / 66.0 [58.5 / 61.0] |
| balanced A: Gaussian | before | 44.6 / 74.4 [43.0 / 70.5] | 78.8 / 80.6 [81.5 / 80.5] | 19.3 / 68.9 [17.0 / 70.0] | 58.1 / 63.0 [58.0 / 62.0] |
| balanced A: Gaussian | **after** | 38.0 / 71.0 [42.5 / 78.0] | 77.3 / 80.7 [81.5 / 82.0] | 17.7 / 66.2 [16.5 / 67.5] | 55.9 / 64.8 [58.5 / 60.5] |
| balanced B: Gaussian + polynomial | as saved | 45.6 / 62.0 [44.5 / 59.5] | 77.9 / 81.7 [82.0 / 89.5] | 18.3 / 19.4 [15.5 / 12.5] | 59.1 / 66.3 [55.0 / 64.5] |
| balanced B: Gaussian + polynomial | before | 47.5 / 72.1 [43.0 / 67.5] | 76.8 / 79.6 [78.0 / 79.5] | 18.4 / 37.5 [15.5 / 30.5] | 58.0 / 65.1 [55.5 / 58.0] |
| balanced B: Gaussian + polynomial | **after** | 38.4 / 68.7 [40.0 / 70.0] | 74.6 / 79.9 [78.0 / 82.5] | 16.0 / 33.8 [11.0 / 27.5] | 57.8 / 62.7 [56.5 / 58.5] |

## Strongest leakage and prespecified verdicts

Strongest leakage = highest accuracy of the unwanted factor over the whole head, its directions with variance of at least 1e-4 and those below, for each probe (held-out; [test] = the same three readings on the test set).

| source | stage | head | whole head | variance >= 1e-4 | variance < 1e-4 (number) | strongest leakage | wanted factor (linear) | verdict |
|---|---|---|---|---|---|---|---|---|
| B-linear strong (Exp51PCA) | before | r1 (deformation) | 45.0 / 57.6 | 15.1 / 23.7 | 45.0 / 57.0 (113) | **45.0 / 57.6** [52.0 / 62.5] | 98.0 | reference |
| B-linear strong (Exp51PCA) | before | r2 (texture) | 45.2 / 48.6 | 10.1 / 11.3 | 47.0 / 47.9 (114) | **47.0 / 48.6** [40.0 / 42.5] | 100.0 | reference |
| B-linear strong (Exp51PCA) | before | u1 (shape) | 54.2 / 74.5 | 51.9 / 78.3 | 13.7 / 19.3 (11) | **54.2 / 78.3** [49.0 / 75.5] | 80.2 | start |
| B-linear strong (Exp51PCA) | before | u2 (shape) | 22.0 / 87.4 | 22.0 / 86.0 | - (0) | **22.0 / 87.4** [18.5 / 88.0] | 59.9 | start |
| B-linear strong (Exp51PCA) | after | r1 (deformation) | 12.5 / 18.5 | 12.1 / 23.4 | 11.9 / 12.2 (1) | **12.5 / 23.4** [13.0 / 23.5] | 97.8 | partial |
| B-linear strong (Exp51PCA) | after | r2 (texture) | 10.3 / 15.8 | 10.9 / 15.2 | 10.0 / 10.9 (1) | **10.9 / 15.8** [14.0 / 16.5] | 100.0 | near chance |
| B-linear strong (Exp51PCA) | after | u1 (shape) | 46.2 / 73.2 | 46.2 / 77.2 | - (0) | **46.2 / 77.2** [44.5 / 75.0] | 79.0 | no sufficient reduction |
| B-linear strong (Exp51PCA) | after | u2 (shape) | 20.3 / 86.2 | 20.3 / 87.9 | - (0) | **20.3 / 87.9** [19.5 / 86.5] | 59.2 | no sufficient reduction |
| B-nonlinear, Gaussian weight 5 | before | r1 (deformation) | 48.8 / 57.1 | 10.8 / 9.7 | 48.6 / 58.2 (115) | **48.8 / 58.2** [50.5 / 65.5] | 97.8 | reference |
| B-nonlinear, Gaussian weight 5 | before | r2 (texture) | 45.1 / 48.2 | 10.0 / 9.8 | 44.9 / 45.5 (115) | **45.1 / 48.2** [45.5 / 45.0] | 100.0 | reference |
| B-nonlinear, Gaussian weight 5 | before | u1 (shape) | 61.3 / 77.5 | 58.4 / 77.2 | 16.9 / 29.0 (18) | **61.3 / 77.5** [57.5 / 79.0] | 79.5 | no sufficient reduction |
| B-nonlinear, Gaussian weight 5 | before | u2 (shape) | 23.0 / 82.4 | 22.7 / 83.0 | - (0) | **23.0 / 83.0** [21.0 / 83.5] | 60.3 | no sufficient reduction |
| B-nonlinear, Gaussian weight 5 | after | r1 (deformation) | 11.1 / 11.6 | 11.1 / 11.8 | - (0) | **11.1 / 11.8** [12.0 / 13.0] | 98.1 | at chance |
| B-nonlinear, Gaussian weight 5 | after | r2 (texture) | 10.4 / 10.5 | 10.2 / 10.1 | - (0) | **10.4 / 10.5** [11.0 / 11.5] | 100.0 | at chance |
| B-nonlinear, Gaussian weight 5 | after | u1 (shape) | 54.2 / 76.5 | 53.9 / 75.3 | - (0) | **54.2 / 76.5** [54.5 / 75.0] | 78.5 | no sufficient reduction |
| B-nonlinear, Gaussian weight 5 | after | u2 (shape) | 19.5 / 84.2 | 19.5 / 85.4 | - (0) | **19.5 / 85.4** [19.0 / 86.5] | 58.3 | no sufficient reduction |
| balanced A: Gaussian | before | r1 (deformation) | 49.6 / 62.1 | 17.0 / 24.8 | 45.6 / 55.7 (113) | **49.6 / 62.1** [49.0 / 62.0] | 97.8 | reference |
| balanced A: Gaussian | before | r2 (texture) | 46.8 / 49.8 | 11.2 / 10.8 | 46.7 / 46.3 (114) | **46.8 / 49.8** [42.5 / 42.5] | 100.0 | reference |
| balanced A: Gaussian | before | u1 (shape) | 44.6 / 74.4 | 42.8 / 72.2 | 13.0 / 24.9 (14) | **44.6 / 74.4** [44.5 / 71.5] | 78.8 | no sufficient reduction |
| balanced A: Gaussian | before | u2 (shape) | 19.3 / 68.9 | 19.2 / 67.8 | - (0) | **19.3 / 68.9** [17.0 / 70.0] | 58.1 | reduced |
| balanced A: Gaussian | after | r1 (deformation) | 10.1 / 11.3 | 10.0 / 9.9 | - (0) | **10.1 / 11.3** [10.0 / 12.0] | 98.0 | at chance |
| balanced A: Gaussian | after | r2 (texture) | 10.5 / 10.2 | 10.1 / 10.2 | - (0) | **10.5 / 10.2** [10.0 / 10.5] | 100.0 | at chance |
| balanced A: Gaussian | after | u1 (shape) | 38.0 / 71.0 | 37.8 / 72.0 | - (0) | **38.0 / 72.0** [42.5 / 78.0] | 77.3 | no sufficient reduction |
| balanced A: Gaussian | after | u2 (shape) | 17.7 / 66.2 | 17.7 / 67.2 | - (0) | **17.7 / 67.2** [16.5 / 67.5] | 55.9 | reduced, wanted factor lost |
| balanced B: Gaussian + polynomial | before | r1 (deformation) | 47.6 / 61.6 | 15.9 / 20.8 | 45.6 / 57.6 (113) | **47.6 / 61.6** [54.5 / 66.5] | 97.9 | reference |
| balanced B: Gaussian + polynomial | before | r2 (texture) | 46.9 / 48.0 | 10.5 / 12.3 | 46.8 / 48.8 (114) | **46.9 / 48.8** [43.0 / 46.0] | 100.0 | reference |
| balanced B: Gaussian + polynomial | before | u1 (shape) | 47.5 / 72.1 | 44.0 / 71.0 | 14.5 / 28.3 (17) | **47.5 / 72.1** [43.0 / 67.5] | 76.8 | no sufficient reduction, wanted factor lost |
| balanced B: Gaussian + polynomial | before | u2 (shape) | 18.4 / 37.5 | 17.8 / 38.2 | 7.4 / 8.0 (3) | **18.4 / 38.2** [16.0 / 35.0] | 58.0 | reduced |
| balanced B: Gaussian + polynomial | after | r1 (deformation) | 12.2 / 21.1 | 10.6 / 10.8 | 12.6 / 12.8 (1) | **12.6 / 21.1** [15.0 / 19.5] | 98.1 | partial |
| balanced B: Gaussian + polynomial | after | r2 (texture) | 10.1 / 10.4 | 10.0 / 11.2 | - (0) | **10.1 / 11.2** [11.0 / 11.0] | 100.0 | at chance |
| balanced B: Gaussian + polynomial | after | u1 (shape) | 38.4 / 68.7 | 38.6 / 69.4 | - (0) | **38.6 / 69.4** [41.0 / 70.0] | 74.6 | no sufficient reduction, wanted factor lost |
| balanced B: Gaussian + polynomial | after | u2 (shape) | 16.0 / 33.8 | 16.0 / 32.4 | - (0) | **16.0 / 33.8** [11.0 / 27.5] | 57.8 | reduced |

## Main question: better than Exp51PCA?

Difference with the Exp51PCA model in the strongest leakage (points, linear / MLP; negative = cleaner). A difference below 5 points is not interpreted (one seed).

| source | r1 | r2 | both heads near chance, shape kept | reading |
|---|---|---|---|---|
| B-linear strong (Exp51PCA) | +0.0 / +0.0 | +0.0 / +0.0 | no | reference |
| B-nonlinear, Gaussian weight 5 | -1.4 / -11.6 | -0.5 / -5.3 | yes | improves on Exp51PCA |
| balanced A: Gaussian | -2.3 / -12.1 | -0.4 / -5.6 | yes | improves on Exp51PCA |
| balanced B: Gaussian + polynomial | +0.1 / -2.3 | -0.7 / -4.6 | no | no interpretable difference |

## Effect of PCA on each head

After minus before (points, linear / MLP): strongest leakage; wanted factor. PCA helps a head if the leakage falls by at least 5 points for one probe, rises by less than 5 for the other, and the wanted factor loses at most 3 (linear).

| source | r1 | r2 | u1 | u2 | selective in all four heads |
|---|---|---|---|---|---|
| B-linear strong (Exp51PCA) | -32.6 / -34.2; -0.1 / +2.1 **helps** | -36.1 / -32.8; +0.0 / +0.1 **helps** | -8.0 / -1.1; -1.2 / -0.1 **helps** | -1.7 / +0.5; -0.7 / +0.4 no | no |
| B-nonlinear, Gaussian weight 5 | -37.7 / -46.4; +0.3 / +0.1 **helps** | -34.7 / -37.7; +0.0 / +0.1 **helps** | -7.0 / -1.0; -1.0 / +0.4 **helps** | -3.5 / +2.4; -2.0 / +0.3 no | no |
| balanced A: Gaussian | -39.4 / -50.8; +0.2 / +0.5 **helps** | -36.3 / -39.6; +0.0 / +0.9 **helps** | -6.5 / -2.4; -1.5 / +0.1 **helps** | -1.5 / -1.7; -2.2 / +1.8 no | no |
| balanced B: Gaussian + polynomial | -35.0 / -40.5; +0.2 / +0.5 **helps** | -36.8 / -37.6; +0.0 / +0.1 **helps** | -8.9 / -2.8; -2.2 / +0.3 **helps** | -2.3 / -4.4; -0.3 / -2.5 no | no |

## Critics, retrieval, geometry (held-out)

| source | stage | AUC u1, r2 | AUC u2, r1 | matched R@1 / R@10 | same shape P@1 | effective rank r1 / r2 | mean cosine r1 / r2 |
|---|---|---|---|---|---|---|---|
| B-linear strong (Exp51PCA) | before | 0.913 | 0.806 | 0.5 / 5.3 | 98.1 | 19 / 16 | 0.10 / 0.09 |
| B-linear strong (Exp51PCA) | after | 0.897 | 0.817 | 0.5 / 5.5 | 98.1 | 10 / 11 | 0.10 / 0.09 |
| B-nonlinear, Gaussian weight 5 | before | 0.880 | 0.808 | 0.5 / 5.0 | 98.3 | 12 / 13 | 0.19 / 0.05 |
| B-nonlinear, Gaussian weight 5 | after | 0.900 | 0.781 | 0.5 / 5.1 | 98.3 | 10 / 11 | 0.19 / 0.05 |
| balanced A: Gaussian | before | 0.875 | 0.726 | 0.5 / 4.8 | 98.2 | 14 / 13 | 0.12 / 0.07 |
| balanced A: Gaussian | after | 0.848 | 0.683 | 0.5 / 4.7 | 98.2 | 10 / 11 | 0.12 / 0.07 |
| balanced B: Gaussian + polynomial | before | 0.821 | 0.611 | 0.5 / 4.8 | 98.2 | 15 / 14 | 0.20 / 0.15 |
| balanced B: Gaussian + polynomial | after | 0.832 | 0.580 | 0.5 / 4.7 | 98.2 | 11 / 11 | 0.18 / 0.13 |

Largest probe change in the encoders, which PCA does not touch: 0.00 points.

Shared heads of B-linear strong after PCA, against the published Exp51PCA evaluation: largest probe difference 0.00 points.
