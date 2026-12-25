# Exp69: unified table, 5-10 % of the labels

54E selected: preference by V1 consensus on two seeds, score on the third, four heads. A1: same rule. Baselines: their own best representation by the selection score. Differences: selected 54E minus the model, 95 % interval from paired resampling of the same test units; *better* or *worse* needs the interval and the three seeds on the same side. Preferences: R/U1/U2. Span: reproducible span. Regional *none*: the rule falls back to the centroid.

## TriFeature (accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shape | 100.0 | 79.0 | 100.0 | – | 99.1 | 90.4 | 100.0 | 98.9 | **100.0** | R | R | R | R | R (exact) | 12.9 [12.2, 13.6] | 0.96 | +0.0 [+0.0, +0.1] better | +21.0 [+20.1, +22.0] better | +0.0 [+0.0, +0.0] level | not run | +0.9 [+0.7, +1.1] better | +9.6 [+9.1, +10.2] better | +0.0 [-0.0, +0.0] level | yes | yes |
| deformation | 55.8 | 25.5 | 20.3 | – | 23.1 | 25.4 | 57.8 | 57.0 | **62.5** | 25/75/0 | 25/75/0 | U1 | 25/75/0 | 25/75/0 (neighbourhood) | 45.9 [44.9, 46.9] | 0.97 | +6.7 [+6.1, +7.3] better | +37.0 [+36.1, +38.0] better | +42.3 [+41.3, +43.2] better | not run | +39.5 [+38.5, +40.4] better | +37.1 [+36.2, +38.0] better | +4.7 [+4.2, +5.2] better | yes | yes |
| texture | 29.2 | 45.9 | 10.0 | – | 45.0 | 39.6 | 33.3 | 32.4 | **47.3** | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 (exact) | 35.6 [34.8, 36.5] | 0.94 | +18.2 [+17.5, +18.8] better | +1.4 [+0.6, +2.1] level | +37.3 [+36.5, +38.2] better | not run | +2.3 [+1.6, +2.9] level | +7.8 [+7.1, +8.5] better | +14.1 [+13.5, +14.7] better | yes | yes |

## MM-IMDb, our probe (F1, our probe)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| macro F1, mean of genres | 53.6 | 53.8 | 53.7 | 52.5 | 53.3 | 54.5 | 53.9 | 52.9 | **53.5** | 25/25/50 | 25/25/50 | 25/25/50 | 25/25/50 | 25/25/50 (exact) | 3.1 [2.6, 3.7] | 0.98 | -0.1 [-0.5, +0.4] level | -0.3 [-1.1, +0.4] level | -0.2 [-0.6, +0.3] level | +1.0 [+0.2, +1.8] better | +0.2 [-0.6, +1.0] level | -1.0 [-1.6, -0.4] worse | -0.4 [-0.7, -0.1] worse | yes | yes |

## MM-IMDb (AP)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| action | 64.3 | 62.7 | 65.5 | 61.2 | 66.2 | 64.0 | 65.0 | 64.2 | **64.5** | 75/0/25 | 75/0/25 | 25/25/50 | 50/0/50 | 50/0/50 (region) | 3.0 [2.0, 3.9] | 0.65 | +0.2 [-0.6, +0.9] level | +1.8 [+0.9, +2.8] better | -0.9 [-1.8, -0.1] worse | +3.3 [+1.5, +5.0] better | -1.7 [-2.8, -0.6] worse | +0.6 [-0.6, +1.7] level | -0.4 [-1.2, +0.3] level | yes | yes |
| adventure | 52.1 | 50.5 | 52.7 | 51.7 | 52.7 | 51.2 | 51.3 | 51.8 | **51.6** | 75/0/25 | 25/25/50 | 25/25/50 | 25/25/50 | 25/25/50 (region) | 2.2 [1.3, 3.0] | 0.74 | -0.4 [-1.4, +0.5] level | +1.1 [+0.0, +2.3] level | -1.1 [-2.1, -0.1] worse | -0.0 [-2.0, +1.7] level | -1.1 [-2.5, +0.4] level | +0.4 [-1.0, +2.0] level | +0.3 [-0.5, +1.1] level | yes | yes |
| animation | 77.3 | 74.3 | 76.5 | 72.3 | 76.2 | 72.7 | 74.4 | 74.0 | **73.9** | R | U2 | 50/0/50 | 75/0/25 | 75/0/25 (region) | 7.3 [5.5, 9.1] | 0.74 | -3.4 [-4.7, -2.1] worse | -0.3 [-1.9, +1.2] level | -2.6 [-3.9, -1.3] level | +1.7 [-0.7, +4.1] level | -2.3 [-4.0, -0.6] worse | +1.3 [-0.2, +2.9] level | -0.4 [-1.4, +0.6] level | yes | yes |
| biography | 24.1 | 28.1 | 22.7 | 25.8 | 26.1 | 24.2 | 24.0 | 21.8 | **23.6** | 50/0/50 | U2 | 50/0/50 | 25/0/75 | 25/0/75 (region) | 3.9 [2.9, 5.0] | 0.90 | -0.4 [-1.5, +0.6] level | -4.4 [-5.7, -3.0] worse | +0.9 [-0.6, +2.2] level | -2.2 [-4.4, -0.0] worse | -2.4 [-4.0, -0.8] worse | -0.5 [-2.0, +0.9] level | -0.4 [-1.2, +0.5] level | yes | yes |
| comedy | 75.9 | 75.6 | 76.4 | 76.4 | 76.3 | 75.9 | 76.0 | 75.6 | **76.3** | 25/0/75 | 25/25/50 | 50/0/50 | 50/0/50 | 50/0/50 (neighbourhood) | 4.6 [4.0, 5.2] | 0.63 | +0.4 [-0.1, +0.9] level | +0.8 [+0.1, +1.4] better | -0.0 [-0.5, +0.4] level | -0.1 [-0.9, +0.8] level | +0.0 [-0.6, +0.6] level | +0.4 [-0.2, +1.0] level | +0.3 [-0.1, +0.7] level | yes | yes |
| crime | 57.1 | 59.5 | 56.9 | 55.6 | 58.0 | 60.1 | 58.8 | 57.6 | **58.0** | 75/0/25 | 25/25/50 | 0/25/75 | 0/25/75 | 0/25/75 (region) | 3.2 [2.5, 4.0] | 0.69 | +1.0 [+0.2, +1.7] better | -1.5 [-2.6, -0.5] worse | +1.1 [+0.2, +2.1] level | +2.4 [+0.8, +4.2] better | -0.0 [-1.1, +1.1] level | -2.1 [-3.2, -1.1] worse | -0.7 [-1.3, -0.1] level | yes | yes |
| documentary | 70.3 | 73.5 | 69.2 | 68.4 | 72.6 | 69.2 | 70.9 | 68.0 | **70.0** | 50/0/50 | 50/0/50 | 25/0/75 | 50/0/50 | 50/0/50 (neighbourhood) | 6.1 [4.8, 7.6] | 0.73 | -0.4 [-1.4, +0.7] level | -3.5 [-4.9, -2.0] worse | +0.8 [-0.5, +2.2] level | +1.6 [-0.8, +3.8] level | -2.6 [-4.1, -1.0] worse | +0.8 [-0.8, +2.4] level | -1.0 [-1.9, -0.2] worse | yes | yes |
| drama | 79.5 | 79.9 | 79.9 | 77.8 | 79.7 | 80.0 | 79.8 | 79.7 | **80.0** | 25/0/75 | R | 25/25/50 | 50/0/50 | 50/0/50 (region) | 1.6 [1.3, 2.0] | 0.39 | +0.5 [+0.2, +0.8] better | +0.0 [-0.4, +0.5] level | +0.1 [-0.3, +0.5] level | +2.2 [+1.5, +2.9] better | +0.2 [-0.2, +0.7] level | -0.0 [-0.5, +0.4] level | +0.2 [-0.1, +0.5] level | yes | no |
| family | 65.9 | 63.3 | 67.5 | 64.6 | 67.5 | 66.1 | 66.2 | 66.0 | **65.8** | 25/0/75 | 25/0/75 | 75/0/25 | 75/0/25 | 50/0/50 (region) | 4.9 [3.4, 6.5] | 0.89 | -0.2 [-1.1, +0.7] level | +2.5 [+1.2, +3.8] better | -1.7 [-2.7, -0.7] level | +1.2 [-0.6, +2.9] level | -1.7 [-3.0, -0.4] worse | -0.4 [-1.8, +0.8] level | -0.4 [-1.3, +0.4] level | yes | yes |
| fantasy | 42.5 | 40.6 | 43.0 | 38.2 | 43.4 | 41.9 | 42.3 | 41.5 | **42.4** | 0/50/50 | 25/25/50 | 0/50/50 | 25/25/50 | 25/25/50 (neighbourhood) | 2.1 [1.1, 3.1] | 0.57 | -0.1 [-1.2, +1.0] level | +1.8 [+0.4, +3.3] better | -0.6 [-1.8, +0.7] level | +4.2 [+2.2, +6.4] better | -1.0 [-2.7, +0.9] level | +0.5 [-0.9, +2.2] level | +0.1 [-0.7, +0.8] level | yes | yes |
| history | 30.4 | 32.8 | 29.7 | 30.3 | 32.2 | 32.1 | 31.3 | 28.9 | **28.7** | centroid | 0/25/75 | 0/25/75 | 25/0/75 | 25/25/50 (region) | 1.3 [0.3, 2.3] | 0.36 | -1.6 [-2.7, -0.5] worse | -4.1 [-6.0, -2.2] worse | -1.0 [-2.4, +0.4] level | -1.5 [-4.1, +1.1] level | -3.5 [-5.3, -1.6] worse | -3.4 [-4.9, -1.6] worse | -2.5 [-3.6, -1.6] worse | yes | no |
| horror | 76.2 | 73.8 | 76.3 | 75.0 | 75.9 | 75.6 | 76.4 | 75.7 | **76.4** | 25/0/75 | 25/25/50 | 50/0/50 | 25/25/50 | 50/0/50 (neighbourhood) | 4.6 [3.4, 5.8] | 0.70 | +0.2 [-0.5, +1.0] level | +2.6 [+1.5, +3.6] better | +0.1 [-0.7, +1.0] level | +1.4 [-0.1, +2.9] level | +0.5 [-0.6, +1.6] level | +0.8 [-0.4, +2.0] level | -0.0 [-0.7, +0.7] level | yes | yes |
| music | 38.7 | 37.3 | 40.4 | 40.0 | 33.9 | 38.2 | 36.4 | 35.7 | **37.7** | 0/25/75 | U2 | U2 | 0/25/75 | 25/25/50 (neighbourhood) | 7.2 [5.4, 8.8] | 0.84 | -1.0 [-2.5, +0.7] level | +0.4 [-1.7, +2.4] level | -2.7 [-4.8, -0.6] level | -2.4 [-5.8, +1.2] level | +3.8 [+1.4, +6.2] better | -0.5 [-2.8, +1.7] level | +1.2 [-0.2, +2.5] level | yes | yes |
| musical | 26.0 | 23.3 | 27.1 | 19.9 | 25.4 | 25.8 | 25.7 | 25.6 | **25.5** | 75/0/25 | 50/0/50 | 0/50/50 | 75/0/25 | 75/0/25 (region) | -0.3 [-1.3, 0.7] | 0.33 | -0.5 [-2.0, +1.0] level | +2.2 [+0.0, +4.2] better | -1.7 [-3.2, -0.0] worse | +5.5 [+2.5, +8.5] better | +0.0 [-2.2, +2.4] level | -0.3 [-2.3, +1.9] level | -0.2 [-1.3, +0.8] level | no | no |
| mystery | 28.1 | 30.2 | 28.5 | 27.2 | 26.3 | 30.5 | 29.0 | 28.8 | **29.3** | 0/50/50 | centroid | 25/0/75 | 50/0/50 | 25/25/50 (region) | 2.3 [1.5, 3.1] | 0.28 | +1.2 [+0.2, +2.1] better | -0.9 [-2.1, +0.2] level | +0.8 [-0.4, +1.9] level | +2.1 [+0.2, +4.0] better | +3.0 [+1.7, +4.3] better | -1.2 [-2.5, -0.0] worse | +0.3 [-0.4, +1.0] level | yes | no |
| romance | 54.0 | 53.8 | 54.6 | 53.3 | 53.8 | 55.0 | 53.9 | 53.6 | **55.1** | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 (exact) | 3.1 [2.4, 3.8] | 0.69 | +1.1 [+0.5, +1.7] better | +1.3 [+0.5, +2.1] better | +0.5 [-0.2, +1.2] level | +1.8 [+0.4, +3.1] better | +1.3 [+0.4, +2.3] better | +0.1 [-0.8, +1.0] level | +1.2 [+0.6, +1.8] better | yes | yes |
| sci-fi | 67.0 | 65.4 | 67.7 | 61.4 | 65.5 | 64.9 | 67.4 | 66.4 | **66.4** | 25/25/50 | 0/25/75 | 0/25/75 | 0/25/75 | 0/25/75 (neighbourhood) | 3.0 [2.0, 3.9] | 0.80 | -0.6 [-1.5, +0.2] level | +0.9 [-0.2, +2.1] level | -1.3 [-2.5, -0.2] level | +4.9 [+3.0, +6.8] better | +0.8 [-0.7, +2.3] level | +1.5 [+0.2, +2.8] better | -1.0 [-1.8, -0.3] worse | yes | yes |
| thriller | 61.1 | 62.0 | 62.3 | 59.1 | 62.0 | 62.7 | 62.3 | 61.9 | **61.8** | 75/0/25 | 75/0/25 | 25/25/50 | 25/25/50 | 25/25/50 (region) | 3.4 [2.6, 4.2] | 0.86 | +0.7 [+0.0, +1.4] better | -0.2 [-1.2, +0.7] level | -0.5 [-1.2, +0.4] level | +2.7 [+1.3, +4.1] better | -0.2 [-1.2, +0.8] level | -0.8 [-1.8, +0.2] level | -0.5 [-1.1, +0.1] level | yes | yes |
| war | 61.2 | 62.8 | 60.0 | 56.8 | 58.6 | 60.1 | 60.8 | 58.6 | **60.4** | U2 | 0/25/75 | 50/0/50 | 0/25/75 | 0/25/75 (region) | 4.8 [3.4, 6.1] | 0.80 | -0.8 [-1.9, +0.4] level | -2.4 [-4.0, -0.9] worse | +0.4 [-0.8, +1.8] level | +3.6 [+0.7, +6.5] better | +1.8 [-0.2, +3.8] level | +0.3 [-1.3, +2.0] level | -0.4 [-1.2, +0.4] level | yes | yes |
| mean over genres | 55.4 | 55.2 | 55.6 | 53.4 | 55.4 | 55.3 | 55.3 | 54.5 | **55.1** | 25/25/50 | 50/0/50 | 50/0/50 | 50/0/50 | 25/25/50 (neighbourhood) | 3.9 [3.3, 4.5] | 0.97 | -0.2 [-0.7, +0.3] level | -0.1 [-1.3, +0.8] level | -0.5 [-0.9, -0.0] worse | +1.7 [+0.7, +2.6] better | -0.3 [-1.1, +0.6] level | -0.2 [-0.7, +0.3] level | -0.2 [-0.6, +0.1] level | yes | yes |

## MOSEI multitask, own pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 68.6 | 68.9 | – | 68.8 | 67.7 | 65.8 | 67.3 | 67.6 | **65.7** | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 (neighbourhood) | -0.9 [-1.5, -0.2] | 0.41 | -2.9 [-3.9, -1.9] worse | -3.2 [-4.3, -2.2] worse | not run | -3.2 [-4.3, -1.9] worse | -2.1 [-3.2, -0.9] worse | -0.1 [-1.1, +0.9] level | -1.6 [-2.4, -0.9] worse | no | inconclusive |
| happy | 66.1 | 66.6 | – | 66.3 | 65.2 | 64.1 | 63.9 | 63.7 | **63.5** | 0/25/75 | U2 | 25/50/25 | 25/25/50 | 25/25/50 (region) | -0.4 [-1.1, 0.2] | -0.24 | -2.6 [-3.4, -1.8] worse | -3.1 [-4.0, -2.2] worse | not run | -2.7 [-3.8, -1.7] worse | -1.7 [-2.6, -0.7] worse | -0.5 [-1.4, +0.4] level | -0.4 [-1.0, +0.1] level | no | no |
| sad | 60.9 | 60.6 | – | 59.7 | 60.6 | 59.6 | 58.6 | 58.9 | **57.8** | 75/0/25 | 75/25/0 | 75/25/0 | 75/0/25 | 75/0/25 (neighbourhood) | -0.8 [-1.5, 0.0] | 0.40 | -3.1 [-4.1, -2.1] worse | -2.8 [-3.9, -1.6] worse | not run | -1.9 [-3.1, -0.6] worse | -2.8 [-3.9, -1.7] worse | -1.8 [-2.9, -0.8] worse | -0.8 [-1.5, -0.0] worse | no | inconclusive |
| anger | 59.2 | 57.6 | – | 56.6 | 58.4 | 58.8 | 57.5 | 56.9 | **57.3** | 50/0/50 | 50/0/50 | 75/0/25 | 75/0/25 | 75/0/25 (neighbourhood) | -0.4 [-1.6, 0.7] | 0.46 | -1.9 [-3.2, -0.6] worse | -0.3 [-1.7, +1.2] level | not run | +0.8 [-0.6, +2.2] level | -1.1 [-2.2, +0.0] level | -1.5 [-2.7, -0.3] worse | -0.1 [-1.0, +0.7] level | no | inconclusive |
| surprise | 57.8 | 57.5 | – | 55.7 | 57.1 | 56.3 | 56.0 | 56.3 | **56.9** | 0/50/50 | 75/25/0 | 25/0/75 | 0/25/75 | 0/25/75 (region) | 0.6 [0.1, 1.2] | 0.05 | -1.0 [-1.6, -0.2] worse | -0.7 [-1.5, +0.2] level | not run | +1.2 [+0.2, +2.2] better | -0.2 [-1.2, +0.8] level | +0.6 [-0.6, +1.8] level | +0.9 [+0.3, +1.6] better | inconclusive | no |
| disgust | 69.1 | 69.1 | – | 66.7 | 67.4 | 66.8 | 66.4 | 66.9 | **66.4** | R | 75/0/25 | 50/0/50 | 75/0/25 | 50/0/50 (region) | 1.1 [0.4, 1.8] | 0.43 | -2.7 [-3.9, -1.6] worse | -2.8 [-4.1, -1.5] worse | not run | -0.3 [-1.9, +1.0] level | -1.0 [-2.2, +0.1] level | -0.4 [-1.7, +0.7] level | -0.0 [-0.6, +0.5] level | inconclusive | no |
| fear | 55.1 | 55.9 | – | 54.2 | 55.2 | 53.3 | 53.5 | 53.9 | **53.4** | U1 | 50/25/25 | 0/25/75 | 0/25/75 | 25/25/50 (region) | -0.5 [-1.4, 0.4] | -0.15 | -1.7 [-2.5, -0.7] worse | -2.5 [-3.7, -1.3] worse | not run | -0.8 [-2.2, +0.6] level | -1.8 [-3.3, -0.6] worse | +0.1 [-1.3, +1.5] level | -0.1 [-0.8, +0.7] level | no | no |

## MOSEI non-neutral sentiment, own pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| non-neutral sentiment | 72.1 | 74.6 | – | 74.8 | 72.3 | 70.0 | 72.2 | 72.6 | **72.3** | 75/25/0 | 75/0/25 | 50/0/50 | 50/25/25 | 50/25/25 (region) | 1.9 [1.2, 2.6] | 0.59 | +0.3 [-0.4, +1.0] level | -2.3 [-3.2, -1.1] worse | not run | -2.5 [-3.6, -1.2] worse | +0.0 [-0.9, +1.0] level | +2.4 [+1.2, +3.6] better | +0.1 [-0.5, +0.7] level | yes | yes |

## UR-FUNNY, own pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 61.2 | 60.8 | – | 59.4 | 61.0 | 60.9 | 60.8 | 61.0 | **61.1** | R | 25/0/75 | R | 0/75/25 | R (region) | -0.4 [-1.0, 0.1] | 0.19 | -0.1 [-0.7, +0.6] level | +0.3 [-0.4, +1.0] level | not run | +1.7 [+0.3, +3.0] better | +0.1 [-1.0, +1.2] level | +0.2 [-0.8, +1.2] level | +0.3 [-0.2, +0.8] level | no | no |

## MOSEI multitask, FactorCL pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 65.6 | 64.8 | – | 68.9 | 63.4 | – | 63.3 | 62.2 | **62.7** | 75/25/0 | 75/0/25 | R | 75/25/0 | 75/25/0 (neighbourhood) | 0.3 [-0.4, 0.9] | 0.36 | -2.9 [-3.7, -2.1] worse | -2.0 [-2.9, -1.2] worse | not run | -6.2 [-7.4, -4.9] worse | -0.7 [-1.4, +0.0] level | not run | -0.6 [-1.2, +0.1] level | inconclusive | inconclusive |
| happy | 64.6 | 64.1 | – | 66.3 | 61.9 | – | 62.8 | 61.9 | **61.9** | 75/25/0 | 25/25/50 | 75/25/0 | 25/25/50 | 50/0/50 (region) | -0.4 [-1.0, 0.2] | 0.05 | -2.6 [-3.5, -1.8] worse | -2.1 [-3.0, -1.3] worse | not run | -4.4 [-5.5, -3.2] worse | +0.0 [-0.9, +1.0] level | not run | -0.9 [-1.6, -0.3] worse | no | no |
| sad | 59.7 | 59.2 | – | 59.5 | 58.2 | – | 57.4 | 56.9 | **57.1** | 25/0/75 | 50/0/50 | 75/25/0 | R | 75/0/25 (region) | 0.3 [-0.6, 1.2] | 0.63 | -2.5 [-3.3, -1.7] worse | -2.0 [-3.0, -1.1] worse | not run | -2.3 [-3.4, -1.2] worse | -1.1 [-1.9, -0.1] worse | not run | -0.3 [-1.0, +0.5] level | inconclusive | yes |
| anger | 58.4 | 57.9 | – | 57.2 | 57.1 | – | 56.2 | 55.9 | **56.7** | 75/25/0 | R | 75/0/25 | R | 75/0/25 (neighbourhood) | 1.3 [0.3, 2.3] | 0.66 | -1.7 [-2.5, -0.8] worse | -1.2 [-2.2, -0.0] worse | not run | -0.5 [-1.8, +0.9] level | -0.4 [-1.2, +0.5] level | not run | +0.5 [-0.5, +1.4] level | yes | yes |
| surprise | 57.4 | 58.4 | – | 55.7 | 56.8 | – | 55.5 | 54.9 | **55.4** | 0/25/75 | 25/50/25 | 0/25/75 | 0/25/75 | 0/25/75 (region) | 1.3 [0.4, 2.2] | 0.14 | -2.0 [-3.1, -0.8] worse | -3.0 [-4.0, -2.0] worse | not run | -0.3 [-1.4, +0.9] level | -1.4 [-2.5, -0.3] worse | not run | -0.1 [-0.9, +0.7] level | yes | no |
| disgust | 67.4 | 66.9 | – | 67.1 | 66.1 | – | 64.6 | 63.7 | **65.8** | 75/25/0 | R | R | R | R (neighbourhood) | 1.2 [0.3, 2.1] | 0.65 | -1.6 [-2.4, -0.9] worse | -1.0 [-2.1, +0.0] level | not run | -1.3 [-2.7, +0.2] level | -0.3 [-0.9, +0.3] level | not run | +1.3 [+0.3, +2.2] better | yes | yes |
| fear | 56.5 | 56.9 | – | 54.0 | 61.5 | – | 55.1 | 55.6 | **58.7** | R | R | R | R | R (exact) | 5.3 [4.0, 6.7] | 0.79 | +2.2 [+1.1, +3.3] better | +1.8 [+0.7, +2.9] better | not run | +4.7 [+2.8, +6.7] better | -2.8 [-4.1, -1.6] worse | not run | +3.6 [+2.6, +4.8] better | yes | yes |

## MOSEI non-neutral sentiment, FactorCL pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| non-neutral sentiment | 70.8 | 71.0 | – | 74.8 | 67.7 | – | 67.4 | 66.6 | **67.8** | 75/25/0 | 75/0/25 | 50/0/50 | 75/0/25 | 75/0/25 (region) | 1.2 [0.5, 1.8] | 0.50 | -3.0 [-3.7, -2.2] worse | -3.2 [-4.3, -2.2] worse | not run | -7.0 [-8.5, -5.5] worse | +0.1 [-0.6, +0.9] level | not run | +0.4 [-0.4, +1.1] level | yes | no |

## UR-FUNNY, FactorCL pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 58.0 | 59.0 | – | 59.1 | 58.8 | – | 57.4 | 57.1 | **58.5** | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 (exact) | 0.9 [-0.0, 1.8] | 0.18 | +0.4 [-0.7, +1.4] level | -0.5 [-1.6, +0.6] level | not run | -0.7 [-2.5, +1.2] level | -0.4 [-1.7, +0.8] level | not run | +1.1 [-0.1, +2.1] level | inconclusive | inconclusive |

## MOSI, FactorCL pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 50.9 | 52.1 | – | 60.9 | 54.3 | – | 52.3 | 51.9 | **52.2** | 75/0/25 | 75/25/0 | 75/25/0 | 75/25/0 | 75/25/0 (neighbourhood) | -1.2 [-3.1, 0.6] | 0.62 | +1.3 [-0.1, +2.7] level | +0.0 [-1.5, +1.6] level | not run | -8.7 [-10.6, -6.5] worse | -2.1 [-3.8, -0.4] worse | not run | -0.1 [-1.1, +0.8] level | no | yes |

## MUsTARD, FactorCL pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 54.3 | 51.0 | – | 55.5 | 57.3 | – | 53.2 | 54.6 | **55.2** | 50/0/50 | 50/50/0 | R | 50/0/50 | 50/25/25 (region) | 1.1 [-0.7, 3.0] | 0.48 | +0.9 [-0.9, +2.7] level | +4.2 [+2.0, +6.8] better | not run | -0.3 [-4.0, +3.2] level | -2.1 [-4.3, +0.2] level | not run | +2.0 [-0.1, +4.1] level | inconclusive | no |

## MOSEI multitask, CoMM pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 68.1 | 68.3 | – | 68.9 | – | 67.6 | 66.1 | 66.8 | **67.4** | 50/0/50 | 25/0/75 | 50/25/25 | 25/25/50 | 50/0/50 (region) | 4.6 [3.8, 5.3] | 0.68 | -0.7 [-1.3, -0.0] worse | -0.9 [-1.5, -0.2] worse | not run | -1.5 [-2.4, -0.5] worse | not run | -0.2 [-1.0, +0.7] level | +1.3 [+0.7, +1.8] better | yes | yes |
| happy | 65.1 | 64.7 | – | 66.3 | – | 65.1 | 63.5 | 63.0 | **63.4** | 25/50/25 | 75/0/25 | centroid | 25/25/50 | none (disagreement) | 2.2 [1.5, 3.0] | 0.49 | -1.7 [-2.6, -0.8] worse | -1.3 [-2.0, -0.5] worse | not run | -2.9 [-4.0, -1.8] worse | not run | -1.8 [-2.9, -0.5] worse | -0.1 [-0.8, +0.7] level | yes | no |
| sad | 60.4 | 61.1 | – | 59.5 | – | 60.3 | 57.9 | 58.1 | **58.8** | R | 75/0/25 | 75/0/25 | 75/0/25 | none (disagreement) | 2.0 [1.3, 2.8] | 0.54 | -1.6 [-2.4, -0.8] worse | -2.3 [-3.2, -1.4] worse | not run | -0.7 [-1.7, +0.3] level | not run | -1.5 [-2.6, -0.4] worse | +0.8 [+0.2, +1.5] better | yes | yes |
| anger | 59.4 | 60.3 | – | 57.2 | – | 59.0 | 57.4 | 57.8 | **57.9** | centroid | U2 | 50/25/25 | U2 | U2 (region) | 1.7 [0.9, 2.5] | 0.45 | -1.5 [-2.6, -0.3] worse | -2.4 [-3.4, -1.5] worse | not run | +0.7 [-0.6, +2.0] level | not run | -1.1 [-2.4, +0.4] level | +0.5 [-0.3, +1.1] level | yes | no |
| surprise | 57.9 | 58.1 | – | 55.7 | – | 58.5 | 56.3 | 55.5 | **55.9** | 0/75/25 | 25/25/50 | 75/0/25 | 0/25/75 | 0/25/75 (region) | 1.9 [1.1, 2.7] | 0.28 | -1.9 [-2.8, -1.0] worse | -2.2 [-3.3, -1.2] worse | not run | +0.2 [-0.9, +1.3] level | not run | -2.5 [-3.5, -1.7] worse | -0.3 [-1.0, +0.4] level | yes | no |
| disgust | 67.9 | 69.0 | – | 67.1 | – | 68.9 | 65.7 | 66.9 | **67.8** | U2 | U2 | U2 | U2 | U2 (exact) | 3.1 [2.0, 4.1] | 0.78 | -0.1 [-1.1, +1.1] level | -1.2 [-2.1, -0.3] level | not run | +0.7 [-0.4, +1.7] level | not run | -1.1 [-2.3, +0.1] level | +2.1 [+1.0, +3.3] better | yes | yes |
| fear | 56.9 | 56.8 | – | 54.0 | – | 58.6 | 55.5 | 56.5 | **58.0** | R | R | R | R | R (exact) | 2.4 [1.3, 3.5] | 0.48 | +1.2 [-0.0, +2.6] level | +1.2 [-0.2, +2.6] level | not run | +4.1 [+2.2, +5.9] better | not run | -0.5 [-1.6, +0.5] level | +2.5 [+1.6, +3.5] better | yes | inconclusive |

## MOSEI non-neutral sentiment, CoMM pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| non-neutral sentiment | 73.8 | 74.2 | – | 74.8 | – | 73.0 | 72.2 | 72.0 | **72.5** | 0/75/25 | 0/25/75 | 50/0/50 | U2 | 0/75/25 (region) | 5.6 [4.8, 6.4] | 0.73 | -1.3 [-2.1, -0.7] worse | -1.7 [-2.4, -1.1] worse | not run | -2.3 [-3.3, -1.4] worse | not run | -0.6 [-1.5, +0.4] level | +0.3 [-0.3, +1.0] level | yes | yes |

## UR-FUNNY, CoMM pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 61.1 | 61.2 | – | 59.1 | – | 61.7 | 61.1 | 60.4 | **60.1** | 0/25/75 | 75/0/25 | U2 | 0/25/75 | 0/25/75 (region) | 0.5 [-0.4, 1.2] | 0.26 | -1.0 [-2.2, +0.4] level | -1.1 [-2.1, -0.1] worse | not run | +1.0 [-0.5, +2.4] level | not run | -1.6 [-2.6, -0.6] worse | -1.0 [-2.1, -0.1] level | inconclusive | no |

## MOSI, CoMM pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 51.7 | 53.4 | – | 60.9 | – | 56.6 | 53.9 | 53.9 | **53.8** | U2 | 50/0/50 | 0/50/50 | 50/25/25 | 75/0/25 (region) | 1.6 [-0.2, 3.5] | 0.01 | +2.1 [+0.7, +3.5] better | +0.4 [-1.2, +1.9] level | not run | -7.1 [-9.1, -5.0] worse | not run | -2.8 [-4.5, -1.1] worse | -0.1 [-1.2, +1.0] level | inconclusive | no |

## MUsTARD, CoMM pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 56.5 | 53.7 | – | 55.5 | – | 57.2 | 55.2 | 55.5 | **56.7** | R | 75/25/0 | 25/75/0 | 50/50/0 | 75/25/0 (region) | 0.9 [-2.1, 4.2] | -0.05 | +0.2 [-2.3, +3.1] level | +3.0 [-0.0, +6.1] level | not run | +1.2 [-3.4, +5.5] level | not run | -0.5 [-4.5, +3.2] level | +1.5 [-0.7, +3.8] level | inconclusive | no |
