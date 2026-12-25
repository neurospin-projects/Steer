# Exp69: unified table, 100 % of the labels

54E selected: preference by V1 consensus on two seeds, score on the third, four heads. A1: same rule. Baselines: their own best representation by the selection score. Differences: selected 54E minus the model, 95 % interval from paired resampling of the same test units; *better* or *worse* needs the interval and the three seeds on the same side. Preferences: R/U1/U2. Span: reproducible span. Regional *none*: the rule falls back to the centroid.

## TriFeature (accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shape | 100.0 | 98.9 | 100.0 | – | 99.7 | 99.6 | 100.0 | 100.0 | **100.0** | 25/50/25 | 25/25/50 | 25/25/50 | 25/50/25 | 50/25/25 (neighbourhood) | 5.3 [4.8, 6.0] | 0.99 | -0.0 [-0.1, +0.0] level | +1.1 [+0.9, +1.3] better | -0.0 [-0.1, +0.0] level | not run | +0.3 [+0.1, +0.4] better | +0.4 [+0.3, +0.6] better | +0.0 [-0.0, +0.0] level | yes | yes |
| deformation | 76.6 | 46.5 | 42.0 | – | 52.8 | 52.2 | 76.0 | 75.7 | **79.1** | 25/75/0 | U1 | 25/50/25 | 25/75/0 | 25/75/0 (region) | 41.9 [40.5, 43.3] | 0.91 | +2.5 [+1.6, +3.4] better | +32.6 [+31.2, +34.0] better | +37.1 [+35.7, +38.5] better | not run | +26.3 [+24.9, +27.7] better | +26.9 [+25.6, +28.1] better | +3.1 [+2.2, +4.1] better | yes | yes |
| texture | 59.4 | 70.5 | 11.4 | – | 63.5 | 65.3 | 65.4 | 59.5 | **67.8** | 25/0/75 | U2 | 0/25/75 | 25/0/75 | 25/0/75 (neighbourhood) | 39.0 [37.5, 40.5] | 0.95 | +8.3 [+7.1, +9.5] better | -2.7 [-4.0, -1.6] level | +56.4 [+55.0, +57.8] better | not run | +4.3 [+3.0, +5.4] better | +2.5 [+1.3, +3.7] level | +2.4 [+1.3, +3.4] better | yes | yes |

## MM-IMDb, released multilabel probe (F1, released probe)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weighted F1, 23 genres | 60.4 | 61.9 | 60.3 | 60.8 | 61.0 | 60.8 | 61.2 | 61.2 | **61.4** | 50/0/50 | 25/0/75 | 50/0/50 | 50/0/50 | 50/0/50 (neighbourhood) | 2.6 [2.3, 2.9] | 0.92 | +1.0 [+0.6, +1.3] better | -0.5 [-0.8, -0.1] worse | +1.1 [+0.7, +1.5] better | +0.6 [+0.1, +1.1] better | +0.4 [+0.0, +0.7] better | +0.6 [+0.2, +0.9] better | +0.2 [-0.1, +0.5] level | yes | yes |
| macro F1, 23 genres | 53.4 | 55.5 | 54.0 | 54.0 | 53.1 | 53.3 | 54.0 | 54.1 | **54.3** | 25/0/75 | 25/0/75 | 0/25/75 | 25/0/75 | 25/0/75 (neighbourhood) | 2.9 [2.3, 3.4] | 0.85 | +1.0 [+0.4, +1.5] better | -1.2 [-1.7, -0.7] worse | +0.3 [-0.3, +0.9] level | +0.3 [-0.5, +1.1] level | +1.2 [+0.6, +1.8] better | +1.1 [+0.5, +1.7] better | +0.3 [-0.2, +0.7] level | yes | yes |

## MM-IMDb (AP)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| action | 68.8 | 68.2 | 68.9 | 66.8 | 70.1 | 68.4 | 68.1 | 67.7 | **67.7** | U2 | 25/0/75 | U2 | 25/25/50 | 25/25/50 (neighbourhood) | 2.7 [1.6, 3.7] | 0.74 | -1.1 [-1.9, -0.3] worse | -0.5 [-1.4, +0.4] level | -1.2 [-2.0, -0.4] worse | +0.9 [-0.8, +2.6] level | -2.4 [-3.5, -1.4] worse | -0.6 [-1.7, +0.5] level | -0.4 [-1.1, +0.3] level | yes | yes |
| adventure | 58.2 | 59.1 | 58.7 | 58.9 | 59.2 | 58.4 | 57.3 | 58.2 | **58.3** | 75/25/0 | 50/0/50 | 0/50/50 | 25/25/50 | 25/25/50 (region) | 2.7 [1.6, 3.8] | 0.02 | +0.1 [-0.8, +1.2] level | -0.8 [-2.0, +0.4] level | -0.4 [-1.7, +0.7] level | -0.6 [-2.6, +1.5] level | -0.9 [-2.3, +0.4] level | -0.1 [-1.4, +1.3] level | +1.0 [+0.1, +1.8] better | yes | no |
| animation | 82.2 | 82.1 | 81.7 | 82.6 | 82.5 | 79.1 | 80.5 | 79.3 | **79.8** | 25/25/50 | 50/0/50 | 0/50/50 | 25/25/50 | 25/25/50 (region) | 3.3 [1.6, 5.0] | 0.75 | -2.4 [-3.8, -1.1] worse | -2.4 [-3.9, -0.9] worse | -1.9 [-3.7, -0.4] worse | -2.9 [-5.3, -0.5] worse | -2.7 [-4.5, -1.0] worse | +0.6 [-1.0, +2.3] level | -0.7 [-1.7, +0.2] level | yes | yes |
| biography | 36.9 | 41.8 | 36.2 | 37.9 | 39.5 | 35.7 | 37.2 | 35.8 | **36.2** | 0/25/75 | 25/25/50 | 25/0/75 | 25/0/75 | 25/0/75 (neighbourhood) | 5.7 [4.2, 7.3] | 0.76 | -0.7 [-2.5, +1.0] level | -5.6 [-7.8, -3.0] worse | -0.0 [-2.3, +2.1] level | -1.7 [-4.9, +1.2] level | -3.3 [-5.9, -0.7] worse | +0.5 [-2.1, +3.0] level | -1.0 [-2.3, +0.3] level | yes | yes |
| comedy | 80.2 | 80.1 | 80.0 | 80.1 | 80.3 | 79.3 | 80.0 | 79.0 | **79.5** | 50/25/25 | 0/25/75 | 75/0/25 | centroid | 50/25/25 (region) | 2.6 [2.1, 3.2] | 0.40 | -0.7 [-1.0, -0.2] worse | -0.6 [-1.1, -0.1] level | -0.5 [-0.9, +0.0] level | -0.6 [-1.4, +0.1] level | -0.8 [-1.3, -0.3] worse | +0.2 [-0.4, +0.8] level | -0.4 [-0.8, -0.1] worse | yes | no |
| crime | 63.1 | 65.2 | 62.6 | 62.7 | 64.6 | 63.6 | 64.2 | 63.4 | **63.6** | 75/0/25 | 50/0/50 | 50/0/50 | 75/0/25 | 50/0/50 (neighbourhood) | 4.3 [3.2, 5.2] | 0.83 | +0.5 [-0.3, +1.4] level | -1.6 [-2.6, -0.7] worse | +1.0 [-0.1, +2.0] level | +0.9 [-0.8, +2.6] level | -1.0 [-2.1, +0.1] level | -0.0 [-1.0, +1.0] level | -0.6 [-1.3, +0.1] level | yes | yes |
| documentary | 80.0 | 81.0 | 78.4 | 77.4 | 78.6 | 76.4 | 78.5 | 77.4 | **78.5** | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 (neighbourhood) | 4.0 [2.8, 5.2] | 0.95 | -1.5 [-2.7, -0.3] worse | -2.5 [-3.9, -1.1] worse | +0.1 [-1.4, +1.6] level | +1.1 [-1.3, +3.4] level | -0.1 [-1.7, +1.5] level | +2.1 [+0.3, +4.0] better | -0.0 [-0.9, +0.9] level | yes | yes |
| drama | 83.0 | 83.6 | 83.3 | 81.7 | 83.6 | 82.8 | 83.3 | 82.7 | **83.0** | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 (exact) | 1.5 [1.1, 1.9] | 0.57 | -0.0 [-0.4, +0.3] level | -0.6 [-1.0, -0.2] worse | -0.3 [-0.7, +0.1] level | +1.4 [+0.7, +2.1] better | -0.6 [-1.1, -0.1] worse | +0.2 [-0.3, +0.7] level | -0.3 [-0.6, -0.0] worse | yes | yes |
| family | 71.0 | 69.3 | 71.5 | 72.2 | 71.9 | 70.7 | 70.2 | 70.2 | **69.7** | U2 | 25/0/75 | U2 | 25/0/75 | 25/0/75 (neighbourhood) | 2.4 [0.9, 4.2] | 0.65 | -1.3 [-2.4, -0.3] worse | +0.3 [-0.8, +1.6] level | -1.9 [-3.1, -0.6] worse | -2.6 [-4.4, -0.8] worse | -2.2 [-3.6, -0.6] worse | -1.1 [-2.5, +0.4] level | -0.5 [-1.2, +0.2] level | yes | yes |
| fantasy | 48.1 | 49.2 | 49.1 | 46.3 | 49.3 | 48.3 | 47.7 | 46.9 | **47.1** | 0/50/50 | 0/25/75 | 75/0/25 | 0/25/75 | 25/25/50 (region) | 1.3 [0.4, 2.2] | 0.14 | -1.0 [-2.2, +0.2] level | -2.1 [-3.5, -0.6] level | -2.0 [-3.4, -0.6] worse | +0.8 [-1.8, +3.4] level | -2.2 [-3.7, -0.5] worse | -1.2 [-2.7, +0.3] level | -0.6 [-1.8, +0.4] level | yes | no |
| film-noir | 32.6 | 30.3 | 37.2 | 32.8 | 37.5 | 32.1 | 31.5 | 32.6 | **29.3** | U2 | U2 | U2 | U2 | U2 (exact) | -0.7 [-3.9, 2.7] | 0.14 | -3.3 [-6.6, +0.3] level | -1.0 [-4.3, +2.0] level | -7.9 [-12.2, -3.4] worse | -3.4 [-9.3, +2.8] level | -8.2 [-12.8, -3.4] worse | -2.8 [-6.8, +1.4] level | -2.1 [-5.9, +1.5] level | no | inconclusive |
| history | 40.4 | 42.8 | 38.0 | 40.0 | 38.7 | 40.6 | 37.1 | 37.6 | **37.2** | 50/25/25 | 0/75/25 | U2 | U2 | U2 (region) | 1.3 [-0.2, 3.1] | -0.07 | -3.3 [-5.1, -1.6] worse | -5.6 [-8.1, -3.1] worse | -0.8 [-3.2, +1.6] level | -2.8 [-6.5, +0.7] level | -1.5 [-4.0, +1.1] level | -3.5 [-6.0, -1.0] level | +0.0 [-1.8, +1.5] level | inconclusive | no |
| horror | 80.9 | 80.3 | 80.7 | 78.8 | 81.0 | 80.4 | 80.4 | 80.0 | **80.6** | 75/0/25 | 0/75/25 | 75/0/25 | 50/0/50 | none (flat) | 3.2 [2.3, 4.3] | 0.42 | -0.3 [-0.9, +0.4] level | +0.3 [-0.5, +1.2] level | -0.0 [-0.9, +0.8] level | +1.8 [+0.4, +3.1] better | -0.4 [-1.4, +0.5] level | +0.3 [-0.6, +1.2] level | +0.2 [-0.3, +0.9] level | yes | no |
| music | 54.1 | 53.0 | 53.0 | 53.0 | 51.5 | 53.7 | 50.6 | 51.3 | **51.3** | 25/50/25 | 0/50/50 | 0/50/50 | 0/50/50 | 0/50/50 (neighbourhood) | 2.7 [1.0, 4.5] | 0.52 | -2.8 [-4.2, -1.1] worse | -1.7 [-3.9, +0.6] level | -1.6 [-4.0, +0.8] level | -1.6 [-5.5, +2.0] level | -0.2 [-3.0, +2.8] level | -2.4 [-4.9, +0.2] level | +0.7 [-0.8, +2.2] level | yes | yes |
| musical | 34.5 | 32.4 | 35.3 | 31.5 | 34.2 | 31.8 | 31.5 | 32.8 | **33.0** | 25/0/75 | 0/50/50 | 25/25/50 | 0/50/50 | none (disagreement) | 1.5 [-0.0, 3.0] | 0.21 | -1.5 [-3.2, -0.0] worse | +0.6 [-2.0, +3.1] level | -2.3 [-4.2, -0.4] level | +1.5 [-1.7, +4.9] level | -1.2 [-3.9, +1.6] level | +1.2 [-1.0, +3.3] level | +1.5 [-0.2, +3.1] level | inconclusive | no |
| mystery | 37.7 | 39.6 | 37.2 | 35.2 | 35.7 | 38.2 | 37.8 | 36.9 | **37.5** | 50/0/50 | 25/0/75 | centroid | 25/0/75 | 50/0/50 (region) | 4.9 [3.3, 6.7] | 0.73 | -0.2 [-1.6, +1.3] level | -2.2 [-3.8, -0.4] worse | +0.3 [-1.6, +2.0] level | +2.3 [-0.2, +5.1] level | +1.8 [-0.4, +3.7] level | -0.7 [-2.4, +1.0] level | -0.3 [-1.4, +0.7] level | yes | yes |
| romance | 57.9 | 58.8 | 57.8 | 57.2 | 58.7 | 58.4 | 58.2 | 58.0 | **58.6** | 75/0/25 | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 (region) | 2.3 [1.6, 3.0] | 0.76 | +0.6 [-0.0, +1.3] level | -0.3 [-1.0, +0.5] level | +0.8 [-0.2, +1.6] level | +1.3 [-0.0, +2.7] level | -0.1 [-0.9, +0.8] level | +0.1 [-0.8, +1.0] level | +0.4 [-0.1, +0.9] level | yes | yes |
| sci-fi | 74.1 | 73.6 | 74.4 | 70.1 | 73.6 | 71.9 | 73.9 | 72.5 | **73.5** | 50/0/50 | 25/0/75 | 25/0/75 | 50/0/50 | 25/25/50 (neighbourhood) | 2.8 [1.7, 3.7] | 0.64 | -0.6 [-1.6, +0.3] level | -0.2 [-1.2, +0.7] level | -0.9 [-2.0, +0.2] level | +3.4 [+1.4, +5.3] better | -0.1 [-1.5, +1.1] level | +1.5 [+0.2, +2.9] level | -0.4 [-1.1, +0.3] level | yes | yes |
| short | 30.2 | 32.1 | 31.4 | 34.2 | 30.0 | 26.7 | 27.6 | 26.2 | **25.4** | U2 | 25/0/75 | centroid | U2 | U2 (region) | 2.1 [-0.9, 5.1] | 0.06 | -4.8 [-8.2, -1.4] worse | -6.7 [-9.7, -3.1] worse | -6.0 [-9.9, -2.2] worse | -8.8 [-14.5, -3.1] worse | -4.6 [-8.7, -0.8] worse | -1.3 [-4.7, +2.0] level | -2.2 [-5.2, +0.6] level | inconclusive | no |
| sport | 71.8 | 70.5 | 69.9 | 66.5 | 67.6 | 68.9 | 67.6 | 68.2 | **69.1** | 0/25/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 (region) | 3.8 [2.0, 5.8] | 0.71 | -2.7 [-4.3, -1.0] worse | -1.4 [-4.1, +1.4] level | -0.8 [-2.7, +1.0] level | +2.6 [-1.7, +7.0] level | +1.5 [-1.4, +4.3] level | +0.2 [-2.1, +2.4] level | +1.5 [+0.3, +2.6] level | yes | yes |
| thriller | 65.2 | 66.5 | 65.5 | 64.8 | 66.3 | 66.0 | 65.9 | 66.0 | **65.8** | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 (neighbourhood) | 2.7 [1.9, 3.6] | 0.85 | +0.7 [-0.0, +1.4] level | -0.7 [-1.5, +0.1] level | +0.3 [-0.6, +1.2] level | +1.0 [-0.3, +2.3] level | -0.5 [-1.5, +0.4] level | -0.2 [-1.1, +0.7] level | -0.1 [-0.7, +0.5] level | yes | yes |
| war | 69.3 | 70.0 | 68.6 | 66.9 | 67.8 | 67.9 | 67.1 | 66.7 | **66.1** | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 (exact) | 2.6 [1.1, 4.3] | 0.74 | -3.3 [-4.6, -1.8] worse | -3.9 [-5.4, -2.5] worse | -2.5 [-3.9, -0.8] level | -0.9 [-4.0, +2.2] level | -1.7 [-3.8, +0.3] level | -1.8 [-3.8, +0.3] level | -1.0 [-2.2, +0.2] level | yes | yes |
| western | 83.7 | 82.3 | 83.6 | 80.2 | 81.3 | 83.3 | 81.3 | 81.0 | **81.0** | centroid | 0/25/75 | centroid | centroid | centroid (region) | 2.2 [0.8, 3.4] | 0.63 | -2.6 [-4.0, -1.4] worse | -1.2 [-2.9, +0.4] level | -2.5 [-4.1, -1.0] worse | +0.9 [-2.3, +4.1] level | -0.3 [-2.1, +1.4] level | -2.2 [-4.2, -0.4] worse | -0.2 [-1.3, +0.8] level | yes | yes |
| mean over genres | 61.0 | 61.4 | 61.0 | 59.9 | 61.0 | 60.1 | 60.2 | 59.6 | **60.0** | U2 | 25/0/75 | 25/25/50 | 25/25/50 | 25/25/50 (region) | 3.3 [2.9, 3.7] | 0.93 | -1.1 [-1.5, -0.6] worse | -1.4 [-2.2, -0.7] worse | -1.0 [-1.6, -0.5] worse | +0.1 [-0.9, +0.9] level | -1.0 [-1.7, -0.4] worse | -0.1 [-0.6, +0.3] level | -0.2 [-0.5, +0.1] level | yes | yes |

## MOSEI multitask, own pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 70.7 | 71.2 | – | 72.0 | 69.8 | 66.7 | 69.6 | 69.6 | **69.7** | centroid | 25/25/50 | U1 | 50/25/25 | 50/25/25 (region) | 2.9 [1.7, 4.1] | 0.38 | -1.0 [-1.6, -0.3] worse | -1.4 [-2.2, -0.5] worse | not run | -2.3 [-3.5, -1.1] worse | -0.1 [-1.0, +0.9] level | +3.1 [+1.8, +4.3] better | +0.2 [-0.4, +0.8] level | yes | no |
| happy | 69.8 | 70.7 | – | 69.5 | 67.8 | 66.3 | 69.6 | 68.6 | **69.1** | U1 | 25/25/50 | 25/75/0 | 25/75/0 | 25/75/0 (region) | 2.5 [1.2, 3.7] | 0.60 | -0.7 [-1.5, +0.1] level | -1.6 [-2.4, -0.7] worse | not run | -0.3 [-1.6, +0.9] level | +1.3 [+0.1, +2.5] better | +2.8 [+1.5, +4.2] better | -0.5 [-1.2, +0.1] level | yes | yes |
| sad | 63.9 | 64.5 | – | 63.6 | 62.9 | 61.9 | 63.3 | 63.4 | **63.6** | 25/75/0 | 25/75/0 | 50/0/50 | 50/50/0 | none (flat) | 1.9 [0.8, 2.9] | -0.27 | -0.3 [-1.3, +0.8] level | -0.9 [-2.1, +0.3] level | not run | +0.1 [-1.6, +1.8] level | +0.8 [-0.5, +2.1] level | +1.8 [+0.5, +3.0] better | +0.3 [-0.7, +1.3] level | yes | no |
| anger | 64.8 | 64.8 | – | 64.6 | 63.8 | 63.4 | 63.6 | 63.0 | **64.2** | 25/75/0 | U1 | U1 | U1 | U1 (neighbourhood) | 1.2 [-0.5, 2.8] | 0.56 | -0.7 [-1.9, +0.7] level | -0.7 [-2.1, +0.7] level | not run | -0.4 [-2.4, +1.3] level | +0.4 [-0.9, +1.7] level | +0.8 [-1.1, +2.6] level | +0.6 [-0.7, +1.8] level | inconclusive | yes |
| surprise | 63.7 | 63.4 | – | 60.4 | 61.6 | 61.6 | 61.4 | 62.1 | **61.1** | R | 50/25/25 | U1 | 75/25/0 | 75/25/0 (region) | 1.5 [0.1, 2.9] | 0.18 | -2.6 [-3.8, -1.4] worse | -2.3 [-3.6, -1.0] worse | not run | +0.7 [-1.6, +3.0] level | -0.5 [-1.9, +0.9] level | -0.4 [-2.1, +1.2] level | -0.3 [-1.4, +0.9] level | inconclusive | no |
| disgust | 71.6 | 71.9 | – | 70.9 | 71.1 | 70.0 | 71.4 | 70.8 | **72.0** | 50/0/50 | 0/75/25 | 25/75/0 | U1 | U1 (region) | 5.3 [3.0, 7.7] | 0.59 | +0.4 [-0.6, +1.5] level | +0.2 [-0.6, +1.1] level | not run | +1.2 [-0.4, +2.7] level | +1.0 [-0.2, +2.2] level | +2.1 [+0.3, +4.1] better | +0.6 [-0.4, +1.7] level | yes | yes |
| fear | 61.4 | 62.0 | – | 57.6 | 59.8 | 58.7 | 62.7 | 62.0 | **62.0** | 50/25/25 | centroid | 75/25/0 | 25/25/50 | 50/50/0 (region) | 1.5 [0.2, 2.9] | -0.09 | +0.6 [-1.0, +2.2] level | +0.0 [-1.8, +2.0] level | not run | +4.4 [+1.7, +7.0] better | +2.2 [+0.5, +4.0] better | +3.3 [+1.2, +5.1] better | -0.8 [-2.1, +0.6] level | inconclusive | no |

## MOSEI non-neutral sentiment, own pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| non-neutral sentiment | 77.4 | 78.5 | – | 79.0 | 76.1 | 72.7 | 77.1 | 76.7 | **77.1** | centroid | 50/0/50 | 25/75/0 | 50/25/25 | none (disagreement) | 5.6 [3.8, 7.5] | 0.37 | -0.3 [-1.1, +0.5] level | -1.3 [-2.2, -0.5] worse | not run | -1.8 [-3.1, -0.6] worse | +1.0 [+0.1, +1.9] level | +4.4 [+2.9, +6.0] better | +0.1 [-0.6, +0.7] level | yes | no |

## UR-FUNNY, own pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 63.1 | 63.2 | – | 62.1 | 62.9 | 62.9 | 63.9 | 62.9 | **64.0** | 50/0/50 | R | 0/50/50 | 75/0/25 | 75/0/25 (region) | -0.2 [-1.4, 0.8] | -0.14 | +0.9 [-0.4, +2.2] level | +0.8 [-0.5, +2.1] level | not run | +1.9 [-0.6, +4.7] level | +1.1 [-0.5, +2.9] level | +1.0 [-0.5, +2.7] level | +0.1 [-1.0, +1.2] level | no | no |

## MOSEI multitask, FactorCL pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 67.1 | 66.5 | – | 72.0 | 65.7 | – | 66.5 | 65.2 | **65.4** | 25/50/25 | 50/50/0 | 75/25/0 | 50/50/0 | 50/50/0 (region) | -0.1 [-0.8, 0.7] | 0.05 | -1.8 [-2.8, -0.8] worse | -1.2 [-2.2, -0.1] worse | not run | -6.6 [-8.3, -4.9] worse | -0.3 [-1.1, +0.5] level | not run | -1.1 [-1.9, -0.3] level | no | no |
| happy | 67.1 | 67.3 | – | 69.4 | 65.2 | – | 67.6 | 67.0 | **66.2** | 25/25/50 | U1 | 0/75/25 | 75/25/0 | 0/75/25 (region) | 2.5 [1.6, 3.3] | 0.25 | -0.9 [-2.0, +0.3] level | -1.1 [-2.3, -0.0] level | not run | -3.2 [-4.9, -1.7] worse | +1.0 [-0.3, +2.3] level | not run | -1.4 [-2.2, -0.5] worse | yes | no |
| sad | 62.4 | 61.9 | – | 63.7 | 60.8 | – | 62.1 | 61.2 | **60.7** | centroid | 50/25/25 | 50/25/25 | 75/25/0 | 50/25/25 (neighbourhood) | -0.3 [-1.3, 0.8] | 0.35 | -1.7 [-2.8, -0.7] worse | -1.2 [-2.4, -0.1] worse | not run | -3.0 [-5.1, -1.1] worse | -0.1 [-1.4, +1.3] level | not run | -1.4 [-2.5, -0.4] worse | no | inconclusive |
| anger | 62.5 | 62.6 | – | 64.8 | 61.5 | – | 63.1 | 62.2 | **61.6** | U2 | 0/50/50 | 50/50/0 | 50/50/0 | none (disagreement) | 0.2 [-1.2, 1.5] | -0.07 | -0.9 [-2.3, +0.5] level | -0.9 [-2.5, +0.8] level | not run | -3.2 [-5.4, -0.9] worse | +0.1 [-1.5, +1.6] level | not run | -1.5 [-2.7, -0.4] worse | inconclusive | no |
| surprise | 62.0 | 62.2 | – | 60.9 | 59.5 | – | 61.3 | 60.4 | **60.5** | 75/0/25 | 0/25/75 | U1 | 75/0/25 | 75/0/25 (region) | -0.5 [-1.6, 0.8] | 0.02 | -1.5 [-2.7, -0.2] worse | -1.6 [-2.8, -0.3] worse | not run | -0.4 [-3.0, +2.2] level | +1.1 [-0.5, +2.7] level | not run | -0.8 [-1.9, +0.5] level | no | no |
| disgust | 69.7 | 70.1 | – | 71.1 | 68.3 | – | 69.2 | 68.7 | **69.3** | centroid | 25/50/25 | 25/50/25 | centroid | none (disagreement) | 0.3 [-0.5, 1.2] | 0.18 | -0.4 [-1.5, +0.7] level | -0.8 [-1.8, +0.2] level | not run | -1.8 [-3.9, +0.4] level | +1.0 [-0.1, +2.2] level | not run | +0.1 [-0.7, +0.9] level | inconclusive | inconclusive |
| fear | 61.3 | 61.4 | – | 57.6 | 63.4 | – | 62.7 | 62.9 | **62.3** | 25/25/50 | 75/25/0 | 50/0/50 | 75/0/25 | 75/0/25 (region) | 0.8 [-0.8, 2.7] | 0.20 | +1.0 [-0.4, +2.5] level | +0.9 [-0.8, +2.6] level | not run | +4.8 [+2.0, +7.7] better | -1.0 [-2.6, +0.6] level | not run | -0.4 [-1.8, +1.1] level | inconclusive | no |

## MOSEI non-neutral sentiment, FactorCL pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| non-neutral sentiment | 72.7 | 73.2 | – | 79.1 | 69.4 | – | 71.7 | 70.4 | **70.0** | R | 25/25/50 | 75/25/0 | 50/25/25 | 50/25/25 (region) | -0.1 [-0.8, 0.7] | 0.20 | -2.7 [-3.7, -1.8] worse | -3.2 [-4.4, -2.1] worse | not run | -9.1 [-11.1, -7.3] worse | +0.6 [-0.5, +1.8] level | not run | -1.6 [-2.6, -0.8] level | no | no |

## UR-FUNNY, FactorCL pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 60.2 | 60.6 | – | 61.4 | 61.2 | – | 60.2 | 60.9 | **60.5** | 75/0/25 | U2 | 25/0/75 | centroid | centroid (region) | 0.0 [-1.5, 1.6] | 0.17 | +0.3 [-1.3, +1.8] level | -0.1 [-1.6, +1.5] level | not run | -1.0 [-3.8, +2.0] level | -0.8 [-2.7, +1.2] level | not run | +0.3 [-1.1, +1.8] level | inconclusive | no |

## MOSI, FactorCL pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 56.7 | 59.1 | – | 72.0 | 66.3 | – | 57.4 | 57.0 | **56.2** | 0/50/50 | 0/75/25 | 25/75/0 | 0/75/25 | 0/75/25 (region) | -0.8 [-3.1, 1.7] | 0.15 | -0.5 [-3.3, +2.1] level | -3.0 [-6.2, -0.2] level | not run | -15.9 [-20.5, -11.2] worse | -10.2 [-13.6, -7.0] worse | not run | -1.3 [-4.1, +1.4] level | no | no |

## MUsTARD, FactorCL pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 53.4 | 53.4 | – | 64.9 | 58.7 | – | 54.2 | 52.4 | **52.2** | 25/25/50 | 25/50/25 | 75/25/0 | U2 | U2 (region) | -0.1 [-6.6, 5.9] | -0.20 | -1.2 [-7.6, +4.4] level | -1.3 [-7.5, +4.8] level | not run | -12.7 [-22.7, -5.1] worse | -6.6 [-12.8, -0.7] worse | not run | -2.1 [-8.0, +3.5] level | no | no |

## MOSEI multitask, CoMM pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 69.4 | 69.6 | – | 72.0 | – | 68.8 | 69.6 | 69.7 | **69.8** | 50/0/50 | 50/0/50 | 0/75/25 | 50/0/50 | 50/0/50 (region) | 2.2 [1.4, 3.1] | 0.44 | +0.4 [-0.5, +1.3] level | +0.2 [-0.5, +0.9] level | not run | -2.1 [-3.4, -1.0] worse | not run | +1.0 [-0.0, +2.1] level | +0.2 [-0.6, +1.0] level | yes | no |
| happy | 68.3 | 66.8 | – | 69.4 | – | 67.3 | 68.3 | 68.4 | **67.9** | 0/75/25 | 25/50/25 | 50/0/50 | 0/75/25 | 0/75/25 (region) | 2.8 [1.7, 3.8] | 0.69 | -0.3 [-1.4, +0.7] level | +1.1 [+0.2, +2.0] better | not run | -1.5 [-2.9, -0.0] worse | not run | +0.6 [-0.7, +1.8] level | -0.4 [-1.1, +0.4] level | yes | yes |
| sad | 63.1 | 63.3 | – | 63.7 | – | 61.9 | 63.0 | 63.6 | **63.6** | 50/25/25 | 25/0/75 | 0/75/25 | 25/0/75 | 25/0/75 (region) | 2.0 [0.8, 3.2] | 0.36 | +0.5 [-0.7, +1.7] level | +0.2 [-0.9, +1.3] level | not run | -0.2 [-2.1, +1.5] level | not run | +1.6 [+0.1, +3.1] better | +0.5 [-0.6, +1.6] level | yes | no |
| anger | 63.9 | 64.3 | – | 64.8 | – | 63.9 | 64.1 | 64.6 | **64.4** | 0/25/75 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 (region) | 0.2 [-0.9, 1.4] | 0.31 | +0.5 [-1.4, +2.4] level | +0.1 [-1.3, +1.5] level | not run | -0.4 [-2.2, +1.4] level | not run | +0.5 [-1.3, +2.3] level | +0.3 [-1.0, +1.4] level | inconclusive | no |
| surprise | 63.2 | 62.3 | – | 60.9 | – | 62.6 | 61.3 | 60.9 | **60.3** | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 (exact) | 1.0 [-0.6, 2.6] | 0.30 | -2.9 [-4.4, -1.3] worse | -1.9 [-3.4, -0.3] worse | not run | -0.6 [-3.1, +1.9] level | not run | -2.3 [-4.1, -0.6] worse | -1.0 [-2.4, +0.5] level | inconclusive | inconclusive |
| disgust | 70.8 | 71.2 | – | 71.1 | – | 71.3 | 70.8 | 70.5 | **71.0** | 25/0/75 | U1 | 50/25/25 | U1 | 50/25/25 (region) | 1.4 [0.5, 2.3] | -0.04 | +0.2 [-1.0, +1.5] level | -0.1 [-1.2, +0.8] level | not run | -0.0 [-1.6, +1.5] level | not run | -0.3 [-1.4, +0.9] level | +0.2 [-0.7, +1.2] level | yes | no |
| fear | 61.2 | 61.9 | – | 57.6 | – | 62.9 | 61.9 | 62.9 | **62.0** | 75/25/0 | 75/0/25 | 50/50/0 | 50/50/0 | 50/50/0 (region) | -1.0 [-2.4, 0.5] | 0.22 | +0.8 [-0.9, +2.8] level | +0.1 [-1.8, +2.0] level | not run | +4.4 [+1.2, +7.5] better | not run | -0.9 [-2.5, +0.8] level | +0.1 [-1.3, +1.4] level | no | no |

## MOSEI non-neutral sentiment, CoMM pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| non-neutral sentiment | 76.1 | 76.3 | – | 79.1 | – | 75.4 | 76.2 | 76.2 | **76.2** | U2 | 0/25/75 | 0/75/25 | 0/50/50 | 0/50/50 (region) | 3.8 [2.8, 4.9] | 0.70 | +0.1 [-0.7, +1.1] level | -0.1 [-0.9, +0.7] level | not run | -2.9 [-4.1, -1.6] worse | not run | +0.8 [-0.2, +1.9] level | +0.0 [-0.7, +0.7] level | yes | yes |

## UR-FUNNY, CoMM pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 62.8 | 62.8 | – | 61.4 | – | 63.9 | 63.3 | 63.0 | **63.0** | 0/50/50 | 0/75/25 | 0/25/75 | 0/75/25 | 0/75/25 (region) | 1.6 [-0.5, 3.5] | 0.54 | +0.2 [-1.4, +1.8] level | +0.2 [-1.3, +1.5] level | not run | +1.5 [-1.0, +4.0] level | not run | -1.0 [-2.7, +0.8] level | -0.3 [-1.9, +1.1] level | inconclusive | yes |

## MOSI, CoMM pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 58.9 | 61.6 | – | 72.0 | – | 65.5 | 62.9 | 60.9 | **61.1** | 25/50/25 | U1 | 0/75/25 | 25/75/0 | 25/75/0 (region) | 5.6 [2.7, 8.3] | 0.24 | +2.2 [+0.1, +4.1] level | -0.5 [-2.8, +1.9] level | not run | -10.9 [-15.3, -6.7] worse | not run | -4.5 [-7.8, -1.3] worse | -1.8 [-3.8, +0.3] level | yes | no |

## MUsTARD, CoMM pipeline (balanced accuracy)

| Task | P | SimCLR | CLIP-style | Frozen features | FactorCL | CoMM | A1 | 54E centroid | **54E selected** | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Span | Rank corr. | vs P | vs SimCLR | vs CLIP-style | vs frozen features | vs FactorCL | vs CoMM | vs A1 | Steering | Preference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 62.5 | 57.0 | – | 64.9 | – | 63.0 | 57.4 | 57.4 | **56.3** | 25/50/25 | 50/25/25 | 50/0/50 | 25/75/0 | none (disagreement) | 2.8 [-2.2, 7.7] | 0.09 | -6.2 [-12.5, -0.0] worse | -0.6 [-6.3, +5.3] level | not run | -8.6 [-17.7, +0.4] level | not run | -6.7 [-13.0, -0.1] level | -1.0 [-7.0, +4.6] level | inconclusive | no |
