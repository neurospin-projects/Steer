# Exp69 Q3: which preference suits which task, four heads

R, U1, U2, centroid: mean test score of the three seeds. Selected preference: V1 consensus of the three seeds. Selected score and gain: chosen on two seeds, scored on the third. Preferences are R/U1/U2 in percent; modality 1 = vision, 2 = text.

## TriFeature, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| shape | 100.0 | 94.0 | 87.1 | 98.9 | R | 100.0 | +1.1 | +1.4, +1.2, +0.6 | R | +1.0 |
| deformation | 27.8 | 62.1 | 28.9 | 57.0 | 25/75/0 | 62.5 | +5.5 | +5.1, +7.0, +4.4 | 25/75/0 | +4.8 |
| texture | 17.0 | 29.2 | 46.1 | 32.4 | 25/0/75 | 47.3 | +14.9 | +15.5, +15.4, +14.0 | 25/0/75 | +14.9 |

## TriFeature, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| shape | 100.0 | 99.8 | 99.6 | 100.0 | 75/0/25 | 100.0 | +0.0 | +0.0, +0.0, +0.0 | R | +0.0 |
| deformation | 52.7 | 58.0 | 57.5 | 57.3 | 25/0/75 | 57.8 | +0.6 | +0.8, +0.8, +0.1 | none (flat) | +0.3 |
| texture | 27.6 | 33.2 | 33.0 | 30.7 | 0/50/50 | 33.3 | +2.6 | +3.0, +3.1, +1.5 | 0/50/50 | +1.7 |

## TriFeature, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| shape | 100.0 | 98.5 | 94.6 | 100.0 | 25/50/25 | 100.0 | -0.0 | -0.1, +0.0, +0.0 | 50/25/25 | +0.0 |
| deformation | 43.8 | 79.0 | 49.4 | 75.7 | 25/75/0 | 79.1 | +3.4 | +3.4, +4.8, +2.1 | 25/75/0 | +3.4 |
| texture | 27.3 | 49.0 | 69.5 | 59.5 | 25/0/75 | 67.8 | +8.3 | +5.7, +6.8, +12.4 | 25/0/75 | +7.6 |

## TriFeature, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| shape | 100.0 | 100.0 | 100.0 | 100.0 | U2 | 100.0 | -0.0 | -0.1, +0.0, +0.0 | none (flat) | +0.0 |
| deformation | 73.9 | 76.8 | 76.1 | 76.8 | 50/50/0 | 76.0 | -0.8 | -2.1, +0.2, -0.7 | 0/50/50 | -0.4 |
| texture | 57.3 | 64.9 | 64.5 | 62.0 | 0/50/50 | 65.4 | +3.4 | +2.9, +5.1, +2.1 | none (flat) | +1.0 |

## MM-IMDb, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| action | 64.5 | 61.5 | 64.2 | 64.2 | 50/0/50 | 64.5 | +0.3 | +0.3, +0.0, +0.7 | 50/0/50 | +0.3 |
| adventure | 51.3 | 48.9 | 49.5 | 51.8 | 25/25/50 | 51.6 | -0.1 | -0.3, -0.5, +0.4 | 25/25/50 | -0.1 |
| animation | 74.2 | 66.7 | 74.9 | 74.0 | 75/0/25 | 73.9 | -0.1 | +0.5, -0.6, -0.1 | 75/0/25 | +0.1 |
| biography | 20.2 | 19.5 | 23.6 | 21.8 | 25/0/75 | 23.6 | +1.9 | +1.8, +2.5, +1.3 | 25/0/75 | +1.4 |
| comedy | 75.1 | 71.7 | 75.9 | 75.6 | 50/0/50 | 76.3 | +0.8 | +1.0, +0.8, +0.6 | 50/0/50 | +0.8 |
| crime | 55.6 | 53.8 | 57.0 | 57.6 | 0/25/75 | 58.0 | +0.4 | +0.9, +0.2, +0.2 | 0/25/75 | +0.2 |
| documentary | 64.8 | 64.1 | 68.8 | 68.0 | 50/0/50 | 70.0 | +1.9 | +1.9, +2.0, +1.9 | 50/0/50 | +2.2 |
| drama | 79.4 | 78.1 | 79.4 | 79.7 | 50/0/50 | 80.0 | +0.3 | +0.7, +0.0, +0.3 | 50/0/50 | +0.3 |
| family | 65.3 | 60.9 | 64.8 | 66.0 | 75/0/25 | 65.8 | -0.2 | +0.0, -0.4, -0.3 | 50/0/50 | -0.2 |
| fantasy | 40.9 | 40.3 | 41.7 | 41.5 | 25/25/50 | 42.4 | +0.9 | +1.2, -0.2, +1.8 | 25/25/50 | +0.9 |
| history | 27.4 | 26.9 | 29.3 | 28.9 | 25/0/75 | 28.7 | -0.2 | -0.6, -0.2, +0.2 | 25/25/50 | -0.1 |
| horror | 75.9 | 71.8 | 75.0 | 75.7 | 25/25/50 | 76.4 | +0.7 | +1.8, +0.3, +0.1 | 50/0/50 | +0.7 |
| music | 29.7 | 32.9 | 36.3 | 35.7 | 0/25/75 | 37.7 | +2.0 | +0.4, +1.7, +3.8 | 25/25/50 | +2.0 |
| musical | 25.0 | 23.9 | 26.2 | 25.6 | 75/0/25 | 25.5 | -0.2 | -0.2, -0.1, -0.1 | 75/0/25 | +0.2 |
| mystery | 26.5 | 24.9 | 27.8 | 28.8 | 50/0/50 | 29.3 | +0.5 | +1.5, -0.7, +0.5 | 25/25/50 | -0.2 |
| romance | 53.7 | 50.9 | 53.7 | 53.6 | 25/0/75 | 55.1 | +1.5 | +1.2, +1.7, +1.7 | 25/0/75 | +1.5 |
| sci-fi | 63.1 | 63.6 | 63.9 | 66.4 | 0/25/75 | 66.4 | -0.1 | -0.3, -0.1, +0.2 | 0/25/75 | -0.2 |
| thriller | 60.7 | 58.4 | 62.0 | 61.9 | 25/25/50 | 61.8 | -0.1 | -0.4, +0.3, -0.2 | 25/25/50 | -0.1 |
| war | 55.4 | 54.2 | 58.4 | 58.6 | 0/25/75 | 60.4 | +1.8 | +3.1, +1.9, +0.5 | 0/25/75 | +1.5 |

## MM-IMDb, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| action | 63.9 | 63.2 | 64.4 | 64.0 | 25/0/75 | 65.0 | +1.0 | +1.1, +1.0, +0.9 | 25/0/75 | +1.0 |
| adventure | 51.3 | 51.4 | 50.9 | 50.7 | U2 | 51.3 | +0.6 | +0.4, +0.8, +0.6 | 0/25/75 | +0.6 |
| animation | 74.2 | 73.6 | 73.8 | 74.5 | 50/0/50 | 74.4 | -0.1 | +0.1, -0.3, -0.2 | none (flat) | +0.0 |
| biography | 21.4 | 21.2 | 24.2 | 22.5 | U2 | 24.0 | +1.5 | +0.2, +3.3, +0.9 | U2 | +1.6 |
| comedy | 74.4 | 74.4 | 76.1 | 74.9 | 25/0/75 | 76.0 | +1.2 | +1.3, +1.3, +1.0 | 25/0/75 | +1.1 |
| crime | 54.8 | 54.9 | 58.8 | 56.3 | U2 | 58.8 | +2.5 | +2.2, +2.3, +3.0 | U2 | +2.5 |
| documentary | 66.6 | 66.0 | 70.9 | 68.5 | U2 | 70.9 | +2.4 | +3.8, +1.8, +1.7 | U2 | +2.4 |
| drama | 78.9 | 78.9 | 79.8 | 79.2 | U2 | 79.8 | +0.6 | +0.6, +0.4, +0.7 | U2 | +0.1 |
| family | 64.7 | 64.9 | 66.1 | 65.5 | 25/0/75 | 66.2 | +0.7 | +0.6, +0.9, +0.7 | 25/0/75 | +0.8 |
| fantasy | 40.4 | 41.1 | 42.3 | 41.7 | 25/0/75 | 42.3 | +0.7 | -0.0, +1.6, +0.4 | 25/25/50 | +0.7 |
| history | 28.5 | 28.3 | 31.3 | 28.9 | U2 | 31.3 | +2.3 | +1.0, +1.8, +4.2 | U2 | +2.3 |
| horror | 75.7 | 75.5 | 76.4 | 76.3 | U2 | 76.4 | +0.1 | +0.3, -0.3, +0.2 | U2 | +0.1 |
| music | 33.3 | 33.6 | 36.9 | 34.5 | 25/0/75 | 36.4 | +1.9 | +0.1, +3.9, +1.8 | 0/25/75 | +2.4 |
| musical | 25.8 | 25.1 | 26.2 | 25.4 | R | 25.7 | +0.3 | +1.3, -0.1, -0.3 | 25/25/50 | +0.6 |
| mystery | 27.7 | 27.4 | 29.0 | 28.4 | U2 | 29.0 | +0.6 | +0.9, -0.4, +1.2 | U2 | +0.7 |
| romance | 52.7 | 52.4 | 53.9 | 52.9 | U2 | 53.9 | +0.9 | +0.7, +1.1, +1.0 | U2 | +0.9 |
| sci-fi | 64.8 | 64.2 | 67.4 | 65.9 | U2 | 67.4 | +1.5 | +2.1, +1.3, +1.0 | U2 | +1.5 |
| thriller | 60.1 | 60.2 | 62.5 | 60.6 | 25/0/75 | 62.3 | +1.6 | +1.8, +1.5, +1.6 | 25/0/75 | +1.0 |
| war | 57.3 | 56.8 | 60.4 | 58.6 | 0/25/75 | 60.8 | +2.2 | +2.2, +3.3, +1.1 | 25/0/75 | +2.2 |

## MM-IMDb, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| action | 66.8 | 65.4 | 67.8 | 67.7 | 25/25/50 | 67.7 | +0.0 | +0.3, -0.3, -0.0 | 25/25/50 | +0.0 |
| adventure | 56.8 | 54.9 | 57.1 | 58.2 | 25/25/50 | 58.3 | +0.1 | +0.4, +0.2, -0.4 | 25/25/50 | +0.1 |
| animation | 78.2 | 76.5 | 80.1 | 79.3 | 25/25/50 | 79.8 | +0.5 | -0.2, +0.8, +0.8 | 25/25/50 | +0.4 |
| biography | 32.0 | 30.8 | 37.5 | 35.8 | 25/0/75 | 36.2 | +0.4 | +3.2, +0.3, -2.2 | 25/0/75 | +0.7 |
| comedy | 78.6 | 76.9 | 79.6 | 79.0 | centroid | 79.5 | +0.5 | +0.5, +0.3, +0.6 | 50/25/25 | +0.3 |
| crime | 61.1 | 59.5 | 63.0 | 63.4 | 75/0/25 | 63.6 | +0.2 | +0.5, -0.1, +0.0 | 50/0/50 | +0.2 |
| documentary | 74.5 | 74.0 | 78.0 | 77.4 | 25/0/75 | 78.5 | +1.1 | +0.3, +1.0, +1.9 | 25/0/75 | +1.0 |
| drama | 82.2 | 81.5 | 82.6 | 82.7 | 50/0/50 | 83.0 | +0.4 | +0.4, +0.2, +0.4 | 50/0/50 | +0.4 |
| family | 69.3 | 66.9 | 69.1 | 70.2 | 25/0/75 | 69.7 | -0.6 | +0.0, -1.0, -0.7 | 25/0/75 | -0.7 |
| fantasy | 46.1 | 45.4 | 45.8 | 46.9 | 0/25/75 | 47.1 | +0.2 | -0.3, -0.4, +1.3 | 25/25/50 | +0.4 |
| film-noir | 29.7 | 26.6 | 29.3 | 32.6 | U2 | 29.3 | -3.3 | +2.8, -3.2, -9.4 | U2 | -4.2 |
| history | 34.9 | 34.2 | 38.0 | 37.6 | U2 | 37.2 | -0.4 | -0.6, -0.2, -0.5 | U2 | -0.6 |
| horror | 79.8 | 77.5 | 79.9 | 80.0 | 50/0/50 | 80.6 | +0.7 | +1.9, -0.1, +0.3 | none (flat) | +0.4 |
| music | 49.1 | 48.2 | 50.2 | 51.3 | 0/50/50 | 51.3 | +0.1 | +0.4, +0.4, -0.6 | 0/50/50 | +0.3 |
| musical | 31.5 | 30.2 | 33.1 | 32.8 | 0/50/50 | 33.0 | +0.2 | -0.2, +1.0, -0.2 | none (disagreement) | -0.1 |
| mystery | 34.3 | 32.9 | 37.3 | 36.9 | 25/0/75 | 37.5 | +0.6 | +0.5, +0.8, +0.5 | 50/0/50 | +0.1 |
| romance | 57.5 | 55.7 | 57.8 | 58.0 | 25/0/75 | 58.6 | +0.5 | -0.2, +0.7, +1.0 | 25/0/75 | +0.7 |
| sci-fi | 70.4 | 70.0 | 71.4 | 72.5 | 50/0/50 | 73.5 | +1.0 | +1.0, +0.6, +1.4 | 25/25/50 | +1.0 |
| short | 23.3 | 23.2 | 25.4 | 26.2 | U2 | 25.4 | -0.8 | -0.3, -0.3, -1.7 | U2 | -0.7 |
| sport | 65.2 | 65.6 | 69.0 | 68.2 | 25/0/75 | 69.1 | +0.9 | +1.0, +1.4, +0.3 | 25/0/75 | +1.2 |
| thriller | 64.4 | 63.1 | 66.2 | 66.0 | 25/0/75 | 65.8 | -0.2 | -0.6, +0.3, -0.2 | 25/0/75 | -0.2 |
| war | 64.2 | 63.3 | 66.4 | 66.7 | 50/0/50 | 66.1 | -0.6 | -3.5, +0.5, +1.1 | 50/0/50 | -0.6 |
| western | 79.3 | 78.5 | 80.8 | 81.0 | centroid | 81.0 | +0.0 | +0.0, +0.0, +0.0 | centroid | +0.0 |

## MM-IMDb, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| action | 66.6 | 66.2 | 68.1 | 66.7 | U2 | 68.1 | +1.4 | +1.3, +1.5, +1.3 | U2 | +1.4 |
| adventure | 57.3 | 57.2 | 57.7 | 57.4 | 50/0/50 | 57.3 | -0.1 | -0.3, +0.6, -0.7 | 25/0/75 | +0.0 |
| animation | 79.4 | 79.3 | 80.9 | 79.7 | 25/0/75 | 80.5 | +0.8 | +1.2, +0.5, +0.6 | 0/25/75 | +0.4 |
| biography | 34.1 | 34.6 | 38.1 | 36.0 | 0/25/75 | 37.2 | +1.2 | +1.8, +0.3, +1.4 | 25/0/75 | +1.0 |
| comedy | 78.8 | 78.7 | 80.0 | 79.3 | U2 | 80.0 | +0.7 | +0.9, +0.5, +0.7 | 25/0/75 | +0.4 |
| crime | 61.1 | 60.9 | 64.3 | 62.3 | U2 | 64.2 | +1.9 | +1.4, +1.8, +2.3 | U2 | +1.9 |
| documentary | 76.1 | 75.9 | 78.8 | 77.4 | 25/0/75 | 78.5 | +1.1 | +1.2, +1.8, +0.4 | 25/0/75 | +0.6 |
| drama | 82.1 | 82.2 | 83.4 | 82.6 | 0/25/75 | 83.3 | +0.7 | +0.5, +0.8, +0.7 | 0/25/75 | +0.5 |
| family | 69.1 | 69.6 | 70.2 | 69.5 | U2 | 70.2 | +0.7 | +1.4, +0.8, -0.2 | U2 | +0.7 |
| fantasy | 45.9 | 45.7 | 46.6 | 46.7 | 0/50/50 | 47.7 | +1.0 | +0.8, +1.6, +0.6 | 0/50/50 | +0.7 |
| film-noir | 29.5 | 30.5 | 31.3 | 31.3 | 0/25/75 | 31.5 | +0.2 | +4.7, -0.7, -3.4 | U2 | +0.4 |
| history | 35.9 | 36.0 | 39.5 | 36.7 | 25/25/50 | 37.1 | +0.5 | +1.1, +0.4, +0.0 | centroid | +0.4 |
| horror | 79.5 | 79.7 | 80.2 | 80.1 | 25/25/50 | 80.4 | +0.3 | +0.5, +0.1, +0.2 | none (flat) | +0.1 |
| music | 50.3 | 50.6 | 51.2 | 51.0 | 50/50/0 | 50.6 | -0.3 | -0.2, -0.7, -0.2 | none (flat) | -0.1 |
| musical | 32.4 | 31.5 | 32.7 | 31.3 | 25/75/0 | 31.5 | +0.2 | +1.2, -0.0, -0.7 | 50/50/0 | +0.2 |
| mystery | 36.4 | 36.0 | 37.8 | 37.0 | U2 | 37.8 | +0.8 | +1.2, -0.3, +1.3 | U2 | +0.8 |
| romance | 56.8 | 56.9 | 58.3 | 57.1 | 25/0/75 | 58.2 | +1.1 | +0.2, +2.1, +0.9 | 25/0/75 | +0.8 |
| sci-fi | 71.6 | 71.4 | 73.6 | 72.5 | 0/25/75 | 73.9 | +1.4 | +1.5, +1.7, +0.8 | 0/25/75 | +1.3 |
| short | 23.2 | 24.3 | 27.1 | 27.1 | 50/0/50 | 27.6 | +0.5 | -0.5, +0.6, +1.3 | 50/0/50 | +0.3 |
| sport | 65.6 | 66.0 | 68.3 | 66.9 | 25/0/75 | 67.6 | +0.7 | +2.2, +0.4, -0.6 | none (disagreement) | +0.1 |
| thriller | 64.2 | 64.3 | 66.3 | 64.7 | 25/0/75 | 65.9 | +1.2 | +1.2, +1.3, +1.1 | 25/0/75 | +0.8 |
| war | 65.1 | 64.4 | 67.8 | 66.2 | 25/0/75 | 67.1 | +0.9 | +0.6, +0.6, +1.6 | 25/0/75 | +0.9 |
| western | 80.0 | 79.8 | 82.1 | 80.7 | 50/0/50 | 81.3 | +0.6 | +0.9, +1.3, -0.4 | 25/25/50 | +0.4 |

## MOSEI multitask, own pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 65.9 | 68.0 | 64.5 | 67.6 | 25/0/75 | 65.7 | -1.9 | -2.1, -2.2, -1.5 | 25/0/75 | -1.9 |
| happy | 61.5 | 64.6 | 61.8 | 63.7 | 25/25/50 | 63.5 | -0.2 | -0.6, +0.0, +0.1 | 25/25/50 | +0.1 |
| sad | 57.1 | 59.1 | 57.3 | 58.9 | 75/0/25 | 57.8 | -1.1 | -0.4, -1.3, -1.6 | 75/0/25 | -0.6 |
| anger | 57.4 | 57.7 | 56.4 | 56.9 | 75/0/25 | 57.3 | +0.5 | +0.5, +1.1, -0.2 | 75/0/25 | +0.1 |
| surprise | 55.9 | 56.3 | 55.8 | 56.3 | 0/25/75 | 56.9 | +0.6 | +0.9, +0.9, -0.1 | 0/25/75 | -0.2 |
| disgust | 66.1 | 67.7 | 63.8 | 66.9 | 75/0/25 | 66.4 | -0.5 | +0.3, -1.3, -0.6 | 50/0/50 | +0.0 |
| fear | 53.9 | 54.1 | 53.2 | 53.9 | 0/25/75 | 53.4 | -0.5 | -0.6, -1.1, +0.1 | 25/25/50 | -0.5 |

## MOSEI multitask, own pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 66.2 | 67.7 | 66.8 | 66.7 | 25/0/75 | 67.3 | +0.6 | +0.6, +0.7, +0.6 | none (disagreement) | +0.2 |
| happy | 62.4 | 64.3 | 62.3 | 63.4 | U1 | 63.9 | +0.6 | +0.3, +0.3, +1.0 | U1 | +0.9 |
| sad | 58.2 | 59.5 | 58.2 | 58.6 | 50/25/25 | 58.6 | -0.0 | -0.1, +0.1, -0.0 | none (disagreement) | -0.1 |
| anger | 57.4 | 57.4 | 57.0 | 57.3 | 25/75/0 | 57.5 | +0.1 | -0.0, +0.5, -0.2 | 25/75/0 | +0.1 |
| surprise | 55.5 | 56.5 | 56.1 | 56.1 | 25/75/0 | 56.0 | -0.2 | +0.4, -0.5, -0.3 | 25/75/0 | -0.2 |
| disgust | 65.8 | 67.0 | 66.8 | 66.5 | 50/0/50 | 66.4 | -0.1 | +0.0, -0.3, +0.0 | none (flat) | +0.0 |
| fear | 53.6 | 53.7 | 53.8 | 53.9 | 25/75/0 | 53.5 | -0.4 | -0.1, -0.8, -0.4 | 0/75/25 | -0.2 |

## MOSEI multitask, own pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 68.8 | 70.3 | 66.8 | 69.6 | 50/25/25 | 69.7 | +0.1 | -0.2, +0.6, +0.0 | 50/25/25 | -0.1 |
| happy | 65.4 | 69.2 | 66.4 | 68.6 | 25/75/0 | 69.1 | +0.5 | +0.7, +0.2, +0.7 | 25/75/0 | +0.4 |
| sad | 61.7 | 63.8 | 61.2 | 63.4 | 50/50/0 | 63.6 | +0.2 | +0.4, -0.1, +0.4 | none (flat) | -0.6 |
| anger | 63.0 | 64.2 | 60.5 | 63.0 | U1 | 64.2 | +1.2 | +2.3, +0.4, +0.9 | U1 | +1.2 |
| surprise | 62.3 | 63.1 | 60.3 | 62.1 | 75/25/0 | 61.1 | -0.9 | -0.7, -1.5, -0.6 | 75/25/0 | -0.4 |
| disgust | 70.0 | 71.9 | 66.8 | 70.8 | U1 | 72.0 | +1.3 | +0.4, +1.7, +1.7 | U1 | +1.3 |
| fear | 59.5 | 62.4 | 58.4 | 62.0 | 25/25/50 | 62.0 | +0.0 | +0.0, -0.3, +0.3 | 50/50/0 | +0.1 |

## MOSEI multitask, own pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 69.5 | 70.2 | 69.6 | 69.6 | 0/25/75 | 69.6 | -0.0 | -0.5, +0.4, +0.0 | 0/25/75 | +0.2 |
| happy | 68.3 | 69.7 | 67.6 | 68.8 | U1 | 69.6 | +0.8 | +1.0, +0.9, +0.5 | U1 | +0.8 |
| sad | 62.5 | 63.8 | 62.0 | 63.3 | 25/25/50 | 63.3 | +0.0 | -0.1, +0.0, +0.2 | none (flat) | +0.0 |
| anger | 64.3 | 64.3 | 62.4 | 62.9 | U1 | 63.6 | +0.8 | -1.1, +2.7, +0.7 | 25/75/0 | +0.8 |
| surprise | 61.8 | 62.4 | 61.6 | 61.8 | 25/50/25 | 61.4 | -0.4 | -1.4, -0.2, +0.2 | none (flat) | +0.0 |
| disgust | 71.0 | 71.7 | 70.2 | 70.8 | 25/75/0 | 71.4 | +0.6 | +1.2, +0.6, -0.1 | none (disagreement) | +0.4 |
| fear | 61.7 | 61.7 | 63.6 | 62.2 | 0/25/75 | 62.7 | +0.6 | +0.5, +0.1, +1.2 | none (flat) | +0.4 |

## MOSEI multitask, FactorCL pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 62.9 | 62.7 | 62.2 | 62.2 | 75/25/0 | 62.7 | +0.5 | +0.3, -0.7, +1.9 | 75/25/0 | -0.1 |
| happy | 60.8 | 62.2 | 61.7 | 61.9 | 25/25/50 | 61.9 | +0.0 | +0.0, -1.1, +1.2 | 50/0/50 | -0.1 |
| sad | 56.6 | 56.6 | 56.8 | 56.9 | R | 57.1 | +0.3 | -0.3, -0.1, +1.3 | 75/0/25 | +0.3 |
| anger | 56.7 | 56.0 | 55.6 | 55.9 | R | 56.7 | +0.8 | +0.4, +1.1, +0.9 | 75/0/25 | +0.9 |
| surprise | 54.8 | 55.5 | 55.3 | 54.9 | 0/25/75 | 55.4 | +0.5 | +2.1, -1.2, +0.5 | 0/25/75 | +0.5 |
| disgust | 65.8 | 64.8 | 64.7 | 63.7 | R | 65.8 | +2.1 | +2.3, +1.8, +2.2 | R | +2.1 |
| fear | 58.7 | 54.8 | 55.2 | 55.6 | R | 58.7 | +3.1 | +3.8, +2.8, +2.7 | R | +3.1 |

## MOSEI multitask, FactorCL pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 62.7 | 63.3 | 63.1 | 63.0 | 0/75/25 | 63.3 | +0.2 | -0.1, -0.0, +0.8 | none (flat) | +0.0 |
| happy | 61.8 | 62.8 | 62.3 | 62.4 | 25/75/0 | 62.8 | +0.4 | +0.1, +0.5, +0.6 | 25/50/25 | +0.1 |
| sad | 56.9 | 57.4 | 57.0 | 57.5 | U1 | 57.4 | -0.1 | -0.3, +0.5, -0.5 | 0/75/25 | -0.2 |
| anger | 55.7 | 55.7 | 55.8 | 55.4 | 75/25/0 | 56.2 | +0.8 | +0.8, +0.6, +0.9 | none (flat) | +0.4 |
| surprise | 53.8 | 54.6 | 56.0 | 54.8 | 25/0/75 | 55.5 | +0.7 | +0.4, +1.0, +0.7 | U2 | +0.7 |
| disgust | 63.9 | 64.1 | 64.6 | 64.2 | 25/0/75 | 64.6 | +0.4 | +0.2, +0.2, +0.6 | 25/0/75 | +0.4 |
| fear | 55.4 | 55.2 | 55.1 | 55.1 | R | 55.1 | -0.1 | +0.1, -0.0, -0.3 | none (disagreement) | +0.0 |

## MOSEI multitask, FactorCL pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 65.0 | 65.8 | 65.0 | 65.2 | 50/50/0 | 65.4 | +0.2 | +0.3, +0.7, -0.6 | 50/50/0 | +0.2 |
| happy | 64.3 | 66.9 | 66.1 | 67.0 | 75/25/0 | 66.2 | -0.8 | +0.7, -2.3, -0.6 | 0/75/25 | -0.6 |
| sad | 59.5 | 61.3 | 61.2 | 61.2 | 75/25/0 | 60.7 | -0.5 | -0.1, -1.1, -0.3 | 50/25/25 | -0.7 |
| anger | 60.9 | 62.3 | 60.8 | 62.2 | 50/50/0 | 61.6 | -0.6 | +0.6, -2.8, +0.5 | none (disagreement) | -0.7 |
| surprise | 59.4 | 61.4 | 61.3 | 60.4 | 75/0/25 | 60.5 | +0.1 | +0.0, -1.0, +1.3 | 75/0/25 | -0.3 |
| disgust | 68.3 | 68.5 | 68.2 | 68.7 | centroid | 69.3 | +0.6 | +0.9, +1.1, +0.0 | none (disagreement) | +0.3 |
| fear | 62.9 | 61.9 | 62.0 | 62.9 | 75/0/25 | 62.3 | -0.6 | -0.6, -1.1, +0.0 | 75/0/25 | -0.6 |

## MOSEI multitask, FactorCL pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 65.9 | 66.5 | 66.1 | 66.8 | 25/75/0 | 66.5 | -0.3 | -0.1, -1.1, +0.2 | none (flat) | -0.4 |
| happy | 65.9 | 67.4 | 67.2 | 67.3 | 25/75/0 | 67.6 | +0.2 | +0.6, -0.1, +0.2 | none (flat) | +0.0 |
| sad | 60.9 | 62.2 | 62.2 | 62.2 | centroid | 62.1 | -0.1 | +0.0, -0.4, +0.0 | centroid | -0.1 |
| anger | 62.3 | 63.3 | 61.7 | 62.6 | 0/75/25 | 63.1 | +0.5 | +0.5, +0.6, +0.5 | none (disagreement) | +0.3 |
| surprise | 59.1 | 61.4 | 61.2 | 60.6 | 50/0/50 | 61.3 | +0.7 | +0.0, +0.6, +1.4 | 25/25/50 | +0.7 |
| disgust | 68.2 | 69.2 | 68.9 | 69.6 | 0/75/25 | 69.2 | -0.5 | -1.0, -0.1, -0.3 | 0/75/25 | -0.5 |
| fear | 61.7 | 63.3 | 61.3 | 63.1 | U1 | 62.7 | -0.5 | -0.6, -0.1, -0.7 | none (disagreement) | -0.2 |

## MOSEI multitask, CoMM pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 63.3 | 66.4 | 67.2 | 66.8 | 25/25/50 | 67.4 | +0.6 | -0.2, +1.6, +0.5 | 50/0/50 | +0.5 |
| happy | 60.5 | 63.0 | 63.6 | 63.0 | 25/25/50 | 63.4 | +0.4 | -0.1, +0.2, +0.9 | none (disagreement) | +0.4 |
| sad | 58.1 | 58.6 | 58.4 | 58.1 | 75/0/25 | 58.8 | +0.6 | -0.2, +2.0, +0.2 | none (disagreement) | -0.1 |
| anger | 56.5 | 57.4 | 58.4 | 57.8 | U2 | 57.9 | +0.0 | -0.0, +0.0, +0.1 | U2 | +0.0 |
| surprise | 54.1 | 56.1 | 56.5 | 55.5 | 0/25/75 | 55.9 | +0.5 | +1.1, -0.1, +0.5 | 0/25/75 | +0.5 |
| disgust | 65.2 | 67.0 | 67.8 | 66.9 | U2 | 67.8 | +0.9 | +1.1, +0.9, +0.6 | U2 | +0.9 |
| fear | 58.0 | 55.5 | 56.8 | 56.5 | R | 58.0 | +1.5 | +1.5, +1.5, +1.7 | R | +1.5 |

## MOSEI multitask, CoMM pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 64.7 | 66.5 | 66.4 | 66.1 | 25/0/75 | 66.1 | +0.0 | +0.0, +0.0, +0.0 | 25/0/75 | +0.0 |
| happy | 62.1 | 63.4 | 62.9 | 63.5 | 0/25/75 | 63.5 | +0.0 | +0.4, +0.4, -0.8 | 0/25/75 | -0.0 |
| sad | 57.7 | 57.8 | 57.9 | 58.1 | 50/50/0 | 57.9 | -0.1 | -0.5, +0.3, -0.2 | none (disagreement) | -0.0 |
| anger | 57.6 | 57.5 | 57.5 | 57.3 | 75/25/0 | 57.4 | +0.1 | -0.1, +0.4, +0.0 | 75/25/0 | -0.0 |
| surprise | 54.4 | 55.6 | 55.9 | 56.2 | U2 | 56.3 | +0.0 | -0.3, +0.3, +0.1 | 0/50/50 | +0.0 |
| disgust | 65.7 | 66.8 | 67.3 | 67.1 | R | 65.7 | -1.4 | -1.7, -2.4, -0.2 | R | -1.4 |
| fear | 55.7 | 55.1 | 55.0 | 55.3 | 0/25/75 | 55.5 | +0.2 | +0.3, +1.0, -0.6 | none (disagreement) | -0.2 |

## MOSEI multitask, CoMM pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 66.9 | 69.6 | 70.0 | 69.7 | 50/0/50 | 69.8 | +0.1 | -0.2, +0.5, +0.1 | 50/0/50 | +0.1 |
| happy | 65.2 | 68.1 | 67.7 | 68.4 | 0/75/25 | 67.9 | -0.5 | -1.4, +0.5, -0.5 | 0/75/25 | -0.4 |
| sad | 61.6 | 63.3 | 62.7 | 63.6 | 25/0/75 | 63.6 | -0.0 | -0.4, +0.5, -0.1 | 25/0/75 | -0.5 |
| anger | 61.5 | 64.2 | 64.3 | 64.6 | 50/0/50 | 64.4 | -0.1 | +0.2, -0.1, -0.6 | 50/0/50 | +0.1 |
| surprise | 58.7 | 61.0 | 61.3 | 60.9 | 75/0/25 | 60.3 | -0.6 | -2.9, +0.0, +1.2 | 75/0/25 | -0.6 |
| disgust | 68.9 | 70.8 | 70.9 | 70.5 | U1 | 71.0 | +0.5 | -0.0, +1.5, +0.1 | 50/25/25 | +0.5 |
| fear | 62.3 | 61.1 | 63.0 | 62.9 | 50/50/0 | 62.0 | -0.9 | +0.3, -1.4, -1.7 | 50/50/0 | -0.5 |

## MOSEI multitask, CoMM pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 67.7 | 69.5 | 69.8 | 69.4 | U1 | 69.6 | +0.2 | +0.5, +0.2, -0.0 | U1 | +0.2 |
| happy | 66.3 | 68.4 | 68.0 | 68.1 | 0/75/25 | 68.3 | +0.3 | -0.3, +0.6, +0.4 | 0/50/50 | +0.3 |
| sad | 61.6 | 63.6 | 62.7 | 63.0 | 25/25/50 | 63.0 | +0.0 | -0.0, +0.1, -0.0 | 75/25/0 | -0.2 |
| anger | 63.6 | 65.0 | 64.1 | 64.0 | 0/25/75 | 64.1 | +0.1 | +0.9, -0.6, -0.1 | 0/25/75 | +0.3 |
| surprise | 60.5 | 61.0 | 61.8 | 61.5 | 25/75/0 | 61.3 | -0.1 | +0.8, -0.8, -0.4 | 75/0/25 | -0.1 |
| disgust | 70.1 | 71.1 | 71.7 | 71.3 | 25/75/0 | 70.8 | -0.4 | -0.8, +0.2, -0.6 | 25/75/0 | -0.2 |
| fear | 61.7 | 61.6 | 62.0 | 62.6 | R | 61.9 | -0.6 | +0.5, -0.0, -2.4 | centroid | -0.8 |

## MOSEI sentiment, own pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 65.9 | 68.0 | 64.5 | 67.6 | 25/0/75 | 65.7 | -1.9 | -2.1, -2.2, -1.5 | 25/0/75 | -1.9 |

## MOSEI sentiment, own pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 66.2 | 67.7 | 66.8 | 66.7 | 25/0/75 | 67.3 | +0.6 | +0.6, +0.7, +0.6 | none (disagreement) | +0.2 |

## MOSEI sentiment, own pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 68.8 | 70.3 | 66.8 | 69.6 | 50/25/25 | 69.7 | +0.1 | -0.2, +0.6, +0.0 | 50/25/25 | -0.1 |

## MOSEI sentiment, own pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 69.5 | 70.2 | 69.6 | 69.6 | 0/25/75 | 69.6 | -0.0 | -0.5, +0.4, +0.0 | 0/25/75 | +0.2 |

## MOSEI sentiment, FactorCL pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 62.9 | 62.7 | 62.2 | 62.2 | 75/25/0 | 62.7 | +0.5 | +0.3, -0.7, +1.9 | 75/25/0 | -0.1 |

## MOSEI sentiment, FactorCL pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 62.7 | 63.3 | 63.1 | 63.0 | 0/75/25 | 63.3 | +0.2 | -0.1, -0.0, +0.8 | none (flat) | +0.0 |

## MOSEI sentiment, FactorCL pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 65.0 | 65.8 | 65.0 | 65.2 | 50/50/0 | 65.4 | +0.2 | +0.3, +0.7, -0.6 | 50/50/0 | +0.2 |

## MOSEI sentiment, FactorCL pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 65.9 | 66.5 | 66.1 | 66.8 | 25/75/0 | 66.5 | -0.3 | -0.1, -1.1, +0.2 | none (flat) | -0.4 |

## MOSEI sentiment, CoMM pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 63.3 | 66.4 | 67.2 | 66.8 | 25/25/50 | 67.4 | +0.6 | -0.2, +1.6, +0.5 | 50/0/50 | +0.5 |

## MOSEI sentiment, CoMM pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 64.7 | 66.5 | 66.4 | 66.1 | 25/0/75 | 66.1 | +0.0 | +0.0, +0.0, +0.0 | 25/0/75 | +0.0 |

## MOSEI sentiment, CoMM pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 66.9 | 69.6 | 70.0 | 69.7 | 50/0/50 | 69.8 | +0.1 | -0.2, +0.5, +0.1 | 50/0/50 | +0.1 |

## MOSEI sentiment, CoMM pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 67.7 | 69.5 | 69.8 | 69.4 | U1 | 69.6 | +0.2 | +0.5, +0.2, -0.0 | U1 | +0.2 |

## UR-FUNNY, own pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 60.1 | 60.8 | 61.1 | 61.0 | 0/75/25 | 61.1 | +0.1 | +0.3, -0.1, +0.2 | R | +0.1 |

## UR-FUNNY, own pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 60.6 | 60.8 | 61.1 | 61.1 | 0/50/50 | 60.8 | -0.2 | -0.4, -0.4, +0.0 | none (flat) | -0.2 |

## UR-FUNNY, own pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 62.8 | 63.6 | 64.0 | 62.9 | 75/0/25 | 64.0 | +1.1 | +2.9, -0.6, +0.8 | 75/0/25 | +0.5 |

## UR-FUNNY, own pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 63.6 | 63.7 | 64.0 | 63.4 | U2 | 63.9 | +0.5 | -0.3, +1.7, +0.2 | none (disagreement) | +0.0 |

## UR-FUNNY, FactorCL pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 57.5 | 56.6 | 56.8 | 57.1 | 75/0/25 | 58.5 | +1.4 | +1.4, +1.7, +1.1 | 75/0/25 | +1.4 |

## UR-FUNNY, FactorCL pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 57.0 | 57.6 | 57.4 | 57.7 | U2 | 57.4 | -0.3 | +0.0, -0.3, -0.6 | none (flat) | -0.1 |

## UR-FUNNY, FactorCL pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 59.9 | 59.9 | 60.0 | 60.9 | centroid | 60.5 | -0.4 | +0.0, +0.3, -1.5 | centroid | -0.3 |

## UR-FUNNY, FactorCL pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 60.4 | 60.3 | 59.2 | 59.9 | 50/50/0 | 60.2 | +0.2 | -0.0, -0.1, +0.8 | none (flat) | -0.0 |

## UR-FUNNY, CoMM pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 58.9 | 59.6 | 60.1 | 60.4 | 0/25/75 | 60.1 | -0.3 | -0.2, -0.1, -0.5 | 0/25/75 | -0.4 |

## UR-FUNNY, CoMM pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 61.2 | 61.0 | 61.4 | 61.1 | U1 | 61.1 | +0.1 | -0.1, +0.5, -0.1 | 25/25/50 | +0.1 |

## UR-FUNNY, CoMM pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 61.3 | 61.7 | 63.0 | 63.0 | 0/75/25 | 63.0 | -0.1 | +1.0, -0.3, -0.9 | 0/75/25 | +0.2 |

## UR-FUNNY, CoMM pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| humor | 63.4 | 63.4 | 63.2 | 63.2 | U1 | 63.3 | +0.1 | -0.1, +0.5, +0.0 | U1 | +0.3 |

## MOSI, FactorCL pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 51.5 | 51.6 | 52.2 | 51.9 | 75/25/0 | 52.2 | +0.3 | -2.4, +1.1, +2.1 | 75/25/0 | -0.7 |

## MOSI, FactorCL pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 52.3 | 51.8 | 52.0 | 52.1 | R | 52.3 | +0.2 | -1.1, -0.5, +2.3 | R | +0.2 |

## MOSI, FactorCL pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 55.1 | 55.4 | 56.0 | 57.0 | 0/75/25 | 56.2 | -0.9 | -1.2, +0.8, -2.2 | 0/75/25 | -0.7 |

## MOSI, FactorCL pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 58.3 | 54.8 | 57.1 | 57.5 | 0/50/50 | 57.4 | -0.1 | +0.2, -2.3, +2.0 | 0/50/50 | -0.3 |

## MOSI, CoMM pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 51.0 | 54.9 | 55.0 | 53.9 | 50/25/25 | 53.8 | -0.1 | +0.6, +1.6, -2.6 | 75/0/25 | +0.2 |

## MOSI, CoMM pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 52.4 | 54.6 | 54.9 | 53.7 | 25/25/50 | 53.9 | +0.2 | +0.7, +0.6, -0.7 | 25/25/50 | +0.8 |

## MOSI, CoMM pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 57.1 | 62.8 | 62.0 | 60.9 | 25/75/0 | 61.1 | +0.2 | +1.9, -0.1, -1.1 | 25/75/0 | +0.3 |

## MOSI, CoMM pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 60.3 | 62.9 | 61.9 | 63.0 | U1 | 62.9 | -0.1 | +0.5, +0.7, -1.5 | 0/75/25 | +0.2 |

## MUsTARD, FactorCL pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 55.4 | 52.6 | 52.1 | 54.6 | 50/0/50 | 55.2 | +0.6 | +0.9, +0.0, +0.9 | 50/25/25 | -0.1 |

## MUsTARD, FactorCL pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 53.4 | 53.1 | 52.4 | 53.3 | 50/25/25 | 53.2 | -0.1 | +0.6, -0.6, -0.4 | none (flat) | -0.0 |

## MUsTARD, FactorCL pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 53.7 | 52.2 | 51.9 | 52.4 | U2 | 52.2 | -0.2 | +8.9, -3.4, -6.1 | U2 | +1.8 |

## MUsTARD, FactorCL pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 52.9 | 53.8 | 51.2 | 50.3 | 0/25/75 | 54.2 | +3.9 | +6.6, +3.2, +1.9 | 75/0/25 | +0.6 |

## MUsTARD, CoMM pipeline, 54E, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 57.4 | 56.1 | 55.4 | 55.5 | 50/50/0 | 56.7 | +1.3 | +1.0, +1.3, +1.5 | 75/25/0 | +1.4 |

## MUsTARD, CoMM pipeline, A1, 5-10 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 54.4 | 55.9 | 56.2 | 54.7 | 50/25/25 | 55.2 | +0.6 | +0.1, +1.9, -0.3 | none (disagreement) | +0.6 |

## MUsTARD, CoMM pipeline, 54E, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 56.2 | 55.3 | 58.3 | 57.4 | 25/75/0 | 56.3 | -1.0 | +0.9, -1.1, -2.9 | none (disagreement) | -0.9 |

## MUsTARD, CoMM pipeline, A1, 100 %

| Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain | Gain per seed | Regional preference | Regional gain |
|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 57.1 | 55.7 | 58.1 | 53.2 | R | 57.4 | +4.2 | +3.8, +7.8, +0.8 | 0/25/75 | +2.6 |
