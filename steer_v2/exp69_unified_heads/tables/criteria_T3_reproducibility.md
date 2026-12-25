# Exp69, table 3: reproducibility of the preference, 54E

Preferences are written R/U1/U2. 54E and A1 use the four heads; the selected score is measured on the seed left out, with the preference chosen on the selection scores of the two other seeds. Baselines use their own best representation by the selection score. Values in brackets: 95 % interval over test units; in parentheses: the three seeds. Agreement *flat*: most of the grid is acceptable, so equal picks mean nothing.

## 5-10 % of the labels

| Dataset | Task | Seed 42 | Seed 43 | Seed 44 | V1 consensus | Regional consensus | Agreement | Rank correlation | Acceptable preferences of 16, per seed | Selected - centroid |
|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | shape | R | R | R | R | R | exact | 0.96 | 4 / 5 / 5 | +1.1 (+1.4, +1.2, +0.6) |
| TriFeature | deformation | 25/75/0 | 25/75/0 | U1 | 25/75/0 | 25/75/0 | neighbourhood | 0.97 | 5 / 3 / 6 | +5.5 (+5.1, +7.0, +4.4) |
| TriFeature | texture | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | exact | 0.94 | 1 / 1 / 2 | +14.9 (+15.5, +15.4, +14.0) |
| MM-IMDb, our probe | macro F1, mean of genres | 25/25/50 | 25/25/50 | 25/25/50 | 25/25/50 | 25/25/50 | exact | 0.98 | 3 / 3 / 3 | +0.6 (+0.7, +0.2, +0.8) |
| MM-IMDb | action | 75/0/25 | 75/0/25 | 25/25/50 | 50/0/50 | 50/0/50 | region | 0.65 | 3 / 5 / 3 | +0.3 (+0.3, +0.0, +0.7) |
| MM-IMDb | adventure | 75/0/25 | 25/25/50 | 25/25/50 | 25/25/50 | 25/25/50 | region | 0.74 | 5 / 5 / 3 | -0.1 (-0.3, -0.5, +0.4) |
| MM-IMDb | animation | R | U2 | 50/0/50 | 75/0/25 | 75/0/25 | region | 0.74 | 4 / 4 / 5 | -0.1 (+0.5, -0.6, -0.1) |
| MM-IMDb | biography | 50/0/50 | U2 | 50/0/50 | 25/0/75 | 25/0/75 | region | 0.90 | 2 / 3 / 3 | +1.9 (+1.8, +2.5, +1.3) |
| MM-IMDb | comedy | 25/0/75 | 25/25/50 | 50/0/50 | 50/0/50 | 50/0/50 | neighbourhood | 0.63 | 4 / 5 / 4 | +0.8 (+1.0, +0.8, +0.6) |
| MM-IMDb | crime | 75/0/25 | 25/25/50 | 0/25/75 | 0/25/75 | 0/25/75 | region | 0.69 | 5 / 5 / 7 | +0.4 (+0.9, +0.2, +0.2) |
| MM-IMDb | documentary | 50/0/50 | 50/0/50 | 25/0/75 | 50/0/50 | 50/0/50 | neighbourhood | 0.73 | 1 / 2 / 4 | +1.9 (+1.9, +2.0, +1.9) |
| MM-IMDb | drama | 25/0/75 | R | 25/25/50 | 50/0/50 | 50/0/50 | region | 0.39 | 2 / 4 / 5 | +0.3 (+0.7, +0.0, +0.3) |
| MM-IMDb | family | 25/0/75 | 25/0/75 | 75/0/25 | 75/0/25 | 50/0/50 | region | 0.89 | 5 / 3 / 4 | -0.2 (+0.0, -0.4, -0.3) |
| MM-IMDb | fantasy | 0/50/50 | 25/25/50 | 0/50/50 | 25/25/50 | 25/25/50 | neighbourhood | 0.57 | 4 / 3 / 3 | +0.9 (+1.2, -0.2, +1.8) |
| MM-IMDb | history | centroid | 0/25/75 | 0/25/75 | 25/0/75 | 25/25/50 | region | 0.36 | 4 / 8 / 4 | -0.2 (-0.6, -0.2, +0.2) |
| MM-IMDb | horror | 25/0/75 | 25/25/50 | 50/0/50 | 25/25/50 | 50/0/50 | neighbourhood | 0.70 | 9 / 4 / 4 | +0.7 (+1.8, +0.3, +0.1) |
| MM-IMDb | music | 0/25/75 | U2 | U2 | 0/25/75 | 25/25/50 | neighbourhood | 0.84 | 5 / 5 / 7 | +2.0 (+0.4, +1.7, +3.8) |
| MM-IMDb | musical | 75/0/25 | 50/0/50 | 0/50/50 | 75/0/25 | 75/0/25 | region | 0.33 | 9 / 3 / 10 | -0.2 (-0.2, -0.1, -0.1) |
| MM-IMDb | mystery | 0/50/50 | centroid | 25/0/75 | 50/0/50 | 25/25/50 | region | 0.28 | 9 / 9 / 6 | +0.5 (+1.5, -0.7, +0.5) |
| MM-IMDb | romance | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | exact | 0.69 | 2 / 2 / 1 | +1.5 (+1.2, +1.7, +1.7) |
| MM-IMDb | sci-fi | 25/25/50 | 0/25/75 | 0/25/75 | 0/25/75 | 0/25/75 | neighbourhood | 0.80 | 2 / 1 / 4 | -0.1 (-0.3, -0.1, +0.2) |
| MM-IMDb | thriller | 75/0/25 | 75/0/25 | 25/25/50 | 25/25/50 | 25/25/50 | region | 0.86 | 4 / 4 / 3 | -0.1 (-0.4, +0.3, -0.2) |
| MM-IMDb | war | U2 | 0/25/75 | 50/0/50 | 0/25/75 | 0/25/75 | region | 0.80 | 5 / 6 / 8 | +1.8 (+3.1, +1.9, +0.5) |
| MM-IMDb | mean over genres | 25/25/50 | 50/0/50 | 50/0/50 | 50/0/50 | 25/25/50 | neighbourhood | 0.97 | 3 / 4 / 4 | +0.6 (+0.8, +0.5, +0.5) |
| MOSEI non-neutral sentiment, own pipeline | non-neutral sentiment | 75/25/0 | 75/0/25 | 50/0/50 | 50/25/25 | 50/25/25 | region | 0.59 | 3 / 7 / 4 | -0.3 (-0.1, +0.6, -1.4) |
| MOSEI non-neutral sentiment, FactorCL pipeline | non-neutral sentiment | 75/25/0 | 75/0/25 | 50/0/50 | 75/0/25 | 75/0/25 | region | 0.50 | 6 / 1 / 5 | +1.2 (+1.0, +0.7, +1.9) |
| MOSEI non-neutral sentiment, CoMM pipeline | non-neutral sentiment | 0/75/25 | 0/25/75 | 50/0/50 | U2 | 0/75/25 | region | 0.73 | 4 / 5 / 7 | +0.5 (+0.9, +0.8, -0.3) |
| MOSEI multitask, own pipeline | sentiment | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | neighbourhood | 0.41 | 6 / 2 / 5 | -1.9 (-2.1, -2.2, -1.5) |
| MOSEI multitask, own pipeline | happy | 0/25/75 | U2 | 25/50/25 | 25/25/50 | 25/25/50 | region | -0.24 | 8 / 5 / 9 | -0.2 (-0.6, +0.0, +0.1) |
| MOSEI multitask, own pipeline | sad | 75/0/25 | 75/25/0 | 75/25/0 | 75/0/25 | 75/0/25 | neighbourhood | 0.40 | 1 / 2 / 8 | -1.1 (-0.4, -1.3, -1.6) |
| MOSEI multitask, own pipeline | anger | 50/0/50 | 50/0/50 | 75/0/25 | 75/0/25 | 75/0/25 | neighbourhood | 0.46 | 2 / 6 / 1 | +0.5 (+0.5, +1.1, -0.2) |
| MOSEI multitask, own pipeline | surprise | 0/50/50 | 75/25/0 | 25/0/75 | 0/25/75 | 0/25/75 | region | 0.05 | 4 / 8 / 6 | +0.6 (+0.9, +0.9, -0.1) |
| MOSEI multitask, own pipeline | disgust | R | 75/0/25 | 50/0/50 | 75/0/25 | 50/0/50 | region | 0.43 | 6 / 2 / 3 | -0.5 (+0.3, -1.3, -0.6) |
| MOSEI multitask, own pipeline | fear | U1 | 50/25/25 | 0/25/75 | 0/25/75 | 25/25/50 | region | -0.15 | 10 / 15 / 2 | -0.5 (-0.6, -1.1, +0.1) |
| MOSEI multitask, FactorCL pipeline | sentiment | 75/25/0 | 75/0/25 | R | 75/25/0 | 75/25/0 | neighbourhood | 0.36 | 5 / 1 / 5 | +0.5 (+0.3, -0.7, +1.9) |
| MOSEI multitask, FactorCL pipeline | happy | 75/25/0 | 25/25/50 | 75/25/0 | 25/25/50 | 50/0/50 | region | 0.05 | 5 / 2 / 2 | +0.0 (+0.0, -1.1, +1.2) |
| MOSEI multitask, FactorCL pipeline | sad | 25/0/75 | 50/0/50 | 75/25/0 | R | 75/0/25 | region | 0.63 | 6 / 3 / 3 | +0.3 (-0.3, -0.1, +1.3) |
| MOSEI multitask, FactorCL pipeline | anger | 75/25/0 | R | 75/0/25 | R | 75/0/25 | neighbourhood | 0.66 | 9 / 2 / 3 | +0.8 (+0.4, +1.1, +0.9) |
| MOSEI multitask, FactorCL pipeline | surprise | 0/25/75 | 25/50/25 | 0/25/75 | 0/25/75 | 0/25/75 | region | 0.14 | 6 / 12 / 2 | +0.5 (+2.1, -1.2, +0.5) |
| MOSEI multitask, FactorCL pipeline | disgust | 75/25/0 | R | R | R | R | neighbourhood | 0.65 | 2 / 3 / 3 | +2.1 (+2.3, +1.8, +2.2) |
| MOSEI multitask, FactorCL pipeline | fear | R | R | R | R | R | exact | 0.79 | 1 / 1 / 1 | +3.1 (+3.8, +2.8, +2.7) |
| MOSEI multitask, CoMM pipeline | sentiment | 50/0/50 | 25/0/75 | 50/25/25 | 25/25/50 | 50/0/50 | region | 0.68 | 4 / 1 / 9 | +0.6 (-0.2, +1.6, +0.5) |
| MOSEI multitask, CoMM pipeline | happy | 25/50/25 | 75/0/25 | centroid | 25/25/50 | none (centroid) | disagreement | 0.49 | 7 / 3 / 4 | +0.4 (-0.1, +0.2, +0.9) |
| MOSEI multitask, CoMM pipeline | sad | R | 75/0/25 | 75/0/25 | 75/0/25 | none (centroid) | disagreement | 0.54 | 2 / 1 / 1 | +0.6 (-0.2, +2.0, +0.2) |
| MOSEI multitask, CoMM pipeline | anger | centroid | U2 | 50/25/25 | U2 | U2 | region | 0.45 | 7 / 5 / 3 | +0.0 (-0.0, +0.0, +0.1) |
| MOSEI multitask, CoMM pipeline | surprise | 0/75/25 | 25/25/50 | 75/0/25 | 0/25/75 | 0/25/75 | region | 0.28 | 4 / 4 / 6 | +0.5 (+1.1, -0.1, +0.5) |
| MOSEI multitask, CoMM pipeline | disgust | U2 | U2 | U2 | U2 | U2 | exact | 0.78 | 2 / 2 / 2 | +0.9 (+1.1, +0.9, +0.6) |
| MOSEI multitask, CoMM pipeline | fear | R | R | R | R | R | exact | 0.48 | 1 / 1 / 1 | +1.5 (+1.5, +1.5, +1.7) |
| MOSEI sentiment, own pipeline | sentiment | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | neighbourhood | 0.41 | 6 / 2 / 5 | -1.9 (-2.1, -2.2, -1.5) |
| MOSEI sentiment, FactorCL pipeline | sentiment | 75/25/0 | 75/0/25 | R | 75/25/0 | 75/25/0 | neighbourhood | 0.36 | 5 / 1 / 5 | +0.5 (+0.3, -0.7, +1.9) |
| MOSEI sentiment, CoMM pipeline | sentiment | 50/0/50 | 25/0/75 | 50/25/25 | 25/25/50 | 50/0/50 | region | 0.68 | 4 / 1 / 9 | +0.6 (-0.2, +1.6, +0.5) |
| UR-FUNNY, own pipeline | humor | R | 25/0/75 | R | 0/75/25 | R | region | 0.19 | 2 / 16 / 5 | +0.1 (+0.3, -0.1, +0.2) |
| UR-FUNNY, FactorCL pipeline | humor | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | exact | 0.18 | 2 / 1 / 1 | +1.4 (+1.4, +1.7, +1.1) |
| UR-FUNNY, CoMM pipeline | humor | 0/25/75 | 75/0/25 | U2 | 0/25/75 | 0/25/75 | region | 0.26 | 9 / 7 / 8 | -0.3 (-0.2, -0.1, -0.5) |
| MOSI, FactorCL pipeline | sentiment | 75/0/25 | 75/25/0 | 75/25/0 | 75/25/0 | 75/25/0 | neighbourhood | 0.62 | 4 / 1 / 1 | +0.3 (-2.4, +1.1, +2.1) |
| MOSI, CoMM pipeline | sentiment | U2 | 50/0/50 | 0/50/50 | 50/25/25 | 75/0/25 | region | 0.01 | 4 / 4 / 6 | -0.1 (+0.6, +1.6, -2.6) |
| MUsTARD, FactorCL pipeline | sarcasm | 50/0/50 | 50/50/0 | R | 50/0/50 | 50/25/25 | region | 0.48 | 7 / 11 / 8 | +0.6 (+0.9, +0.0, +0.9) |
| MUsTARD, CoMM pipeline | sarcasm | R | 75/25/0 | 25/75/0 | 50/50/0 | 75/25/0 | region | -0.05 | 9 / 5 / 8 | +1.3 (+1.0, +1.3, +1.5) |

## 100 % of the labels

| Dataset | Task | Seed 42 | Seed 43 | Seed 44 | V1 consensus | Regional consensus | Agreement | Rank correlation | Acceptable preferences of 16, per seed | Selected - centroid |
|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | shape | 25/50/25 | 25/25/50 | 25/25/50 | 25/50/25 | 50/25/25 | neighbourhood | 0.99 | 9 / 10 / 10 | -0.0 (-0.1, +0.0, +0.0) |
| TriFeature | deformation | 25/75/0 | U1 | 25/50/25 | 25/75/0 | 25/75/0 | region | 0.91 | 4 / 4 / 4 | +3.4 (+3.4, +4.8, +2.1) |
| TriFeature | texture | 25/0/75 | U2 | 0/25/75 | 25/0/75 | 25/0/75 | neighbourhood | 0.95 | 3 / 2 / 5 | +8.3 (+5.7, +6.8, +12.4) |
| MM-IMDb, released multilabel probe | weighted F1, 23 genres | 50/0/50 | 25/0/75 | 50/0/50 | 50/0/50 | 50/0/50 | neighbourhood | 0.92 | 2 / 1 / 1 | +0.2 (+0.2, +0.2, +0.2) |
| MM-IMDb, released multilabel probe | macro F1, 23 genres | 25/0/75 | 25/0/75 | 0/25/75 | 25/0/75 | 25/0/75 | neighbourhood | 0.85 | 2 / 3 / 3 | +0.3 (+0.5, +0.2, +0.2) |
| MM-IMDb | action | U2 | 25/0/75 | U2 | 25/25/50 | 25/25/50 | neighbourhood | 0.74 | 13 / 4 / 7 | +0.0 (+0.3, -0.3, -0.0) |
| MM-IMDb | adventure | 75/25/0 | 50/0/50 | 0/50/50 | 25/25/50 | 25/25/50 | region | 0.02 | 13 / 6 / 5 | +0.1 (+0.4, +0.2, -0.4) |
| MM-IMDb | animation | 25/25/50 | 50/0/50 | 0/50/50 | 25/25/50 | 25/25/50 | region | 0.75 | 4 / 4 / 3 | +0.5 (-0.2, +0.8, +0.8) |
| MM-IMDb | biography | 0/25/75 | 25/25/50 | 25/0/75 | 25/0/75 | 25/0/75 | neighbourhood | 0.76 | 5 / 8 / 3 | +0.4 (+3.2, +0.3, -2.2) |
| MM-IMDb | comedy | 50/25/25 | 0/25/75 | 75/0/25 | centroid | 50/25/25 | region | 0.40 | 8 / 11 / 8 | +0.5 (+0.5, +0.3, +0.6) |
| MM-IMDb | crime | 75/0/25 | 50/0/50 | 50/0/50 | 75/0/25 | 50/0/50 | neighbourhood | 0.83 | 9 / 4 / 5 | +0.2 (+0.5, -0.1, +0.0) |
| MM-IMDb | documentary | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | neighbourhood | 0.95 | 5 / 9 / 5 | +1.1 (+0.3, +1.0, +1.9) |
| MM-IMDb | drama | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | exact | 0.57 | 6 / 7 / 3 | +0.4 (+0.4, +0.2, +0.4) |
| MM-IMDb | family | U2 | 25/0/75 | U2 | 25/0/75 | 25/0/75 | neighbourhood | 0.65 | 3 / 11 / 8 | -0.6 (+0.0, -1.0, -0.7) |
| MM-IMDb | fantasy | 0/50/50 | 0/25/75 | 75/0/25 | 0/25/75 | 25/25/50 | region | 0.14 | 6 / 4 / 3 | +0.2 (-0.3, -0.4, +1.3) |
| MM-IMDb | film-noir | U2 | U2 | U2 | U2 | U2 | exact | 0.14 | 3 / 14 / 10 | -3.3 (+2.8, -3.2, -9.4) |
| MM-IMDb | history | 50/25/25 | 0/75/25 | U2 | U2 | U2 | region | -0.07 | 7 / 11 / 4 | -0.4 (-0.6, -0.2, -0.5) |
| MM-IMDb | horror | 75/0/25 | 0/75/25 | 75/0/25 | 50/0/50 | none (centroid) | flat | 0.42 | 12 / 14 / 8 | +0.7 (+1.9, -0.1, +0.3) |
| MM-IMDb | music | 25/50/25 | 0/50/50 | 0/50/50 | 0/50/50 | 0/50/50 | neighbourhood | 0.52 | 4 / 6 / 10 | +0.1 (+0.4, +0.4, -0.6) |
| MM-IMDb | musical | 25/0/75 | 0/50/50 | 25/25/50 | 0/50/50 | none (centroid) | disagreement | 0.21 | 2 / 4 / 2 | +0.2 (-0.2, +1.0, -0.2) |
| MM-IMDb | mystery | 50/0/50 | 25/0/75 | centroid | 25/0/75 | 50/0/50 | region | 0.73 | 4 / 2 / 4 | +0.6 (+0.5, +0.8, +0.5) |
| MM-IMDb | romance | 75/0/25 | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | region | 0.76 | 4 / 3 / 8 | +0.5 (-0.2, +0.7, +1.0) |
| MM-IMDb | sci-fi | 50/0/50 | 25/0/75 | 25/0/75 | 50/0/50 | 25/25/50 | neighbourhood | 0.64 | 6 / 5 / 9 | +1.0 (+1.0, +0.6, +1.4) |
| MM-IMDb | short | U2 | 25/0/75 | centroid | U2 | U2 | region | 0.06 | 1 / 4 / 8 | -0.8 (-0.3, -0.3, -1.7) |
| MM-IMDb | sport | 0/25/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | region | 0.71 | 4 / 6 / 2 | +0.9 (+1.0, +1.4, +0.3) |
| MM-IMDb | thriller | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | neighbourhood | 0.85 | 1 / 3 / 2 | -0.2 (-0.6, +0.3, -0.2) |
| MM-IMDb | war | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | exact | 0.74 | 4 / 4 / 8 | -0.6 (-3.5, +0.5, +1.1) |
| MM-IMDb | western | centroid | 0/25/75 | centroid | centroid | centroid | region | 0.63 | 10 / 10 / 7 | +0.0 (+0.0, +0.0, +0.0) |
| MM-IMDb | mean over genres | U2 | 25/0/75 | 25/25/50 | 25/25/50 | 25/25/50 | region | 0.93 | 4 / 4 / 6 | +0.4 (+0.4, +0.4, +0.3) |
| MOSEI non-neutral sentiment, own pipeline | non-neutral sentiment | centroid | 50/0/50 | 25/75/0 | 50/25/25 | none (centroid) | disagreement | 0.37 | 5 / 10 / 2 | +0.4 (+0.9, +0.3, +0.0) |
| MOSEI non-neutral sentiment, FactorCL pipeline | non-neutral sentiment | R | 25/25/50 | 75/25/0 | 50/25/25 | 50/25/25 | region | 0.20 | 9 / 5 / 6 | -0.4 (-0.4, +0.4, -1.1) |
| MOSEI non-neutral sentiment, CoMM pipeline | non-neutral sentiment | U2 | 0/25/75 | 0/75/25 | 0/50/50 | 0/50/50 | region | 0.70 | 6 / 9 / 7 | +0.1 (+1.0, -0.6, -0.1) |
| MOSEI multitask, own pipeline | sentiment | centroid | 25/25/50 | U1 | 50/25/25 | 50/25/25 | region | 0.38 | 2 / 5 / 4 | +0.1 (-0.2, +0.6, +0.0) |
| MOSEI multitask, own pipeline | happy | U1 | 25/25/50 | 25/75/0 | 25/75/0 | 25/75/0 | region | 0.60 | 4 / 7 / 4 | +0.5 (+0.7, +0.2, +0.7) |
| MOSEI multitask, own pipeline | sad | 25/75/0 | 25/75/0 | 50/0/50 | 50/50/0 | none (centroid) | flat | -0.27 | 10 / 15 / 13 | +0.2 (+0.4, -0.1, +0.4) |
| MOSEI multitask, own pipeline | anger | 25/75/0 | U1 | U1 | U1 | U1 | neighbourhood | 0.56 | 3 / 1 / 2 | +1.2 (+2.3, +0.4, +0.9) |
| MOSEI multitask, own pipeline | surprise | R | 50/25/25 | U1 | 75/25/0 | 75/25/0 | region | 0.18 | 2 / 9 / 6 | -0.9 (-0.7, -1.5, -0.6) |
| MOSEI multitask, own pipeline | disgust | 50/0/50 | 0/75/25 | 25/75/0 | U1 | U1 | region | 0.59 | 5 / 5 / 2 | +1.3 (+0.4, +1.7, +1.7) |
| MOSEI multitask, own pipeline | fear | 50/25/25 | centroid | 75/25/0 | 25/25/50 | 50/50/0 | region | -0.09 | 11 / 10 / 1 | +0.0 (+0.0, -0.3, +0.3) |
| MOSEI multitask, FactorCL pipeline | sentiment | 25/50/25 | 50/50/0 | 75/25/0 | 50/50/0 | 50/50/0 | region | 0.05 | 10 / 1 / 6 | +0.2 (+0.3, +0.7, -0.6) |
| MOSEI multitask, FactorCL pipeline | happy | 25/25/50 | U1 | 0/75/25 | 75/25/0 | 0/75/25 | region | 0.25 | 6 / 9 / 7 | -0.8 (+0.7, -2.3, -0.6) |
| MOSEI multitask, FactorCL pipeline | sad | centroid | 50/25/25 | 50/25/25 | 75/25/0 | 50/25/25 | neighbourhood | 0.35 | 6 / 1 / 5 | -0.5 (-0.1, -1.1, -0.3) |
| MOSEI multitask, FactorCL pipeline | anger | U2 | 0/50/50 | 50/50/0 | 50/50/0 | none (centroid) | disagreement | -0.07 | 2 / 3 / 6 | -0.6 (+0.6, -2.8, +0.5) |
| MOSEI multitask, FactorCL pipeline | surprise | 75/0/25 | 0/25/75 | U1 | 75/0/25 | 75/0/25 | region | 0.02 | 2 / 5 / 7 | +0.1 (+0.0, -1.0, +1.3) |
| MOSEI multitask, FactorCL pipeline | disgust | centroid | 25/50/25 | 25/50/25 | centroid | none (centroid) | disagreement | 0.18 | 3 / 2 / 2 | +0.6 (+0.9, +1.1, +0.0) |
| MOSEI multitask, FactorCL pipeline | fear | 25/25/50 | 75/25/0 | 50/0/50 | 75/0/25 | 75/0/25 | region | 0.20 | 5 / 5 / 8 | -0.6 (-0.6, -1.1, +0.0) |
| MOSEI multitask, CoMM pipeline | sentiment | 50/0/50 | 50/0/50 | 0/75/25 | 50/0/50 | 50/0/50 | region | 0.44 | 10 / 6 / 10 | +0.1 (-0.2, +0.5, +0.1) |
| MOSEI multitask, CoMM pipeline | happy | 0/75/25 | 25/50/25 | 50/0/50 | 0/75/25 | 0/75/25 | region | 0.69 | 2 / 9 / 5 | -0.5 (-1.4, +0.5, -0.5) |
| MOSEI multitask, CoMM pipeline | sad | 50/25/25 | 25/0/75 | 0/75/25 | 25/0/75 | 25/0/75 | region | 0.36 | 8 / 7 / 8 | -0.0 (-0.4, +0.5, -0.1) |
| MOSEI multitask, CoMM pipeline | anger | 0/25/75 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | region | 0.31 | 9 / 1 / 4 | -0.1 (+0.2, -0.1, -0.6) |
| MOSEI multitask, CoMM pipeline | surprise | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | exact | 0.30 | 10 / 2 / 6 | -0.6 (-2.9, +0.0, +1.2) |
| MOSEI multitask, CoMM pipeline | disgust | 25/0/75 | U1 | 50/25/25 | U1 | 50/25/25 | region | -0.04 | 6 / 7 / 8 | +0.5 (-0.0, +1.5, +0.1) |
| MOSEI multitask, CoMM pipeline | fear | 75/25/0 | 75/0/25 | 50/50/0 | 50/50/0 | 50/50/0 | region | 0.22 | 1 / 5 / 8 | -0.9 (+0.3, -1.4, -1.7) |
| MOSEI sentiment, own pipeline | sentiment | centroid | 25/25/50 | U1 | 50/25/25 | 50/25/25 | region | 0.38 | 2 / 5 / 4 | +0.1 (-0.2, +0.6, +0.0) |
| MOSEI sentiment, FactorCL pipeline | sentiment | 25/50/25 | 50/50/0 | 75/25/0 | 50/50/0 | 50/50/0 | region | 0.05 | 10 / 1 / 6 | +0.2 (+0.3, +0.7, -0.6) |
| MOSEI sentiment, CoMM pipeline | sentiment | 50/0/50 | 50/0/50 | 0/75/25 | 50/0/50 | 50/0/50 | region | 0.44 | 10 / 6 / 10 | +0.1 (-0.2, +0.5, +0.1) |
| UR-FUNNY, own pipeline | humor | 50/0/50 | R | 0/50/50 | 75/0/25 | 75/0/25 | region | -0.14 | 8 / 3 / 12 | +1.1 (+2.9, -0.6, +0.8) |
| UR-FUNNY, FactorCL pipeline | humor | 75/0/25 | U2 | 25/0/75 | centroid | centroid | region | 0.17 | 9 / 5 / 10 | -0.4 (+0.0, +0.3, -1.5) |
| UR-FUNNY, CoMM pipeline | humor | 0/50/50 | 0/75/25 | 0/25/75 | 0/75/25 | 0/75/25 | region | 0.54 | 5 / 2 / 6 | -0.1 (+1.0, -0.3, -0.9) |
| MOSI, FactorCL pipeline | sentiment | 0/50/50 | 0/75/25 | 25/75/0 | 0/75/25 | 0/75/25 | region | 0.15 | 3 / 6 / 1 | -0.9 (-1.2, +0.8, -2.2) |
| MOSI, CoMM pipeline | sentiment | 25/50/25 | U1 | 0/75/25 | 25/75/0 | 25/75/0 | region | 0.24 | 13 / 9 / 11 | +0.2 (+1.9, -0.1, -1.1) |
| MUsTARD, FactorCL pipeline | sarcasm | 25/25/50 | 25/50/25 | 75/25/0 | U2 | U2 | region | -0.20 | 7 / 8 / 3 | -0.2 (+8.9, -3.4, -6.1) |
| MUsTARD, CoMM pipeline | sarcasm | 25/50/25 | 50/25/25 | 50/0/50 | 25/75/0 | none (centroid) | disagreement | 0.09 | 3 / 9 / 1 | -1.0 (+0.9, -1.1, -2.9) |
