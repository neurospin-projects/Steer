# Exp85, table 2: steering and reproducibility

Span: best minus worst preference, both chosen on the two other seeds, scored on the test of the third. Rank correlation between seeds, 16 preferences. V1: consensus preference.

| Dataset, pipeline | Task | Labels | A1 span | A1 rank corr. | A1 V1 | A1m5 span | A1m5 rank corr. | A1m5 V1 | 54E span | 54E rank corr. | 54E V1 | 54Em5 span | 54Em5 rank corr. | 54Em5 V1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | shape | 100 % | 0.0 no | 1.00 inconclusive | U2 | 0.0 inconclusive | 1.00 inconclusive | 25/0/75 | 5.3 yes | 0.99 yes | 25/50/25 | 7.0 yes | 0.99 yes | 25/50/25 |
| TriFeature | deformation | 100 % | 1.6 yes | 0.03 no | 50/50/0 | 5.3 yes | 0.24 no | 25/50/25 | 41.9 yes | 0.91 yes | 25/75/0 | 37.8 yes | 0.92 yes | U1 |
| TriFeature | texture | 100 % | 7.5 yes | 0.80 inconclusive | 0/50/50 | 8.7 yes | 0.63 inconclusive | U2 | 39.0 yes | 0.95 yes | 25/0/75 | 45.2 yes | 0.95 yes | U2 |
| TriFeature | shape | 5-10 % | 0.4 yes | 0.99 yes | 75/0/25 | 0.6 yes | 0.94 yes | R | 12.9 yes | 0.96 yes | R | 16.3 yes | 0.97 yes | R |
| TriFeature | deformation | 5-10 % | 5.2 yes | 0.66 inconclusive | 25/0/75 | 6.3 yes | 0.81 inconclusive | U2 | 45.9 yes | 0.97 yes | 25/75/0 | 41.7 yes | 0.97 yes | 0/75/25 |
| TriFeature | texture | 5-10 % | 5.3 yes | 0.92 yes | 0/50/50 | 6.9 yes | 0.96 yes | 0/75/25 | 35.6 yes | 0.94 yes | 25/0/75 | 33.7 yes | 0.94 yes | U2 |
| MM-IMDb | action | 100 % | 1.9 yes | 0.69 yes | U2 | 0.9 yes | 0.72 yes | 50/0/50 | 2.7 yes | 0.74 yes | 25/25/50 | 1.7 yes | 0.57 yes | 25/25/50 |
| MM-IMDb | adventure | 100 % | 0.3 inconclusive | 0.33 no | 50/0/50 | 0.3 inconclusive | 0.00 no | U2 | 2.7 yes | 0.02 no | 25/25/50 | 0.6 inconclusive | 0.01 no | R |
| MM-IMDb | animation | 100 % | 1.1 yes | 0.52 yes | 25/0/75 | 0.9 inconclusive | 0.13 no | U2 | 3.3 yes | 0.75 yes | 25/25/50 | 2.2 yes | 0.70 yes | 25/25/50 |
| MM-IMDb | biography | 100 % | 2.7 yes | 0.71 yes | 0/25/75 | 2.9 yes | 0.93 yes | 25/0/75 | 5.7 yes | 0.76 yes | 25/0/75 | 5.3 yes | 0.61 yes | 0/25/75 |
| MM-IMDb | comedy | 100 % | 1.2 yes | 0.92 yes | U2 | 1.1 yes | 0.80 yes | 0/25/75 | 2.6 yes | 0.40 no | centroid | 2.1 yes | 0.90 yes | 50/0/50 |
| MM-IMDb | crime | 100 % | 3.1 yes | 0.64 yes | U2 | 2.2 yes | 0.90 yes | 50/0/50 | 4.3 yes | 0.83 yes | 75/0/25 | 3.0 yes | 0.76 yes | 50/25/25 |
| MM-IMDb | documentary | 100 % | 2.5 yes | 0.90 yes | 25/0/75 | 3.6 yes | 0.92 inconclusive | 25/0/75 | 4.0 yes | 0.95 yes | 25/0/75 | 3.4 yes | 0.92 yes | 25/0/75 |
| MM-IMDb | drama | 100 % | 1.1 yes | 0.18 no | 0/25/75 | 1.0 yes | 0.82 yes | U2 | 1.5 yes | 0.57 yes | 50/0/50 | 1.7 yes | 0.39 no | 50/0/50 |
| MM-IMDb | family | 100 % | 0.6 inconclusive | 0.73 yes | U2 | 0.1 inconclusive | 0.84 yes | U2 | 2.4 yes | 0.65 yes | 25/0/75 | 2.5 yes | 0.75 yes | 75/0/25 |
| MM-IMDb | fantasy | 100 % | 1.6 yes | 0.09 no | 0/50/50 | 1.0 inconclusive | 0.36 no | U2 | 1.3 yes | 0.14 no | 0/25/75 | 0.3 inconclusive | 0.03 no | 0/50/50 |
| MM-IMDb | film-noir | 100 % | 3.4 inconclusive | 0.37 inconclusive | 0/25/75 | 1.4 inconclusive | -0.22 no | U1 | -0.7 no | 0.14 inconclusive | U2 | -0.3 no | 0.14 no | 0/50/50 |
| MM-IMDb | history | 100 % | 0.0 inconclusive | -0.01 no | 25/25/50 | -1.2 no | 0.14 no | 50/25/25 | 1.3 inconclusive | -0.07 no | U2 | 2.2 yes | -0.14 no | 25/50/25 |
| MM-IMDb | horror | 100 % | -0.0 no | 0.08 no | 25/25/50 | 0.2 inconclusive | 0.71 inconclusive | 0/50/50 | 3.2 yes | 0.42 no | 50/0/50 | 2.2 yes | 0.75 yes | 50/0/50 |
| MM-IMDb | music | 100 % | -0.4 no | 0.15 no | 50/50/0 | -2.2 no | 0.77 yes | U1 | 2.7 yes | 0.52 yes | 0/50/50 | 1.9 inconclusive | 0.49 no | 25/50/25 |
| MM-IMDb | musical | 100 % | -0.3 no | 0.69 yes | 25/75/0 | 1.6 inconclusive | -0.18 no | U2 | 1.5 inconclusive | 0.21 no | 0/50/50 | 0.6 inconclusive | 0.05 no | 50/25/25 |
| MM-IMDb | mystery | 100 % | 1.8 yes | 0.85 yes | U2 | 1.5 inconclusive | 0.15 no | U2 | 4.9 yes | 0.73 yes | 25/0/75 | 3.1 yes | 0.74 yes | 25/0/75 |
| MM-IMDb | romance | 100 % | 1.3 yes | 0.90 yes | 25/0/75 | 1.2 yes | 0.74 yes | U2 | 2.3 yes | 0.76 yes | 25/0/75 | 2.0 yes | 0.89 yes | 50/0/50 |
| MM-IMDb | sci-fi | 100 % | 2.5 yes | 0.88 yes | 0/25/75 | 2.5 yes | 0.85 yes | 25/25/50 | 2.8 yes | 0.64 yes | 50/0/50 | 0.9 yes | 0.50 no | 25/25/50 |
| MM-IMDb | short | 100 % | 3.9 yes | 0.41 no | 50/0/50 | -1.0 no | -0.11 no | 50/25/25 | 2.1 inconclusive | 0.06 no | U2 | 2.6 inconclusive | 0.31 no | 0/25/75 |
| MM-IMDb | sport | 100 % | 1.8 yes | 0.03 no | 25/0/75 | 0.3 inconclusive | -0.32 no | 50/25/25 | 3.8 yes | 0.71 yes | 25/0/75 | 4.1 yes | 0.14 no | 0/25/75 |
| MM-IMDb | thriller | 100 % | 1.7 yes | 0.78 yes | 25/0/75 | 0.9 yes | 0.40 no | 0/25/75 | 2.7 yes | 0.85 yes | 25/0/75 | 2.2 yes | 0.44 inconclusive | 50/0/50 |
| MM-IMDb | war | 100 % | 2.0 yes | 0.90 yes | 25/0/75 | 3.7 yes | 0.90 yes | 0/25/75 | 2.6 yes | 0.74 yes | 50/0/50 | 2.9 yes | 0.58 yes | 0/50/50 |
| MM-IMDb | western | 100 % | 1.9 yes | 0.64 yes | 50/0/50 | 1.8 yes | 0.92 yes | 25/0/75 | 2.2 yes | 0.63 yes | centroid | -0.2 no | 0.61 yes | 50/25/25 |
| MM-IMDb | mean over genres | 100 % | 1.9 yes | 0.94 yes | 25/0/75 | 1.9 yes | 0.89 yes | 25/0/75 | 3.3 yes | 0.93 yes | 25/25/50 | 2.5 yes | 0.90 yes | 0/25/75 |
| MM-IMDb | action | 5-10 % | 1.5 yes | 0.74 yes | 25/0/75 | 1.5 yes | 0.87 yes | 25/0/75 | 3.0 yes | 0.65 yes | 50/0/50 | 3.2 yes | 0.81 yes | 75/0/25 |
| MM-IMDb | adventure | 5-10 % | 0.2 inconclusive | 0.82 yes | U2 | 0.1 inconclusive | 0.65 yes | U2 | 2.2 yes | 0.74 yes | 25/25/50 | 0.1 inconclusive | 0.56 yes | 0/25/75 |
| MM-IMDb | animation | 5-10 % | 0.6 inconclusive | 0.21 no | 50/0/50 | 0.0 inconclusive | 0.36 no | 25/25/50 | 7.3 yes | 0.74 yes | 75/0/25 | 6.1 yes | 0.56 yes | R |
| MM-IMDb | biography | 5-10 % | 3.0 yes | 0.91 yes | U2 | 3.5 yes | 0.98 yes | U2 | 3.9 yes | 0.90 yes | 25/0/75 | 4.4 yes | 0.91 yes | 25/0/75 |
| MM-IMDb | comedy | 5-10 % | 1.7 yes | 0.76 yes | 25/0/75 | 1.7 yes | 0.81 yes | 0/25/75 | 4.6 yes | 0.63 yes | 50/0/50 | 3.5 yes | 0.84 yes | 50/0/50 |
| MM-IMDb | crime | 5-10 % | 3.8 yes | 0.73 yes | U2 | 3.3 yes | 0.95 yes | U2 | 3.2 yes | 0.69 yes | 0/25/75 | 3.4 yes | 0.88 yes | 0/25/75 |
| MM-IMDb | documentary | 5-10 % | 4.4 yes | 0.75 yes | U2 | 4.7 yes | 0.98 yes | U2 | 6.1 yes | 0.73 yes | 50/0/50 | 3.3 yes | 0.67 yes | 25/0/75 |
| MM-IMDb | drama | 5-10 % | 0.8 yes | 0.83 yes | U2 | 0.9 yes | 0.94 yes | U2 | 1.6 yes | 0.39 no | 50/0/50 | 1.8 yes | 0.74 yes | 25/0/75 |
| MM-IMDb | family | 5-10 % | 1.6 yes | 0.94 yes | 25/0/75 | 0.9 inconclusive | 0.94 yes | 0/25/75 | 4.9 yes | 0.89 yes | 75/0/25 | 4.0 yes | 0.45 no | 50/0/50 |
| MM-IMDb | fantasy | 5-10 % | 1.7 yes | 0.81 yes | 25/0/75 | 2.3 yes | 0.71 inconclusive | 0/25/75 | 2.1 yes | 0.57 yes | 25/25/50 | 3.0 yes | 0.70 yes | 25/25/50 |
| MM-IMDb | history | 5-10 % | 3.0 yes | 0.90 yes | U2 | 2.4 yes | 0.68 yes | 25/0/75 | 1.3 yes | 0.36 no | 25/0/75 | 2.6 yes | 0.62 yes | 25/25/50 |
| MM-IMDb | horror | 5-10 % | 0.7 inconclusive | 0.97 yes | U2 | 0.9 yes | 0.86 yes | 0/25/75 | 4.6 yes | 0.70 yes | 25/25/50 | 1.8 inconclusive | 0.57 yes | 25/25/50 |
| MM-IMDb | music | 5-10 % | 3.3 yes | 0.93 yes | 25/0/75 | 3.8 yes | 0.85 yes | U2 | 7.2 yes | 0.84 yes | 0/25/75 | 5.9 yes | 0.84 yes | 25/0/75 |
| MM-IMDb | musical | 5-10 % | 0.6 inconclusive | 0.60 yes | R | 0.6 yes | 0.46 no | 75/25/0 | -0.3 no | 0.33 no | 75/0/25 | 1.3 yes | 0.26 no | centroid |
| MM-IMDb | mystery | 5-10 % | 1.6 yes | 0.82 yes | U2 | 2.5 yes | 0.68 yes | 25/0/75 | 2.3 yes | 0.28 no | 50/0/50 | 1.9 inconclusive | 0.51 yes | 50/25/25 |
| MM-IMDb | romance | 5-10 % | 1.4 yes | 0.93 yes | U2 | 1.2 yes | 1.00 yes | U2 | 3.1 yes | 0.69 yes | 25/0/75 | 3.3 yes | 0.61 yes | 25/0/75 |
| MM-IMDb | sci-fi | 5-10 % | 3.1 yes | 0.96 yes | U2 | 3.2 yes | 0.98 yes | U2 | 3.0 yes | 0.80 yes | 0/25/75 | 2.6 yes | 0.76 yes | 0/25/75 |
| MM-IMDb | thriller | 5-10 % | 2.1 yes | 0.83 yes | 25/0/75 | 1.9 yes | 0.46 inconclusive | 25/0/75 | 3.4 yes | 0.86 yes | 25/25/50 | 2.5 yes | 0.78 yes | 25/0/75 |
| MM-IMDb | war | 5-10 % | 4.0 yes | 0.94 yes | 0/25/75 | 5.7 yes | 0.97 yes | U2 | 4.8 yes | 0.80 yes | 0/25/75 | 5.3 yes | 0.86 yes | 25/0/75 |
| MM-IMDb | mean over genres | 5-10 % | 2.0 yes | 0.99 yes | U2 | 2.2 yes | 0.99 yes | U2 | 3.9 yes | 0.97 yes | 50/0/50 | 3.6 yes | 0.96 yes | 50/0/50 |
| MM-IMDb | weighted F1, 23 genres | 100 % | 1.5 yes | 0.75 yes | U2 | 1.2 yes | 0.84 yes | 0/25/75 | 2.6 yes | 0.92 yes | 50/0/50 | 2.3 yes | 0.92 yes | 50/0/50 |
| MM-IMDb | macro F1, 23 genres | 100 % | 2.0 yes | 0.76 yes | U2 | 1.3 yes | 0.79 yes | 0/25/75 | 2.9 yes | 0.85 yes | 25/0/75 | 2.7 yes | 0.76 yes | 50/0/50 |
| AV-MNIST | digit | 100 % | 0.3 inconclusive | 0.64 yes | 75/0/25 | 0.1 inconclusive | 0.34 inconclusive | 50/0/50 | 2.0 yes | 0.67 yes | centroid | 1.6 yes | 0.72 yes | centroid |
| AV-MNIST | digit | 5-10 % | 0.4 yes | 0.81 yes | 75/0/25 | 0.4 yes | 0.92 yes | 75/0/25 | 3.4 yes | 0.90 yes | 75/25/0 | 3.9 yes | 0.84 yes | 50/25/25 |
| MOSEI, own | sentiment | 100 % | 0.2 inconclusive | 0.20 no | 0/25/75 | 0.4 inconclusive | 0.36 no | 25/50/25 | 2.9 yes | 0.38 no | 50/25/25 | 2.9 yes | 0.56 yes | 25/75/0 |
| MOSEI, own | happy | 100 % | 2.2 yes | 0.62 yes | U1 | 1.3 yes | -0.10 no | U1 | 2.5 yes | 0.60 yes | 25/75/0 | 2.0 yes | 0.51 yes | U1 |
| MOSEI, own | sad | 100 % | 0.1 inconclusive | 0.21 no | 25/25/50 | -0.3 no | 0.16 no | 75/0/25 | 1.9 yes | -0.27 no | 50/50/0 | -0.1 no | -0.03 no | 50/25/25 |
| MOSEI, own | anger | 100 % | -0.3 no | -0.22 no | U1 | 0.2 inconclusive | 0.38 inconclusive | U1 | 1.2 inconclusive | 0.56 yes | U1 | 3.9 yes | 0.47 no | U1 |
| MOSEI, own | surprise | 100 % | -0.1 no | -0.07 no | 25/50/25 | -0.4 no | -0.19 no | 50/25/25 | 1.5 inconclusive | 0.18 no | 75/25/0 | 1.8 yes | 0.15 no | centroid |
| MOSEI, own | disgust | 100 % | 0.3 inconclusive | 0.14 no | 25/75/0 | 1.5 yes | 0.54 yes | 25/75/0 | 5.3 yes | 0.59 yes | U1 | 4.2 yes | 0.62 yes | 25/50/25 |
| MOSEI, own | fear | 100 % | 1.0 inconclusive | 0.19 no | 0/25/75 | -0.3 no | -0.17 no | 0/50/50 | 1.5 inconclusive | -0.09 no | 25/25/50 | 0.2 inconclusive | -0.08 no | centroid |
| MOSEI, own | sentiment | 5-10 % | 0.8 inconclusive | 0.28 no | 25/0/75 | 0.8 yes | 0.37 no | U1 | -0.9 no | 0.41 inconclusive | 25/0/75 | -0.1 no | 0.56 yes | 50/0/50 |
| MOSEI, own | happy | 5-10 % | 1.9 yes | 0.56 yes | U1 | 1.4 yes | 0.68 yes | 0/75/25 | -0.4 no | -0.24 no | 25/25/50 | -1.9 no | 0.21 no | U2 |
| MOSEI, own | sad | 5-10 % | -0.8 no | -0.05 no | 50/25/25 | 0.0 inconclusive | 0.23 no | centroid | -0.8 no | 0.40 inconclusive | 75/0/25 | 0.8 yes | 0.04 no | 50/50/0 |
| MOSEI, own | anger | 5-10 % | 0.5 yes | 0.16 no | 25/75/0 | 0.7 yes | 0.16 no | U1 | -0.4 no | 0.46 inconclusive | 75/0/25 | -0.7 no | 0.21 no | 75/25/0 |
| MOSEI, own | surprise | 5-10 % | -0.4 no | 0.70 yes | 25/75/0 | 0.2 inconclusive | 0.20 no | U1 | 0.6 inconclusive | 0.05 no | 0/25/75 | -0.0 no | 0.43 no | 0/50/50 |
| MOSEI, own | disgust | 5-10 % | -0.5 no | 0.23 no | 50/0/50 | 0.1 inconclusive | 0.15 no | 0/50/50 | 1.1 inconclusive | 0.43 no | 75/0/25 | 0.4 inconclusive | 0.88 yes | 50/0/50 |
| MOSEI, own | fear | 5-10 % | -0.1 no | 0.02 no | 25/75/0 | -0.0 no | 0.05 no | 0/25/75 | -0.5 no | -0.15 no | 0/25/75 | 0.1 inconclusive | 0.14 inconclusive | centroid |
| MOSEI, FactorCL | sentiment | 100 % | 0.4 inconclusive | 0.48 no | 25/75/0 | 0.8 yes | 0.35 no | 25/75/0 | -0.1 no | 0.05 no | 50/50/0 | 0.9 inconclusive | 0.38 inconclusive | 75/25/0 |
| MOSEI, FactorCL | happy | 100 % | 1.6 yes | 0.52 inconclusive | 25/75/0 | 0.9 yes | 0.32 no | 25/75/0 | 2.5 yes | 0.25 no | 75/25/0 | 0.9 inconclusive | 0.26 inconclusive | 75/25/0 |
| MOSEI, FactorCL | sad | 100 % | 0.7 inconclusive | 0.20 no | centroid | -0.1 no | -0.02 no | 0/75/25 | -0.3 no | 0.35 inconclusive | 75/25/0 | 0.7 inconclusive | 0.11 no | 50/25/25 |
| MOSEI, FactorCL | anger | 100 % | 0.2 inconclusive | 0.37 no | 0/75/25 | -0.7 no | -0.16 no | 50/50/0 | 0.2 inconclusive | -0.07 no | 50/50/0 | -0.5 no | 0.01 no | 75/25/0 |
| MOSEI, FactorCL | surprise | 100 % | 1.6 inconclusive | 0.16 no | 50/0/50 | 0.9 inconclusive | -0.28 no | 50/0/50 | -0.5 no | 0.02 no | 75/0/25 | 0.6 inconclusive | 0.25 no | 25/0/75 |
| MOSEI, FactorCL | disgust | 100 % | 1.0 yes | 0.52 yes | 0/75/25 | 0.5 inconclusive | -0.11 no | 75/0/25 | 0.3 inconclusive | 0.18 inconclusive | centroid | 0.3 inconclusive | 0.19 no | 75/0/25 |
| MOSEI, FactorCL | fear | 100 % | -0.1 no | 0.02 no | U1 | -0.0 no | -0.00 no | 50/25/25 | 0.8 inconclusive | 0.20 no | 75/0/25 | 1.5 yes | -0.06 inconclusive | 50/50/0 |
| MOSEI, FactorCL | sentiment | 5-10 % | -0.2 no | -0.29 no | 0/75/25 | 0.5 yes | 0.12 no | U1 | 0.3 inconclusive | 0.36 inconclusive | 75/25/0 | 1.9 yes | 0.68 yes | R |
| MOSEI, FactorCL | happy | 5-10 % | 0.6 yes | 0.22 no | 25/75/0 | 0.7 inconclusive | 0.13 no | 0/75/25 | -0.4 no | 0.05 no | 25/25/50 | 1.1 yes | 0.24 inconclusive | 75/25/0 |
| MOSEI, FactorCL | sad | 5-10 % | 0.3 inconclusive | -0.09 no | U1 | -0.0 no | -0.09 no | 25/0/75 | 0.3 inconclusive | 0.63 yes | R | 1.4 yes | 0.56 yes | 75/0/25 |
| MOSEI, FactorCL | anger | 5-10 % | 0.2 inconclusive | 0.20 no | 75/25/0 | -0.4 no | -0.16 no | U2 | 1.3 yes | 0.66 yes | R | 1.3 yes | 0.10 no | R |
| MOSEI, FactorCL | surprise | 5-10 % | 1.9 yes | 0.25 no | 25/0/75 | 1.4 yes | 0.03 no | 0/25/75 | 1.3 yes | 0.14 no | 0/25/75 | 1.1 yes | -0.09 no | 50/25/25 |
| MOSEI, FactorCL | disgust | 5-10 % | 0.2 inconclusive | 0.41 inconclusive | 25/0/75 | 0.3 inconclusive | 0.36 no | R | 1.2 yes | 0.65 yes | R | 2.4 yes | 0.64 yes | 75/0/25 |
| MOSEI, FactorCL | fear | 5-10 % | 0.5 inconclusive | -0.08 no | R | 0.1 inconclusive | 0.33 inconclusive | 75/0/25 | 5.3 yes | 0.79 yes | R | 4.5 yes | 0.72 yes | R |
| MOSEI, CoMM | sentiment | 100 % | 1.8 yes | 0.51 yes | U1 | 0.4 inconclusive | 0.24 inconclusive | 25/50/25 | 2.2 yes | 0.44 no | 50/0/50 | 3.4 yes | 0.54 yes | 50/0/50 |
| MOSEI, CoMM | happy | 100 % | 1.6 yes | 0.64 yes | 0/75/25 | 0.7 inconclusive | 0.03 no | 50/25/25 | 2.8 yes | 0.69 yes | 0/75/25 | 3.3 yes | 0.62 yes | centroid |
| MOSEI, CoMM | sad | 100 % | 1.4 yes | -0.06 no | 25/25/50 | -0.2 no | -0.12 no | 25/50/25 | 2.0 yes | 0.36 no | 25/0/75 | -0.1 no | 0.24 inconclusive | U2 |
| MOSEI, CoMM | anger | 100 % | -0.1 no | -0.14 no | 0/25/75 | -0.2 no | -0.17 no | 0/75/25 | 0.2 inconclusive | 0.31 no | 50/0/50 | 2.9 yes | 0.46 no | 0/50/50 |
| MOSEI, CoMM | surprise | 100 % | 0.2 inconclusive | -0.06 no | 25/75/0 | -0.4 no | -0.05 no | 50/50/0 | 1.0 inconclusive | 0.30 inconclusive | 75/0/25 | 2.0 yes | 0.53 yes | 50/0/50 |
| MOSEI, CoMM | disgust | 100 % | 0.4 inconclusive | 0.63 yes | 25/75/0 | -0.2 no | 0.01 no | 75/25/0 | 1.4 yes | -0.04 no | U1 | 2.0 yes | 0.27 no | 0/75/25 |
| MOSEI, CoMM | fear | 100 % | -0.1 no | -0.18 no | R | 1.2 yes | 0.15 no | 75/0/25 | -1.0 no | 0.22 no | 50/50/0 | 0.4 inconclusive | 0.18 no | 75/25/0 |
| MOSEI, CoMM | sentiment | 5-10 % | 0.9 yes | 0.76 yes | 25/0/75 | 0.3 inconclusive | 0.25 inconclusive | 25/0/75 | 4.6 yes | 0.68 yes | 25/25/50 | 4.9 yes | 0.73 yes | U2 |
| MOSEI, CoMM | happy | 5-10 % | 1.4 yes | 0.37 inconclusive | 0/25/75 | -0.8 no | -0.14 no | 25/0/75 | 2.2 yes | 0.49 no | 25/25/50 | 2.5 yes | 0.30 no | 25/0/75 |
| MOSEI, CoMM | sad | 5-10 % | -0.1 no | -0.13 no | 50/50/0 | 0.2 inconclusive | 0.04 no | 25/75/0 | 2.0 yes | 0.54 yes | 75/0/25 | 1.3 yes | 0.32 no | U2 |
| MOSEI, CoMM | anger | 5-10 % | -0.1 no | 0.10 no | 75/25/0 | -0.0 no | 0.11 no | 0/75/25 | 1.7 yes | 0.45 no | U2 | 2.5 yes | 0.40 inconclusive | 50/0/50 |
| MOSEI, CoMM | surprise | 5-10 % | 0.8 inconclusive | 0.13 no | U2 | -0.1 no | 0.41 inconclusive | U2 | 1.9 yes | 0.28 no | 0/25/75 | 2.2 yes | -0.04 inconclusive | 50/0/50 |
| MOSEI, CoMM | disgust | 5-10 % | -1.3 no | 0.50 yes | R | -0.3 no | 0.35 no | centroid | 3.1 yes | 0.78 yes | U2 | 4.2 yes | 0.71 yes | 50/0/50 |
| MOSEI, CoMM | fear | 5-10 % | -0.5 no | -0.31 no | 0/25/75 | 1.1 inconclusive | 0.20 no | 25/0/75 | 2.4 yes | 0.48 inconclusive | R | 4.0 yes | 0.77 yes | R |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 1.3 yes | 0.47 no | 0/75/25 | 0.6 yes | 0.42 no | 0/25/75 | 5.6 yes | 0.37 no | 50/25/25 | 5.2 yes | 0.41 no | centroid |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | -0.7 no | 0.22 no | centroid | 0.2 inconclusive | -0.15 no | 25/50/25 | 1.9 yes | 0.59 yes | 50/25/25 | 2.4 yes | 0.70 yes | R |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | -0.1 no | 0.15 no | 25/75/0 | 0.1 inconclusive | -0.27 no | 25/50/25 | -0.1 no | 0.20 no | 50/25/25 | -0.4 no | 0.05 inconclusive | 75/0/25 |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | -0.3 no | 0.90 yes | 25/0/75 | 0.1 inconclusive | 0.56 yes | 50/0/50 | 1.2 yes | 0.50 no | 75/0/25 | 1.7 yes | 0.28 inconclusive | 75/0/25 |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 1.9 yes | 0.42 no | 0/50/50 | 0.5 inconclusive | 0.09 no | 25/50/25 | 3.8 yes | 0.70 yes | 0/50/50 | 5.3 yes | 0.70 yes | 50/0/50 |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 1.0 inconclusive | 0.45 no | 50/0/50 | 0.4 inconclusive | -0.08 no | U2 | 5.6 yes | 0.73 yes | U2 | 5.9 yes | 0.80 yes | U2 |
| UR-FUNNY, own | humor | 100 % | 0.6 inconclusive | -0.01 no | U2 | -0.2 no | 0.19 no | 25/50/25 | -0.2 no | -0.14 no | 75/0/25 | 0.7 inconclusive | -0.14 no | U1 |
| UR-FUNNY, own | humor | 5-10 % | 0.1 inconclusive | 0.06 no | 0/50/50 | -0.1 no | -0.12 no | 25/50/25 | -0.4 no | 0.19 no | 0/75/25 | -0.0 no | -0.12 no | 25/50/25 |
| UR-FUNNY, FactorCL | humor | 100 % | 0.3 inconclusive | -0.07 no | 50/50/0 | 0.6 inconclusive | -0.18 no | R | 0.0 inconclusive | 0.17 no | centroid | -1.0 no | 0.25 no | 25/25/50 |
| UR-FUNNY, FactorCL | humor | 5-10 % | -0.5 no | -0.03 no | U2 | -0.2 no | 0.18 no | 0/25/75 | 0.9 inconclusive | 0.18 inconclusive | 75/0/25 | 1.0 inconclusive | 0.20 no | 75/0/25 |
| UR-FUNNY, CoMM | humor | 100 % | -0.0 no | -0.21 no | U1 | -1.3 no | -0.01 no | centroid | 1.6 inconclusive | 0.54 yes | 0/75/25 | 2.9 yes | 0.56 yes | 50/0/50 |
| UR-FUNNY, CoMM | humor | 5-10 % | -0.8 no | -0.08 no | U1 | -0.2 no | 0.36 no | 0/75/25 | 0.5 inconclusive | 0.26 no | 0/25/75 | 0.8 inconclusive | 0.22 no | 0/25/75 |
| MOSI, FactorCL | sentiment | 100 % | -0.5 no | -0.06 no | 0/50/50 | -1.9 no | 0.38 no | 0/25/75 | -0.8 no | 0.15 no | 0/75/25 | -1.0 no | -0.00 no | 0/75/25 |
| MOSI, FactorCL | sentiment | 5-10 % | 0.4 inconclusive | 0.54 yes | R | -1.4 no | 0.15 no | R | -1.2 no | 0.62 yes | 75/25/0 | -0.2 no | 0.73 yes | 75/25/0 |
| MOSI, CoMM | sentiment | 100 % | 2.6 yes | 0.43 inconclusive | U1 | 0.1 inconclusive | 0.34 no | U1 | 5.6 yes | 0.24 no | 25/75/0 | 1.7 inconclusive | -0.13 no | 25/0/75 |
| MOSI, CoMM | sentiment | 5-10 % | 0.5 inconclusive | 0.02 no | 25/25/50 | -0.9 no | -0.33 no | 25/50/25 | 1.6 inconclusive | 0.01 no | 50/25/25 | -0.9 no | 0.74 yes | R |
| MUsTARD, FactorCL | sarcasm | 100 % | 1.0 inconclusive | -0.10 no | 0/25/75 | 0.3 inconclusive | 0.11 no | 25/0/75 | -0.1 no | -0.20 no | U2 | 0.2 inconclusive | -0.10 no | centroid |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 0.9 inconclusive | 0.05 no | 50/25/25 | 0.1 inconclusive | 0.01 no | 50/25/25 | 1.1 inconclusive | 0.48 no | 50/0/50 | 2.7 yes | 0.20 no | centroid |
| MUsTARD, CoMM | sarcasm | 100 % | 5.4 yes | -0.15 no | R | -4.2 no | -0.29 no | 75/25/0 | 2.8 inconclusive | 0.09 no | 25/75/0 | 3.8 inconclusive | 0.01 no | centroid |
| MUsTARD, CoMM | sarcasm | 5-10 % | -0.0 no | 0.05 no | 50/25/25 | -0.3 no | -0.28 no | R | 0.9 inconclusive | -0.05 no | 50/50/0 | 1.5 inconclusive | 0.50 no | 75/25/0 |
