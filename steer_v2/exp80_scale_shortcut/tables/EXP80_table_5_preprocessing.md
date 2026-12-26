# Exp80: does the diversity between preferences survive scale control?

Linear probe on [h1, h2], 100 % of the labels, statistics and probe from training data, regularisation from validation (same grid for all). Span: best and worst preference chosen on the validation scores of two seeds, difference on the third. MM-IMDb: one preference for all genres.

## TriFeature, shape

| Preprocessing | A1 centroid | A1 selected | A1 span (seeds) | A1 rank correlation of seeds | 54E centroid | 54E selected | 54E span (seeds) | 54E rank correlation of seeds |
|---|---|---|---|---|---|---|---|---|
| none (g) | 99.9 | 99.7 | 0.0 (0.0, 0.0, 0.0) | 0.13 | 99.9 | 99.1 | 0.8 (0.7, 0.8, 0.9) | 0.67 |
| one global scale (g) | 100.0 | 99.9 | 0.0 (0.0, 0.0, 0.0) | 0.11 | 99.8 | 99.1 | 2.8 (4.4, 1.7, 2.4) | 0.87 |
| standardised (g) | 100.0 | 99.9 | 0.0 (0.0, 0.0, 0.0) | 0.22 | 99.8 | 98.7 | 0.8 (0.8, 0.2, 1.4) | 0.73 |
| L2 (h) | 99.9 | 99.9 | 0.0 (0.0, 0.0, 0.0) | 0.23 | 99.6 | 99.4 | 2.3 (2.7, 2.0, 2.2) | 0.74 |
| centred, one global scale (h) | 99.9 | 99.9 | 0.0 (0.0, 0.0, 0.0) | -0.05 | 99.7 | 99.5 | 3.3 (4.0, 3.2, 2.6) | 0.60 |
| standardised (h) | 99.9 | 99.8 | 0.0 (0.0, 0.0, 0.0) | -0.09 | 99.7 | 99.4 | 2.3 (3.4, 2.2, 1.5) | 0.77 |

## TriFeature, deformation

| Preprocessing | A1 centroid | A1 selected | A1 span (seeds) | A1 rank correlation of seeds | 54E centroid | 54E selected | 54E span (seeds) | 54E rank correlation of seeds |
|---|---|---|---|---|---|---|---|---|
| none (g) | 70.2 | 70.0 | 3.6 (2.5, 3.7, 4.6) | 0.69 | 66.8 | 71.7 | 38.8 (38.9, 39.1, 38.5) | 0.98 |
| one global scale (g) | 72.0 | 71.6 | 2.6 (2.7, 2.7, 2.6) | 0.38 | 71.3 | 73.7 | 40.4 (42.3, 38.9, 40.1) | 0.89 |
| standardised (g) | 71.7 | 72.3 | 3.1 (2.8, 3.1, 3.4) | 0.55 | 70.3 | 72.5 | 37.8 (39.1, 37.9, 36.3) | 0.95 |
| L2 (h) | 72.2 | 72.1 | 2.9 (3.0, 3.1, 2.7) | 0.43 | 71.0 | 72.1 | 38.4 (41.1, 38.8, 35.4) | 0.94 |
| centred, one global scale (h) | 72.2 | 72.3 | 3.4 (4.2, 3.6, 2.4) | 0.55 | 71.4 | 71.8 | 34.5 (35.4, 33.3, 34.8) | 0.89 |
| standardised (h) | 72.1 | 72.1 | 4.0 (6.5, 1.9, 3.6) | 0.37 | 70.6 | 72.7 | 34.3 (34.4, 33.9, 34.6) | 0.95 |

## TriFeature, texture

| Preprocessing | A1 centroid | A1 selected | A1 span (seeds) | A1 rank correlation of seeds | 54E centroid | 54E selected | 54E span (seeds) | 54E rank correlation of seeds |
|---|---|---|---|---|---|---|---|---|
| none (g) | 70.3 | 71.6 | 6.0 (4.7, 5.9, 7.3) | 0.67 | 68.5 | 73.5 | 44.0 (42.3, 44.6, 45.0) | 0.97 |
| one global scale (g) | 67.2 | 67.4 | 6.0 (4.4, 2.4, 11.3) | 0.81 | 64.1 | 71.6 | 45.0 (46.8, 45.0, 43.2) | 0.99 |
| standardised (g) | 67.9 | 67.5 | 5.2 (3.9, 3.6, 8.2) | 0.52 | 64.5 | 70.1 | 42.5 (44.8, 44.2, 38.5) | 0.92 |
| L2 (h) | 67.6 | 68.4 | 6.4 (8.2, 3.5, 7.5) | 0.72 | 62.4 | 70.2 | 44.4 (44.3, 47.5, 41.5) | 0.98 |
| centred, one global scale (h) | 67.7 | 68.5 | 6.0 (6.3, 4.0, 7.6) | 0.69 | 63.7 | 71.3 | 44.8 (44.7, 48.9, 40.8) | 0.96 |
| standardised (h) | 66.9 | 68.6 | 5.0 (6.8, 5.0, 3.3) | 0.26 | 64.0 | 71.4 | 44.1 (46.1, 43.7, 42.4) | 0.96 |

## MM-IMDb, mean AP of the genres

| Preprocessing | A1 centroid | A1 selected | A1 span (seeds) | A1 rank correlation of seeds | 54E centroid | 54E selected | 54E span (seeds) | 54E rank correlation of seeds |
|---|---|---|---|---|---|---|---|---|
| none (g) | 62.7 | 63.0 | 0.8 (0.7, 0.9, 0.7) | 0.99 | 59.3 | 61.1 | 6.3 (6.5, 5.4, 7.0) | 0.78 |
| one global scale (g) | 62.8 | 63.1 | 0.9 (0.8, 1.0, 1.1) | 0.99 | 59.2 | 61.0 | 6.5 (6.8, 5.6, 7.2) | 0.67 |
| standardised (g) | 62.8 | 63.2 | 0.9 (0.9, 1.0, 0.9) | 0.98 | 60.4 | 61.1 | 2.5 (0.7, 3.1, 3.7) | 0.81 |
| L2 (h) | 62.8 | 63.1 | 0.9 (0.8, 1.0, 1.1) | 0.99 | 59.1 | 60.9 | 6.6 (6.8, 5.6, 7.2) | 0.66 |
| centred, one global scale (h) | 62.8 | 63.2 | 1.1 (1.0, 1.1, 1.2) | 0.97 | 60.4 | 61.1 | 3.2 (1.9, 3.8, 4.1) | 0.73 |
| standardised (h) | 62.8 | 63.2 | 0.9 (0.9, 1.0, 0.9) | 0.98 | 60.3 | 61.2 | 3.2 (2.6, 3.1, 3.8) | 0.78 |

## AV-MNIST, digit

| Preprocessing | A1 centroid | A1 selected | A1 span (seeds) | A1 rank correlation of seeds | 54E centroid | 54E selected | 54E span (seeds) | 54E rank correlation of seeds |
|---|---|---|---|---|---|---|---|---|
| none (g) | 70.1 | 70.3 | 0.1 (0.0, -0.0, 0.3) | -0.06 | 70.0 | 70.6 | 1.8 (1.2, 2.6, 1.5) | 0.62 |
| one global scale (g) | 70.2 | 70.3 | 0.1 (-0.0, -0.2, 0.5) | -0.06 | 70.1 | 70.7 | 1.7 (1.0, 2.5, 1.7) | 0.63 |
| standardised (g) | 70.2 | 70.3 | 0.2 (0.2, -0.0, 0.4) | -0.14 | 70.0 | 70.6 | 1.8 (1.3, 2.6, 1.5) | 0.67 |
| L2 (h) | 70.0 | 70.2 | 0.5 (0.6, -0.1, 1.0) | 0.15 | 70.0 | 70.3 | 2.0 (1.6, 2.7, 1.6) | 0.66 |
| centred, one global scale (h) | 70.1 | 70.2 | 0.5 (0.5, -0.1, 1.0) | 0.25 | 70.0 | 70.3 | 1.8 (1.3, 2.7, 1.6) | 0.65 |
| standardised (h) | 70.0 | 70.0 | 0.5 (0.6, 0.0, 0.9) | 0.14 | 70.0 | 70.3 | 2.0 (1.6, 2.7, 1.7) | 0.66 |

## TriFeature, 200 test images

| Label | Preprocessing | A1 centroid | A1 selected | A1 span (seeds) | 54E centroid | 54E selected | 54E span (seeds) |
|---|---|---|---|---|---|---|---|
| shape | none (g) | 100.0 | 100.0 | 0.0 (0.0, 0.0, 0.0) | 100.0 | 99.5 | 1.0 (0.0, 2.0, 1.0) |
| shape | one global scale (g) | 100.0 | 99.8 | 0.0 (0.0, 0.0, 0.0) | 99.8 | 99.0 | 1.8 (1.5, 2.0, 2.0) |
| shape | standardised (g) | 99.8 | 99.7 | 0.0 (0.0, 0.0, 0.0) | 99.7 | 99.2 | 1.8 (0.0, 3.5, 2.0) |
| shape | L2 (h) | 99.7 | 99.7 | 0.0 (0.0, 0.0, 0.0) | 99.7 | 99.5 | 3.0 (4.0, 4.0, 1.0) |
| shape | centred, one global scale (h) | 99.7 | 99.8 | 0.0 (0.0, 0.0, 0.0) | 99.7 | 98.8 | 3.3 (3.0, 5.0, 2.0) |
| shape | standardised (h) | 99.8 | 99.5 | 0.0 (0.0, 0.0, 0.0) | 99.7 | 99.5 | 2.7 (1.5, 4.5, 2.0) |
| deformation | none (g) | 69.8 | 70.5 | 3.7 (-0.5, 3.5, 8.0) | 68.3 | 73.3 | 38.8 (36.0, 44.5, 36.0) |
| deformation | one global scale (g) | 73.5 | 73.5 | 4.8 (6.0, 4.5, 4.0) | 71.8 | 74.0 | 37.0 (42.5, 35.5, 33.0) |
| deformation | standardised (g) | 71.3 | 73.7 | 3.8 (7.0, 2.0, 2.5) | 72.5 | 73.0 | 37.7 (41.0, 40.0, 32.0) |
| deformation | L2 (h) | 73.3 | 71.8 | 2.8 (5.5, 2.0, 1.0) | 72.2 | 72.0 | 37.0 (41.0, 38.0, 32.0) |
| deformation | centred, one global scale (h) | 72.0 | 72.8 | 4.7 (7.0, 5.5, 1.5) | 73.0 | 71.7 | 31.5 (30.5, 32.0, 32.0) |
| deformation | standardised (h) | 73.0 | 72.7 | 6.5 (11.0, 4.5, 4.0) | 73.2 | 73.0 | 33.2 (31.0, 38.5, 30.0) |
| texture | none (g) | 69.8 | 70.8 | 10.5 (10.5, 11.0, 10.0) | 67.0 | 70.3 | 43.8 (46.5, 40.5, 44.5) |
| texture | one global scale (g) | 63.0 | 66.0 | 9.0 (7.0, 8.5, 11.5) | 64.0 | 69.2 | 42.5 (43.0, 38.5, 46.0) |
| texture | standardised (g) | 64.2 | 66.0 | 8.8 (4.5, 9.5, 12.5) | 64.3 | 66.5 | 40.3 (46.5, 37.5, 37.0) |
| texture | L2 (h) | 64.5 | 65.7 | 7.0 (7.5, 3.5, 10.0) | 60.7 | 67.2 | 44.3 (51.5, 43.5, 38.0) |
| texture | centred, one global scale (h) | 64.2 | 65.7 | 5.7 (5.5, 3.0, 8.5) | 61.8 | 68.3 | 41.3 (41.5, 43.5, 39.0) |
| texture | standardised (h) | 63.7 | 64.0 | 2.0 (4.5, -4.0, 5.5) | 63.7 | 69.8 | 43.3 (50.5, 41.0, 38.5) |


