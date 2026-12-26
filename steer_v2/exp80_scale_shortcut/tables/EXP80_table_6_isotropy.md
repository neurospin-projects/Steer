# Exp80: isotropic or selective?

Outputs after normalisation, held-out samples. For every principal direction of the centroid: variance at the preference / variance at the centroid. Geometric mean = overall contraction; spread = standard deviation of the logarithm (0 = isotropic, noise from two halves of the data). CKA: 1 = same representation up to rotation and one global scale.

| Dataset | Model | Encoder | Mean ratio, R | U1 | U2 | Spread, R | U1 | U2 | Mean spread, 15 preferences (seeds) | Noise | CKA with the centroid, R | U1 | U2 | Smallest CKA, 4 preferences |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | A1 | 1 | 0.979 | 0.998 | 0.992 | 0.09 | 0.04 | 0.05 | 0.03 (0.03, 0.04, 0.03) | 0.05 | 0.96 | 0.99 | 0.99 | 0.91 |
| TriFeature | A1 | 2 | 0.979 | 0.962 | 0.981 | 0.16 | 0.12 | 0.12 | 0.08 (0.08, 0.08, 0.07) | 0.04 | 0.96 | 0.98 | 0.98 | 0.92 |
| TriFeature | 54E | 1 | 0.040 | 1.078 | 0.115 | 1.56 | 0.28 | 0.83 | 0.74 (0.90, 0.72, 0.62) | 0.05 | 0.09 | 0.90 | 0.14 | 0.01 |
| TriFeature | 54E | 2 | 0.004 | 0.092 | 1.279 | 1.99 | 0.82 | 0.83 | 1.07 (1.18, 1.18, 0.85) | 0.03 | 0.25 | 0.36 | 0.86 | 0.00 |
| MM-IMDb | A1 | 1 | 0.996 | 1.002 | 0.998 | 0.04 | 0.03 | 0.01 | 0.02 (0.01, 0.02, 0.02) | 0.03 | 1.00 | 1.00 | 1.00 | 0.99 |
| MM-IMDb | A1 | 2 | 0.991 | 0.966 | 0.772 | 0.33 | 0.38 | 0.24 | 0.21 (0.21, 0.21, 0.21) | 0.03 | 0.92 | 0.89 | 0.80 | 0.59 |
| MM-IMDb | 54E | 1 | 0.000 | 1.027 | 0.183 | 1.80 | 0.73 | 0.68 | 1.03 (1.26, 0.90, 0.94) | 0.03 | 0.17 | 0.39 | 0.28 | 0.06 |
| MM-IMDb | 54E | 2 | 0.063 | 1.839 | 6.416 | 1.35 | 0.96 | 0.73 | 0.89 (0.96, 1.00, 0.70) | 0.03 | 0.75 | 0.73 | 0.27 | 0.01 |
| AV-MNIST | A1 | 1 | 0.980 | 1.000 | 0.993 | 0.10 | 0.04 | 0.07 | 0.04 (0.05, 0.03, 0.04) | 0.03 | 0.99 | 1.00 | 0.99 | 0.96 |
| AV-MNIST | A1 | 2 | 0.995 | 1.001 | 0.997 | 0.08 | 0.03 | 0.05 | 0.03 (0.03, 0.03, 0.03) | 0.02 | 0.98 | 0.99 | 0.98 | 0.93 |
| AV-MNIST | 54E | 1 | 0.033 | 20.379 | 23.886 | 0.84 | 0.61 | 0.62 | 0.48 (0.39, 0.49, 0.57) | 0.03 | 0.72 | 0.38 | 0.44 | 0.08 |
| AV-MNIST | 54E | 2 | 0.018 | 8.823 | 45.682 | 1.42 | 0.51 | 0.64 | 0.65 (0.68, 0.51, 0.75) | 0.02 | 0.79 | 0.73 | 0.26 | 0.04 |

## TriFeature, encoder 1: share of the variance explained by each label

| Model | Label | Share at centroid, % | Share at R, % | Share at U1, % | Share at U2, % | Label variance, R / centroid | Label variance, U1 / centroid | Label variance, U2 / centroid |
|---|---|---|---|---|---|---|---|---|
| A1 | shape | 37.7 | 47.6 | 34.3 | 33.4 | 1.2 | 0.91 | 0.88 |
| A1 | deformation | 15.3 | 11.9 | 16.2 | 17.0 | 0.77 | 1.1 | 1.1 |
| A1 | texture | -0.2 | -0.2 | -0.2 | -0.2 | – | – | – |
| 54E | shape | 11.0 | 99.8 | 1.9 | 69.6 | 0.64 | 0.19 | 1.1 |
| 54E | deformation | 24.4 | -0.3 | 24.4 | 2.2 | 0 | 1.1 | 0.016 |
| 54E | texture | -0.1 | -0.3 | -0.1 | -0.2 | – | – | – |

## TriFeature, encoder 2: share of the variance explained by each label

| Model | Label | Share at centroid, % | Share at R, % | Share at U1, % | Share at U2, % | Label variance, R / centroid | Label variance, U1 / centroid | Label variance, U2 / centroid |
|---|---|---|---|---|---|---|---|---|
| A1 | shape | 29.5 | 37.9 | 25.4 | 23.6 | 1.3 | 0.83 | 0.79 |
| A1 | deformation | -0.2 | -0.2 | -0.2 | -0.2 | – | – | – |
| A1 | texture | 28.9 | 23.0 | 33.1 | 33.0 | 0.79 | 1.1 | 1.1 |
| 54E | shape | 21.9 | 100.0 | 64.8 | 0.1 | 0.1 | 0.42 | 0 |
| 54E | deformation | -0.2 | -0.3 | -0.2 | -0.2 | – | – | – |
| 54E | texture | 42.7 | -0.3 | 10.5 | 64.4 | 0 | 0.033 | 2.4 |

## MM-IMDb, encoder 1: share of the variance explained by each label

| Model | Label | Share at centroid, % | Share at R, % | Share at U1, % | Share at U2, % | Label variance, R / centroid | Label variance, U1 / centroid | Label variance, U2 / centroid |
|---|---|---|---|---|---|---|---|---|
| A1 | genres | 7.4 | 7.4 | 7.4 | 7.5 | 0.99 | 1 | 1 |
| 54E | genres | 4.9 | 48.5 | 2.0 | 20.6 | 0.049 | 0.52 | 1 |

## MM-IMDb, encoder 2: share of the variance explained by each label

| Model | Label | Share at centroid, % | Share at R, % | Share at U1, % | Share at U2, % | Label variance, R / centroid | Label variance, U1 / centroid | Label variance, U2 / centroid |
|---|---|---|---|---|---|---|---|---|
| A1 | genres | 4.3 | 4.0 | 4.2 | 5.1 | 0.96 | 0.99 | 0.95 |
| 54E | genres | 15.7 | 42.7 | 25.5 | 1.2 | 0.36 | 3.8 | 0.59 |

## AV-MNIST, encoder 1: share of the variance explained by each label

| Model | Label | Share at centroid, % | Share at R, % | Share at U1, % | Share at U2, % | Label variance, R / centroid | Label variance, U1 / centroid | Label variance, U2 / centroid |
|---|---|---|---|---|---|---|---|---|
| A1 | digit | 30.9 | 34.3 | 29.4 | 28.9 | 1.1 | 0.95 | 0.93 |
| 54E | digit | 49.1 | 79.7 | 13.0 | 18.1 | 0.072 | 14 | 19 |

## AV-MNIST, encoder 2: share of the variance explained by each label

| Model | Label | Share at centroid, % | Share at R, % | Share at U1, % | Share at U2, % | Label variance, R / centroid | Label variance, U1 / centroid | Label variance, U2 / centroid |
|---|---|---|---|---|---|---|---|---|
| A1 | digit | 3.6 | 3.7 | 3.4 | 3.4 | 1 | 0.97 | 0.96 |
| 54E | digit | 6.5 | 10.9 | 4.0 | 1.6 | 0.064 | 5.8 | 15 |


