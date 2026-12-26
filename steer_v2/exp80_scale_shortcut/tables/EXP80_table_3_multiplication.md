# Exp80: effect of a multiplication on penalty, losses and predictions

Held-out pairs, mean of three seeds. Penalty without gamma, mean of the two encoders. Probes on [h1, h2] at the centroid, 100 % of the labels; '=': identical by construction, checked for penalty and losses.

## TriFeature, A1

| Version | Factor | Penalty at R / own U / centroid, bandwidth kept | bandwidth recomputed | L_R / L_U1 / L_U2 at the centroid, trained heads | the same, head undoes the change | Same probe | New probe, standardised | New probe, not standardised |
|---|---|---|---|---|---|---|---|---|
| a. |g| multiplied, then normalised (the trained network) | 1.0 | 0.812 / 0.122 / 0.333 | 0.812 / 0.122 / 0.333 | 2.40 / 0.82 / 0.20 | 2.40 / 0.82 / 0.20 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.5 | 0.812 / 0.122 / 0.333 | 0.812 / 0.122 / 0.333 | 2.40 / 0.82 / 0.20 | 2.40 / 0.82 / 0.20 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.1 | 0.812 / 0.122 / 0.333 | 0.812 / 0.122 / 0.333 | 2.40 / 0.82 / 0.20 | 2.40 / 0.82 / 0.20 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.01 | 0.812 / 0.122 / 0.333 | 0.812 / 0.122 / 0.333 | 2.40 / 0.82 / 0.20 | 2.40 / 0.82 / 0.20 | = | = | = |
| b. h multiplied, not renormalised (hypothetical) | 1.0 | 0.812 / 0.122 / 0.333 | 0.812 / 0.122 / 0.333 | 2.40 / 0.82 / 0.20 | 2.40 / 0.82 / 0.20 | 99.9 / 72.1 / 66.9 | 99.9 / 72.1 / 66.9 | 99.9 / 72.2 / 67.6 |
| b. h multiplied, not renormalised (hypothetical) | 0.5 | 0.919 / 0.054 / 0.333 | 0.935 / 0.043 / 0.333 | 2.87 / 3.26 / 2.58 | 2.40 / 0.82 / 0.20 | 96.1 / 33.2 / 43.7 | 99.9 / 72.1 / 66.9 | 99.9 / 71.8 / 66.9 |
| b. h multiplied, not renormalised (hypothetical) | 0.1 | 0.989 / 0.008 / 0.333 | 0.942 / 0.038 / 0.333 | 4.73 / 5.32 / 5.22 | 2.40 / 0.82 / 0.20 | 17.2 / 10.0 / 18.3 | 99.9 / 72.1 / 66.9 | 99.9 / 71.1 / 67.3 |
| b. h multiplied, not renormalised (hypothetical) | 0.01 | 1.000 / 0.000 / 0.333 | 0.942 / 0.038 / 0.333 | 4.85 / 5.54 / 5.54 | 2.40 / 0.82 / 0.20 | 6.7 / 10.0 / 10.0 | 99.9 / 72.1 / 66.9 | 100.0 / 71.1 / 67.3 |
| c. distance to the mean multiplied | 1.0 | 0.812 / 0.122 / 0.333 | 0.812 / 0.122 / 0.333 | 2.40 / 0.82 / 0.20 | 2.40 / 0.82 / 0.20 | 99.9 / 72.1 / 66.9 | 99.9 / 72.1 / 66.9 | 99.9 / 72.2 / 67.6 |
| c. distance to the mean multiplied | 0.5 | 0.763 / 0.159 / 0.333 | 0.790 / 0.141 / 0.333 | 3.19 / 1.84 / 0.69 | 2.40 / 0.83 / 0.20 | 95.2 / 42.5 / 30.6 | 99.8 / 72.3 / 66.8 | 99.9 / 72.6 / 67.5 |
| c. distance to the mean multiplied | 0.1 | 0.667 / 0.231 / 0.333 | 0.851 / 0.099 / 0.333 | 4.79 / 5.09 / 4.82 | 2.48 / 0.84 / 0.21 | 21.4 / 17.9 / 10.1 | 99.8 / 71.1 / 66.0 | 99.7 / 71.7 / 66.8 |
| c. distance to the mean multiplied | 0.01 | 0.652 / 0.242 / 0.333 | 0.863 / 0.090 / 0.333 | 4.85 / 5.54 / 5.53 | 2.53 / 0.85 / 0.22 | 6.7 / 10.0 / 10.0 | 99.8 / 71.5 / 65.6 | 99.7 / 71.4 / 65.1 |

## TriFeature, 54E

| Version | Factor | Penalty at R / own U / centroid, bandwidth kept | bandwidth recomputed | L_R / L_U1 / L_U2 at the centroid, trained heads | the same, head undoes the change | Same probe | New probe, standardised | New probe, not standardised |
|---|---|---|---|---|---|---|---|---|
| a. |g| multiplied, then normalised (the trained network) | 1.0 | 0.043 / 0.002 / 0.333 | 0.043 / 0.002 / 0.333 | 2.47 / 1.09 / 0.42 | 2.47 / 1.09 / 0.42 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.5 | 0.043 / 0.002 / 0.333 | 0.043 / 0.002 / 0.333 | 2.47 / 1.09 / 0.42 | 2.47 / 1.09 / 0.42 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.1 | 0.043 / 0.002 / 0.333 | 0.043 / 0.002 / 0.333 | 2.47 / 1.09 / 0.42 | 2.47 / 1.09 / 0.42 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.01 | 0.043 / 0.002 / 0.333 | 0.043 / 0.002 / 0.333 | 2.47 / 1.09 / 0.42 | 2.47 / 1.09 / 0.42 | = | = | = |
| b. h multiplied, not renormalised (hypothetical) | 1.0 | 0.043 / 0.002 / 0.333 | 0.043 / 0.002 / 0.333 | 2.47 / 1.09 / 0.42 | 2.47 / 1.09 / 0.42 | 99.7 / 70.6 / 64.0 | 99.7 / 70.6 / 64.0 | 99.6 / 71.0 / 62.4 |
| b. h multiplied, not renormalised (hypothetical) | 0.5 | 0.956 / 0.002 / 0.333 | 0.895 / 0.001 / 0.333 | 2.73 / 2.56 / 2.83 | 2.47 / 1.09 / 0.42 | 75.5 / 52.2 / 39.1 | 99.7 / 70.6 / 64.0 | 99.7 / 70.9 / 63.3 |
| b. h multiplied, not renormalised (hypothetical) | 0.1 | 0.998 / 0.000 / 0.333 | 0.904 / 0.001 / 0.333 | 4.52 / 5.27 / 5.27 | 2.47 / 1.09 / 0.42 | 7.8 / 17.1 / 16.1 | 99.7 / 70.6 / 64.0 | 99.7 / 70.3 / 62.7 |
| b. h multiplied, not renormalised (hypothetical) | 0.01 | 1.000 / 0.000 / 0.333 | 0.904 / 0.001 / 0.333 | 4.85 / 5.54 / 5.54 | 2.47 / 1.09 / 0.42 | 6.7 / 13.3 / 10.0 | 99.7 / 70.6 / 64.0 | 99.7 / 70.3 / 63.0 |
| c. distance to the mean multiplied | 1.0 | 0.043 / 0.002 / 0.333 | 0.043 / 0.002 / 0.333 | 2.47 / 1.09 / 0.42 | 2.47 / 1.09 / 0.42 | 99.7 / 70.6 / 64.0 | 99.7 / 70.6 / 64.0 | 99.6 / 71.0 / 62.4 |
| c. distance to the mean multiplied | 0.5 | 0.042 / 0.003 / 0.333 | 0.043 / 0.002 / 0.333 | 2.87 / 1.47 / 1.03 | 2.48 / 1.10 / 0.42 | 92.7 / 58.3 / 33.6 | 99.7 / 71.4 / 63.9 | 99.7 / 71.7 / 61.8 |
| c. distance to the mean multiplied | 0.1 | 0.042 / 0.007 / 0.333 | 0.043 / 0.003 / 0.333 | 4.63 / 4.80 / 4.99 | 2.55 / 1.15 / 0.43 | 13.8 / 18.0 / 10.0 | 99.9 / 71.3 / 62.8 | 99.2 / 70.5 / 60.6 |
| c. distance to the mean multiplied | 0.01 | 0.036 / 0.009 / 0.333 | 0.043 / 0.002 / 0.333 | 4.85 / 5.53 / 5.53 | 2.58 / 1.17 / 0.44 | 6.7 / 10.0 / 10.0 | 99.9 / 71.2 / 62.8 | 99.3 / 71.9 / 58.8 |

## MM-IMDb, A1

| Version | Factor | Penalty at R / own U / centroid, bandwidth kept | bandwidth recomputed | L_R / L_U1 / L_U2 at the centroid, trained heads | the same, head undoes the change | Same probe | New probe, standardised | New probe, not standardised |
|---|---|---|---|---|---|---|---|---|
| a. |g| multiplied, then normalised (the trained network) | 1.0 | 0.995 / 0.006 / 0.333 | 0.995 / 0.006 / 0.333 | 3.73 / 0.73 / 0.07 | 3.73 / 0.73 / 0.07 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.5 | 0.995 / 0.006 / 0.333 | 0.995 / 0.006 / 0.333 | 3.73 / 0.73 / 0.07 | 3.73 / 0.73 / 0.07 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.1 | 0.995 / 0.006 / 0.333 | 0.995 / 0.006 / 0.333 | 3.73 / 0.73 / 0.07 | 3.73 / 0.73 / 0.07 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.01 | 0.995 / 0.006 / 0.333 | 0.995 / 0.006 / 0.333 | 3.73 / 0.73 / 0.07 | 3.73 / 0.73 / 0.07 | = | = | = |
| b. h multiplied, not renormalised (hypothetical) | 1.0 | 0.995 / 0.006 / 0.333 | 0.995 / 0.006 / 0.333 | 3.73 / 0.73 / 0.07 | 3.73 / 0.73 / 0.07 | 62.8 | 62.8 | 62.8 |
| b. h multiplied, not renormalised (hypothetical) | 0.5 | 0.996 / 0.004 / 0.333 | 0.997 / 0.003 / 0.333 | 3.69 / 0.95 / 0.19 | 3.73 / 0.73 / 0.07 | 62.8 | 62.8 | 62.3 |
| b. h multiplied, not renormalised (hypothetical) | 0.1 | 0.999 / 0.001 / 0.333 | 0.997 / 0.003 / 0.333 | 4.10 / 4.36 / 4.21 | 3.73 / 0.73 / 0.07 | 62.8 | 62.8 | 62.8 |
| b. h multiplied, not renormalised (hypothetical) | 0.01 | 1.000 / 0.000 / 0.333 | 0.997 / 0.003 / 0.333 | 4.16 / 4.84 / 4.84 | 3.73 / 0.73 / 0.07 | 62.8 | 62.8 | 60.1 |
| c. distance to the mean multiplied | 1.0 | 0.995 / 0.006 / 0.333 | 0.995 / 0.006 / 0.333 | 3.73 / 0.73 / 0.07 | 3.73 / 0.73 / 0.07 | 62.8 | 62.8 | 62.8 |
| c. distance to the mean multiplied | 0.5 | 0.992 / 0.010 / 0.333 | 0.992 / 0.010 / 0.333 | 3.75 / 0.79 / 0.10 | 3.74 / 0.72 / 0.07 | 62.7 | 62.7 | 62.7 |
| c. distance to the mean multiplied | 0.1 | 0.982 / 0.019 / 0.333 | 0.991 / 0.010 / 0.333 | 4.09 / 3.50 / 2.76 | 3.74 / 0.73 / 0.08 | 62.5 | 62.7 | 62.6 |
| c. distance to the mean multiplied | 0.01 | 0.978 / 0.022 / 0.333 | 0.994 / 0.008 / 0.333 | 4.16 / 4.83 / 4.82 | 3.74 / 0.73 / 0.08 | 62.5 | 62.7 | 62.7 |

## MM-IMDb, 54E

| Version | Factor | Penalty at R / own U / centroid, bandwidth kept | bandwidth recomputed | L_R / L_U1 / L_U2 at the centroid, trained heads | the same, head undoes the change | Same probe | New probe, standardised | New probe, not standardised |
|---|---|---|---|---|---|---|---|---|
| a. |g| multiplied, then normalised (the trained network) | 1.0 | 0.802 / 0.001 / 0.333 | 0.802 / 0.001 / 0.333 | 3.69 / 0.76 / 0.08 | 3.69 / 0.76 / 0.08 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.5 | 0.802 / 0.001 / 0.333 | 0.802 / 0.001 / 0.333 | 3.69 / 0.76 / 0.08 | 3.69 / 0.76 / 0.08 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.1 | 0.802 / 0.001 / 0.333 | 0.802 / 0.001 / 0.333 | 3.69 / 0.76 / 0.08 | 3.69 / 0.76 / 0.08 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.01 | 0.802 / 0.001 / 0.333 | 0.802 / 0.001 / 0.333 | 3.69 / 0.76 / 0.08 | 3.69 / 0.76 / 0.08 | = | = | = |
| b. h multiplied, not renormalised (hypothetical) | 1.0 | 0.802 / 0.001 / 0.333 | 0.802 / 0.001 / 0.333 | 3.69 / 0.76 / 0.08 | 3.69 / 0.76 / 0.08 | 60.3 | 60.3 | 59.1 |
| b. h multiplied, not renormalised (hypothetical) | 0.5 | 0.987 / 0.000 / 0.333 | 0.979 / 0.000 / 0.333 | 3.61 / 0.92 / 1.21 | 3.69 / 0.76 / 0.08 | 60.3 | 60.3 | 59.2 |
| b. h multiplied, not renormalised (hypothetical) | 0.1 | 0.999 / -0.000 / 0.333 | 0.980 / 0.000 / 0.333 | 4.07 / 3.49 / 4.67 | 3.69 / 0.76 / 0.08 | 60.3 | 60.3 | 59.1 |
| b. h multiplied, not renormalised (hypothetical) | 0.01 | 1.000 / -0.000 / 0.333 | 0.980 / 0.000 / 0.333 | 4.16 / 4.82 / 4.84 | 3.69 / 0.76 / 0.08 | 60.3 | 60.3 | 59.1 |
| c. distance to the mean multiplied | 1.0 | 0.802 / 0.001 / 0.333 | 0.802 / 0.001 / 0.333 | 3.69 / 0.76 / 0.08 | 3.69 / 0.76 / 0.08 | 60.3 | 60.3 | 59.1 |
| c. distance to the mean multiplied | 0.5 | 0.778 / 0.001 / 0.333 | 0.802 / 0.001 / 0.333 | 3.69 / 0.78 / 0.15 | 3.69 / 0.76 / 0.08 | 58.4 | 59.9 | 57.5 |
| c. distance to the mean multiplied | 0.1 | 0.758 / 0.002 / 0.333 | 0.802 / 0.001 / 0.333 | 4.09 / 1.76 / 3.61 | 3.69 / 0.77 / 0.08 | 55.0 | 60.2 | 54.8 |
| c. distance to the mean multiplied | 0.01 | 0.574 / 0.002 / 0.332 | 0.801 / 0.001 / 0.333 | 4.16 / 4.72 / 4.83 | 3.69 / 0.78 / 0.08 | 54.8 | 60.3 | 54.7 |

## AV-MNIST, A1

| Version | Factor | Penalty at R / own U / centroid, bandwidth kept | bandwidth recomputed | L_R / L_U1 / L_U2 at the centroid, trained heads | the same, head undoes the change | Same probe | New probe, standardised | New probe, not standardised |
|---|---|---|---|---|---|---|---|---|
| a. |g| multiplied, then normalised (the trained network) | 1.0 | 0.989 / 0.010 / 0.333 | 0.989 / 0.010 / 0.333 | 4.77 / 0.24 / 0.45 | 4.77 / 0.24 / 0.45 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.5 | 0.989 / 0.010 / 0.333 | 0.989 / 0.010 / 0.333 | 4.77 / 0.24 / 0.45 | 4.77 / 0.24 / 0.45 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.1 | 0.989 / 0.010 / 0.333 | 0.989 / 0.010 / 0.333 | 4.77 / 0.24 / 0.45 | 4.77 / 0.24 / 0.45 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.01 | 0.989 / 0.010 / 0.333 | 0.989 / 0.010 / 0.333 | 4.77 / 0.24 / 0.45 | 4.77 / 0.24 / 0.45 | = | = | = |
| b. h multiplied, not renormalised (hypothetical) | 1.0 | 0.989 / 0.010 / 0.333 | 0.989 / 0.010 / 0.333 | 4.77 / 0.24 / 0.45 | 4.77 / 0.24 / 0.45 | 70.0 | 70.0 | 70.0 |
| b. h multiplied, not renormalised (hypothetical) | 0.5 | 0.995 / 0.005 / 0.333 | 0.995 / 0.004 / 0.333 | 4.79 / 3.85 / 2.49 | 4.77 / 0.24 / 0.45 | 57.1 | 70.0 | 70.0 |
| b. h multiplied, not renormalised (hypothetical) | 0.1 | 0.999 / 0.001 / 0.333 | 0.996 / 0.004 / 0.333 | 4.85 / 5.36 / 5.38 | 4.77 / 0.24 / 0.45 | 20.1 | 70.0 | 70.0 |
| b. h multiplied, not renormalised (hypothetical) | 0.01 | 1.000 / 0.000 / 0.333 | 0.996 / 0.004 / 0.333 | 4.85 / 5.54 / 5.54 | 4.77 / 0.24 / 0.45 | 10.8 | 70.0 | 70.0 |
| c. distance to the mean multiplied | 1.0 | 0.989 / 0.010 / 0.333 | 0.989 / 0.010 / 0.333 | 4.77 / 0.24 / 0.45 | 4.77 / 0.24 / 0.45 | 70.0 | 70.0 | 70.0 |
| c. distance to the mean multiplied | 0.5 | 0.986 / 0.013 / 0.333 | 0.987 / 0.012 / 0.333 | 4.78 / 0.75 / 0.54 | 4.77 / 0.24 / 0.45 | 46.6 | 70.0 | 70.0 |
| c. distance to the mean multiplied | 0.1 | 0.980 / 0.018 / 0.333 | 0.989 / 0.010 / 0.333 | 4.86 / 4.42 / 4.07 | 4.77 / 0.28 / 0.46 | 18.2 | 69.9 | 69.9 |
| c. distance to the mean multiplied | 0.01 | 0.978 / 0.020 / 0.333 | 0.990 / 0.009 / 0.333 | 4.85 / 5.53 / 5.52 | 4.78 / 0.29 / 0.46 | 10.5 | 70.0 | 69.9 |

## AV-MNIST, 54E

| Version | Factor | Penalty at R / own U / centroid, bandwidth kept | bandwidth recomputed | L_R / L_U1 / L_U2 at the centroid, trained heads | the same, head undoes the change | Same probe | New probe, standardised | New probe, not standardised |
|---|---|---|---|---|---|---|---|---|
| a. |g| multiplied, then normalised (the trained network) | 1.0 | 0.928 / 0.003 / 0.333 | 0.928 / 0.003 / 0.333 | 4.74 / 0.62 / 0.49 | 4.74 / 0.62 / 0.49 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.5 | 0.928 / 0.003 / 0.333 | 0.928 / 0.003 / 0.333 | 4.74 / 0.62 / 0.49 | 4.74 / 0.62 / 0.49 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.1 | 0.928 / 0.003 / 0.333 | 0.928 / 0.003 / 0.333 | 4.74 / 0.62 / 0.49 | 4.74 / 0.62 / 0.49 | = | = | = |
| a. |g| multiplied, then normalised (the trained network) | 0.01 | 0.928 / 0.003 / 0.333 | 0.928 / 0.003 / 0.333 | 4.74 / 0.62 / 0.49 | 4.74 / 0.62 / 0.49 | = | = | = |
| b. h multiplied, not renormalised (hypothetical) | 1.0 | 0.928 / 0.003 / 0.333 | 0.928 / 0.003 / 0.333 | 4.74 / 0.62 / 0.49 | 4.74 / 0.62 / 0.49 | 70.0 | 70.0 | 70.0 |
| b. h multiplied, not renormalised (hypothetical) | 0.5 | 0.997 / 0.001 / 0.333 | 0.991 / 0.001 / 0.333 | 4.85 / 5.22 / 5.29 | 4.74 / 0.62 / 0.49 | 11.0 | 70.0 | 70.0 |
| b. h multiplied, not renormalised (hypothetical) | 0.1 | 1.000 / 0.003 / 0.333 | 0.992 / 0.000 / 0.333 | 4.85 / 5.53 / 5.54 | 4.74 / 0.62 / 0.49 | 11.0 | 70.0 | 70.0 |
| b. h multiplied, not renormalised (hypothetical) | 0.01 | 1.000 / 0.000 / 0.333 | 0.992 / 0.000 / 0.333 | 4.85 / 5.54 / 5.54 | 4.74 / 0.62 / 0.49 | 11.0 | 70.0 | 69.9 |
| c. distance to the mean multiplied | 1.0 | 0.928 / 0.003 / 0.333 | 0.928 / 0.003 / 0.333 | 4.74 / 0.62 / 0.49 | 4.74 / 0.62 / 0.49 | 70.0 | 70.0 | 70.0 |
| c. distance to the mean multiplied | 0.5 | 0.927 / 0.004 / 0.333 | 0.928 / 0.003 / 0.333 | 4.77 / 1.31 / 0.68 | 4.74 / 0.62 / 0.49 | 49.3 | 70.1 | 70.1 |
| c. distance to the mean multiplied | 0.1 | 0.926 / 0.006 / 0.333 | 0.928 / 0.001 / 0.333 | 4.85 / 4.69 / 4.61 | 4.74 / 0.61 / 0.49 | 15.3 | 70.1 | 70.0 |
| c. distance to the mean multiplied | 0.01 | 0.828 / 0.010 / 0.332 | 0.928 / 0.000 / 0.333 | 4.85 / 5.53 / 5.53 | 4.74 / 0.61 / 0.49 | 9.2 | 70.0 | 69.8 |


