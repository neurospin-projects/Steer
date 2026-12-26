# Exp84: label-free reliability of the neighbourhoods

Overlaps rescaled: 0 = unrelated images, 1 = identical neighbourhoods. Proxies, not recovery of a shared factor.

| Dataset | Model | Pairs per batch | Retrieval top-1, % | Overlap between seeds, reference 1 | 2 | Between two views 1 | 2 | Between modalities | Effective rank 1 | 2 | Variance of h 1 | 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | P | 128 | 11.4 (chance 0.8) | 0.78 | 0.81 | 0.92 | 0.89 | 0.64 | 107 | 69 | 0.74 | 0.71 |
| TriFeature | A1 | 128 | 11.9 (chance 0.8) | 0.76 | 0.81 | 0.92 | 0.88 | 0.64 | 109 | 74 | 0.73 | 0.72 |
| TriFeature | 54E | 128 | 11.0 (chance 0.8) | 0.67 | 0.81 | 0.89 | 0.81 | 0.64 | 102 | 64 | 0.87 | 0.56 |
| MM-IMDb | P | 64 | 15.9 (chance 1.6) | 0.61 | 0.18 | 0.47 | 0.46 | 0.04 | 479 | 595 | 0.93 | 0.95 |
| MM-IMDb | A1 | 64 | 16.0 (chance 1.6) | 0.61 | 0.19 | 0.48 | 0.46 | 0.05 | 483 | 583 | 0.93 | 0.93 |
| MM-IMDb | 54E | 64 | 16.6 (chance 1.6) | 0.60 | 0.23 | 0.51 | 0.45 | 0.06 | 429 | 492 | 0.85 | 0.13 |
| MOSEI, ours | P | 128 | 3.4 (chance 0.8) | 0.19 | 0.42 | 0.44 | 0.61 | 0.03 | 35 | 36 | 0.86 | 0.54 |
| MOSEI, ours | A1 | 128 | 3.5 (chance 0.8) | 0.20 | 0.42 | 0.44 | 0.62 | 0.03 | 35 | 36 | 0.86 | 0.52 |
| MOSEI, ours | 54E | 128 | 3.1 (chance 0.8) | 0.25 | 0.42 | 0.45 | 0.66 | 0.03 | 33 | 28 | 0.26 | 0.11 |
| MOSEI, FactorCL pipeline | P | 32 | 54.7 (chance 3.1) | 0.57 | 0.67 | 0.71 | 0.65 | 0.26 | 24 | 21 | 0.79 | 0.79 |
| MOSEI, FactorCL pipeline | A1 | 32 | 54.5 (chance 3.1) | 0.60 | 0.64 | 0.67 | 0.64 | 0.26 | 23 | 22 | 0.77 | 0.72 |
| MOSEI, FactorCL pipeline | 54E | 32 | 25.5 (chance 3.1) | 0.56 | 0.52 | 0.69 | 0.68 | 0.28 | 17 | 15 | 0.13 | 0.26 |
| MOSEI, CoMM pipeline | P | 64 | 39.5 (chance 1.6) | 0.53 | 0.68 | 0.43 | 0.46 | 0.28 | 23 | 22 | 0.61 | 0.56 |
| MOSEI, CoMM pipeline | A1 | 64 | 42.1 (chance 1.6) | 0.59 | 0.64 | 0.41 | 0.45 | 0.31 | 22 | 23 | 0.71 | 0.56 |
| MOSEI, CoMM pipeline | 54E | 64 | 28.0 (chance 1.6) | 0.61 | 0.57 | 0.39 | 0.44 | 0.33 | 17 | 17 | 0.41 | 0.20 |
| AV-MNIST | P | 128 | 2.3 (chance 0.8) | 0.67 | 0.47 | 0.80 | 0.87 | 0.02 | 17 | 34 | 0.81 | 0.91 |
| AV-MNIST | A1 | 128 | 2.3 (chance 0.8) | 0.66 | 0.48 | 0.81 | 0.88 | 0.02 | 16 | 34 | 0.81 | 0.91 |
| AV-MNIST | 54E | 128 | 2.2 (chance 0.8) | 0.62 | 0.49 | 0.79 | 0.85 | 0.02 | 15 | 29 | 0.02 | 0.01 |
