# Exp67: same fixed representation for every method (not prespecified)

Mean test AP over the eligible genres, mean ± SD of 3 seeds.

| Method | 5 % | 10 % | 5-10 % | 25 % | 100 % |
|---|---|---|---|---|---|
| Raw CLIP features | 51.50 ± 0.00 | 53.94 ± 0.00 | 53.10 ± 0.00 | 56.17 ± 0.00 | 59.89 ± 0.00 |
| SimCLR | 53.69 ± 0.08 | 56.19 ± 0.20 | 55.24 ± 0.12 | 58.06 ± 0.05 | 61.38 ± 0.29 |
| FactorCL (extension) | 54.22 ± 0.21 | 55.58 ± 0.27 | 55.39 ± 0.21 | 57.44 ± 0.14 | 61.03 ± 0.04 |
| CoMM, fused | 53.92 ± 0.39 | 56.11 ± 0.23 | 55.27 ± 0.34 | 57.63 ± 0.26 | 60.11 ± 0.16 |
| CoMM, fused + single modalities | 55.13 ± 0.15 | 57.14 ± 0.25 | 56.35 ± 0.25 | 58.92 ± 0.43 | 61.72 ± 0.38 |
| P (plain, no steering) | 54.06 ± 0.23 | 56.14 ± 0.18 | 55.35 ± 0.15 | 57.83 ± 0.21 | 61.04 ± 0.12 |
| A1, centroid | 54.17 ± 0.12 | 56.45 ± 0.17 | 55.57 ± 0.15 | 58.22 ± 0.31 | 61.42 ± 0.23 |
| 54E, centroid | 49.01 ± 0.90 | 52.66 ± 1.10 | 51.09 ± 0.93 | 55.35 ± 0.88 | 59.09 ± 1.03 |
| A1, one preference per genre (V1, other seeds) | 54.71 ± 0.09 | 56.92 ± 0.20 | 56.16 ± 0.18 | 58.65 ± 0.27 | 61.68 ± 0.18 |
| A1, one common preference (other seeds) | 54.82 ± 0.03 | 57.07 ± 0.17 | 56.20 ± 0.08 | 58.77 ± 0.21 | 61.81 ± 0.20 |
| 54E, one preference per genre (V1, other seeds) | 52.71 ± 0.12 | 55.28 ± 0.40 | 54.36 ± 0.25 | 57.19 ± 0.22 | 60.20 ± 0.49 |
| 54E, one common preference (other seeds) | 52.51 ± 0.42 | 54.88 ± 0.11 | 54.15 ± 0.45 | 57.26 ± 0.47 | 60.46 ± 0.37 |

| Difference (seeds 42, 43, 44) | 5-10 % | 100 % |
|---|---|---|
| A1, centroid − P (plain, no steering) | +0.2 (+0.2, -0.0, +0.5) | +0.4 (+0.3, +0.2, +0.6) |
| 54E, centroid − P (plain, no steering) | -4.3 (-5.4, -3.5, -3.9) | -1.9 (-3.3, -1.2, -1.4) |
| 54E, centroid − A1, centroid | -4.5 (-5.6, -3.5, -4.4) | -2.3 (-3.5, -1.4, -2.1) |
| A1, one preference per genre (V1, other seeds) − P (plain, no steering) | +0.8 (+0.8, +0.5, +1.1) | +0.6 (+0.6, +0.5, +0.8) |
| 54E, one preference per genre (V1, other seeds) − P (plain, no steering) | -1.0 (-1.2, -1.2, -0.5) | -0.8 (-1.5, -0.6, -0.4) |
| 54E, one preference per genre (V1, other seeds) − 54E, one common preference (other seeds) | +0.2 (+0.6, -0.2, +0.2) | -0.3 (-0.7, +0.2, -0.3) |
| A1, one preference per genre (V1, other seeds) − CoMM, fused + single modalities | -0.2 (-0.1, -0.7, +0.2) | -0.0 (-0.2, -0.5, +0.5) |
| 54E, one preference per genre (V1, other seeds) − CoMM, fused + single modalities | -2.0 (-2.1, -2.4, -1.5) | -1.5 (-2.3, -1.5, -0.7) |
| 54E, one preference per genre (V1, other seeds) − Raw CLIP features | +1.3 (+1.1, +1.1, +1.5) | +0.3 (-0.3, +0.5, +0.7) |
| P (plain, no steering) − SimCLR | +0.1 (+0.2, +0.1, +0.1) | -0.3 (-0.5, -0.2, -0.3) |
| P (plain, no steering) − Raw CLIP features | +2.3 (+2.3, +2.3, +2.1) | +1.1 (+1.3, +1.0, +1.1) |
