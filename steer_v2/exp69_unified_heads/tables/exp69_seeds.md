# Exp69 Q4: do the seeds agree, four heads

Single seeds: own best preference on selection scores, before any consensus. Chance: simplex of each seed turned or mirrored; the smallest possible p is 1/36.

## Summary

| Dataset | Labels | Model | Representation | Exact | Exact by chance | Neighbours | Three seeds accept V1 | Held-out acceptance | Regional consensus | Flat tasks | Distance | Rank correlation | Regret |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | 5-10 % | A1 | [r1, u1, r2, u2] | 0/3 | 0.1 | 1/3 | 3/3 | 100 % | 2/3 | 1/3 | 0.39 (chance 0.57, p 0.17) | +0.86 (chance +0.02, p 0.03) | 0.30 |
| TriFeature | 5-10 % | A1 | [h1, h2] | 1/3 | 0.1 | 2/3 | 3/3 | 100 % | 3/3 | 0/3 | 0.22 (chance 0.65, p 0.03) | +0.96 (chance +0.02, p 0.03) | 0.08 |
| TriFeature | 5-10 % | 54E | [r1, u1, r2, u2] | 2/3 | 0.1 | 3/3 | 3/3 | 100 % | 3/3 | 0/3 | 0.06 (chance 0.59, p 0.03) | +0.96 (chance +0.02, p 0.03) | 0.06 |
| TriFeature | 5-10 % | 54E | [h1, h2] | 2/3 | 0.1 | 3/3 | 3/3 | 89 % | 3/3 | 0/3 | 0.06 (chance 0.56, p 0.03) | +0.98 (chance +0.01, p 0.03) | 0.16 |
| MM-IMDb | 5-10 % | A1 | [r1, u1, r2, u2] | 5/19 | 0.5 | 14/19 | 17/19 | 84 % | 18/19 | 1/19 | 0.18 (chance 0.62, p 0.03) | +0.81 (chance +0.04, p 0.03) | 0.11 |
| MM-IMDb | 5-10 % | A1 | [h1, h2] | 1/19 | 0.0 | 10/19 | 19/19 | 95 % | 11/19 | 6/19 | 0.27 (chance 0.57, p 0.03) | +0.61 (chance +0.04, p 0.03) | 0.10 |
| MM-IMDb | 5-10 % | 54E | [r1, u1, r2, u2] | 1/19 | 0.1 | 7/19 | 11/19 | 54 % | 19/19 | 0/19 | 0.33 (chance 0.48, p 0.03) | +0.66 (chance +0.11, p 0.03) | 0.36 |
| MM-IMDb | 5-10 % | 54E | [h1, h2] | 3/19 | 0.1 | 13/19 | 14/19 | 70 % | 19/19 | 0/19 | 0.22 (chance 0.48, p 0.03) | +0.77 (chance +0.09, p 0.03) | 0.29 |
| MOSEI multitask, own pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 1/7 | 0.1 | 2/7 | 3/7 | 43 % | 4/7 | 1/7 | 0.44 (chance 0.59, p 0.08) | +0.27 (chance +0.01, p 0.03) | 0.23 |
| MOSEI multitask, own pipeline | 5-10 % | A1 | [h1, h2] | 0/7 | 0.0 | 0/7 | 6/7 | 81 % | 2/7 | 3/7 | 0.56 (chance 0.54, p 0.75) | +0.16 (chance +0.05, p 0.06) | 0.14 |
| MOSEI multitask, own pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0/7 | 0.0 | 3/7 | 4/7 | 62 % | 7/7 | 0/7 | 0.38 (chance 0.53, p 0.03) | +0.20 (chance +0.01, p 0.06) | 0.29 |
| MOSEI multitask, own pipeline | 5-10 % | 54E | [h1, h2] | 1/7 | 0.2 | 2/7 | 5/7 | 67 % | 7/7 | 0/7 | 0.38 (chance 0.52, p 0.03) | +0.46 (chance +0.07, p 0.03) | 0.27 |
| MOSEI multitask, FactorCL pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0/7 | 0.1 | 1/7 | 4/7 | 57 % | 4/7 | 1/7 | 0.55 (chance 0.57, p 0.33) | +0.09 (chance +0.01, p 0.17) | 0.42 |
| MOSEI multitask, FactorCL pipeline | 5-10 % | A1 | [h1, h2] | 0/7 | 0.0 | 2/7 | 5/7 | 62 % | 3/7 | 1/7 | 0.42 (chance 0.56, p 0.06) | +0.29 (chance +0.08, p 0.06) | 0.18 |
| MOSEI multitask, FactorCL pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 1/7 | 0.1 | 4/7 | 5/7 | 71 % | 7/7 | 0/7 | 0.26 (chance 0.56, p 0.08) | +0.47 (chance -0.02, p 0.03) | 0.23 |
| MOSEI multitask, FactorCL pipeline | 5-10 % | 54E | [h1, h2] | 0/7 | 0.0 | 1/7 | 3/7 | 33 % | 5/7 | 0/7 | 0.46 (chance 0.54, p 0.22) | +0.34 (chance +0.07, p 0.08) | 0.31 |
| MOSEI multitask, CoMM pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0/7 | 0.0 | 3/7 | 2/7 | 48 % | 5/7 | 0/7 | 0.45 (chance 0.60, p 0.03) | +0.20 (chance -0.02, p 0.06) | 0.36 |
| MOSEI multitask, CoMM pipeline | 5-10 % | A1 | [h1, h2] | 0/7 | 0.0 | 0/7 | 4/7 | 76 % | 6/7 | 0/7 | 0.45 (chance 0.62, p 0.06) | +0.33 (chance -0.01, p 0.03) | 0.20 |
| MOSEI multitask, CoMM pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 2/7 | 0.2 | 3/7 | 3/7 | 62 % | 5/7 | 0/7 | 0.28 (chance 0.52, p 0.03) | +0.53 (chance +0.03, p 0.03) | 0.26 |
| MOSEI multitask, CoMM pipeline | 5-10 % | 54E | [h1, h2] | 1/7 | 0.1 | 3/7 | 5/7 | 71 % | 7/7 | 0/7 | 0.38 (chance 0.41, p 0.36) | +0.39 (chance +0.14, p 0.03) | 0.18 |
| MOSEI sentiment, own pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 0/1 | 0/1 | 0.67 (chance 0.67, p 0.56) | +0.28 (chance -0.03, p 0.17) | 0.26 |
| MOSEI sentiment, own pipeline | 5-10 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 0/1 | 1/1 | 0.58 (chance 0.61, p 0.39) | +0.11 (chance -0.06, p 0.22) | 0.07 |
| MOSEI sentiment, own pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 1/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.17 (chance 0.50, p 0.06) | +0.41 (chance +0.02, p 0.08) | 0.04 |
| MOSEI sentiment, own pipeline | 5-10 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.33 (chance 0.50, p 0.19) | +0.61 (chance +0.22, p 0.11) | 0.00 |
| MOSEI sentiment, FactorCL pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 0/1 | 1/1 | 0.67 (chance 0.50, p 1.00) | -0.29 (chance +0.01, p 0.83) | 0.27 |
| MOSEI sentiment, FactorCL pipeline | 5-10 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 0/1 | 1/1 | 0.67 (chance 0.50, p 1.00) | +0.06 (chance +0.20, p 0.89) | 0.22 |
| MOSEI sentiment, FactorCL pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 1/1 | 0/1 | 33 % | 1/1 | 0/1 | 0.25 (chance 0.61, p 0.11) | +0.36 (chance -0.02, p 0.11) | 0.36 |
| MOSEI sentiment, FactorCL pipeline | 5-10 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 0 % | 1/1 | 0/1 | 0.58 (chance 0.44, p 1.00) | +0.19 (chance +0.16, p 0.33) | 0.26 |
| MOSEI sentiment, CoMM pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 1/1 | 0/1 | 33 % | 1/1 | 0/1 | 0.17 (chance 0.61, p 0.06) | +0.76 (chance -0.01, p 0.03) | 0.13 |
| MOSEI sentiment, CoMM pipeline | 5-10 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.33 (chance 0.61, p 0.11) | +0.80 (chance -0.01, p 0.03) | 0.07 |
| MOSEI sentiment, CoMM pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 67 % | 1/1 | 0/1 | 0.33 (chance 0.42, p 0.33) | +0.68 (chance +0.08, p 0.03) | 0.56 |
| MOSEI sentiment, CoMM pipeline | 5-10 % | 54E | [h1, h2] | 0/1 | 0.0 | 1/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.17 (chance 0.33, p 0.22) | +0.40 (chance +0.22, p 0.11) | 0.08 |
| UR-FUNNY, own pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 0/1 | 1/1 | 0.42 (chance 0.61, p 0.22) | +0.06 (chance -0.03, p 0.33) | 0.11 |
| UR-FUNNY, own pipeline | 5-10 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 33 % | 1/1 | 0/1 | 0.50 (chance 0.67, p 0.22) | -0.08 (chance +0.01, p 0.50) | 0.18 |
| UR-FUNNY, own pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.50 (chance 0.67, p 0.22) | +0.19 (chance +0.01, p 0.06) | 0.39 |
| UR-FUNNY, own pipeline | 5-10 % | 54E | [h1, h2] | 1/1 | 0.1 | 1/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.00 (chance 0.33, p 0.11) | +0.25 (chance +0.11, p 0.19) | 0.00 |
| UR-FUNNY, FactorCL pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 0/1 | 1/1 | 0.75 (chance 0.61, p 1.00) | -0.03 (chance +0.00, p 0.64) | 0.28 |
| UR-FUNNY, FactorCL pipeline | 5-10 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 0/1 | 1/1 | 0.67 (chance 0.50, p 0.94) | +0.38 (chance +0.13, p 0.17) | 0.18 |
| UR-FUNNY, FactorCL pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 1/1 | 0.0 | 1/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.00 (chance 0.50, p 0.03) | +0.18 (chance -0.02, p 0.11) | 0.00 |
| UR-FUNNY, FactorCL pipeline | 5-10 % | 54E | [h1, h2] | 0/1 | 0.0 | 1/1 | 1/1 | 67 % | 1/1 | 0/1 | 0.17 (chance 0.50, p 0.06) | +0.48 (chance -0.02, p 0.06) | 0.09 |
| UR-FUNNY, CoMM pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 33 % | 1/1 | 0/1 | 0.50 (chance 0.44, p 0.83) | -0.08 (chance -0.02, p 0.61) | 0.28 |
| UR-FUNNY, CoMM pipeline | 5-10 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.50 (chance 0.50, p 0.61) | +0.29 (chance +0.06, p 0.08) | 0.04 |
| UR-FUNNY, CoMM pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.58 (chance 0.61, p 0.39) | +0.26 (chance +0.09, p 0.22) | 0.15 |
| UR-FUNNY, CoMM pipeline | 5-10 % | 54E | [h1, h2] | 0/1 | 0.0 | 1/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.25 (chance 0.28, p 0.44) | -0.26 (chance -0.05, p 0.92) | 0.66 |
| MOSI, FactorCL pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 1/1 | 0.1 | 1/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.00 (chance 0.67, p 0.11) | +0.54 (chance +0.04, p 0.11) | 0.00 |
| MOSI, FactorCL pipeline | 5-10 % | A1 | [h1, h2] | 0/1 | 0.0 | 1/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.17 (chance 0.67, p 0.11) | +0.73 (chance +0.05, p 0.06) | 0.01 |
| MOSI, FactorCL pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 1/1 | 1/1 | 33 % | 1/1 | 0/1 | 0.17 (chance 0.50, p 0.11) | +0.62 (chance -0.01, p 0.08) | 0.29 |
| MOSI, FactorCL pipeline | 5-10 % | 54E | [h1, h2] | 0/1 | 0.0 | 1/1 | 0/1 | 33 % | 1/1 | 0/1 | 0.17 (chance 0.44, p 0.11) | +0.72 (chance +0.00, p 0.03) | 0.59 |
| MOSI, CoMM pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 1/1 | 0/1 | 0.67 (chance 0.61, p 0.78) | +0.02 (chance -0.02, p 0.31) | 0.44 |
| MOSI, CoMM pipeline | 5-10 % | A1 | [h1, h2] | 0/1 | 0.0 | 1/1 | 1/1 | 33 % | 0/1 | 1/1 | 0.17 (chance 0.50, p 0.11) | -0.09 (chance +0.02, p 0.58) | 1.81 |
| MOSI, CoMM pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.50 (chance 0.56, p 0.44) | +0.01 (chance -0.11, p 0.25) | 2.10 |
| MOSI, CoMM pipeline | 5-10 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.67 (chance 0.67, p 0.56) | -0.06 (chance +0.03, p 0.61) | 1.22 |
| MUsTARD, FactorCL pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 0/1 | 1/1 | 0.69 (chance 0.58, p 1.00) | +0.05 (chance +0.15, p 0.58) | 1.29 |
| MUsTARD, FactorCL pipeline | 5-10 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 0/1 | 1/1 | 0.33 (chance 0.67, p 0.11) | +0.49 (chance -0.02, p 0.08) | 0.77 |
| MUsTARD, FactorCL pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 33 % | 1/1 | 0/1 | 0.50 (chance 0.56, p 0.44) | +0.48 (chance -0.03, p 0.03) | 1.66 |
| MUsTARD, FactorCL pipeline | 5-10 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 0/1 | 0/1 | 0.33 (chance 0.67, p 0.22) | +0.43 (chance -0.01, p 0.11) | 0.92 |
| MUsTARD, CoMM pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 33 % | 0/1 | 0/1 | 0.33 (chance 0.56, p 0.22) | +0.05 (chance +0.04, p 0.50) | 1.43 |
| MUsTARD, CoMM pipeline | 5-10 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 0/1 | 33 % | 1/1 | 0/1 | 0.50 (chance 0.56, p 0.44) | -0.12 (chance +0.01, p 0.75) | 0.96 |
| MUsTARD, CoMM pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 33 % | 1/1 | 0/1 | 0.50 (chance 0.61, p 0.28) | -0.05 (chance -0.02, p 0.50) | 2.23 |
| MUsTARD, CoMM pipeline | 5-10 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 0/1 | 67 % | 0/1 | 0/1 | 0.58 (chance 0.50, p 0.89) | +0.30 (chance +0.09, p 0.31) | 2.38 |
| TriFeature | 100 % | A1 | [r1, u1, r2, u2] | 1/3 | 1.0 | 1/3 | 2/3 | 78 % | 1/3 | 2/3 | 0.33 (chance 0.37, p 0.44) | +0.61 (chance +0.31, p 0.06) | 0.28 |
| TriFeature | 100 % | A1 | [h1, h2] | 2/3 | 1.1 | 2/3 | 3/3 | 100 % | 1/3 | 2/3 | 0.17 (chance 0.35, p 0.08) | +0.57 (chance +0.35, p 0.06) | 0.17 |
| TriFeature | 100 % | 54E | [r1, u1, r2, u2] | 0/3 | 0.0 | 2/3 | 3/3 | 89 % | 3/3 | 0/3 | 0.25 (chance 0.54, p 0.03) | +0.95 (chance +0.15, p 0.03) | 0.39 |
| TriFeature | 100 % | 54E | [h1, h2] | 1/3 | 0.0 | 1/3 | 2/3 | 56 % | 3/3 | 0/3 | 0.36 (chance 0.54, p 0.06) | +0.88 (chance +0.16, p 0.03) | 0.67 |
| MM-IMDb | 100 % | A1 | [r1, u1, r2, u2] | 4/23 | 0.6 | 10/23 | 18/23 | 74 % | 20/23 | 1/23 | 0.30 (chance 0.58, p 0.03) | +0.54 (chance +0.04, p 0.03) | 0.34 |
| MM-IMDb | 100 % | A1 | [h1, h2] | 2/23 | 0.2 | 8/23 | 22/23 | 87 % | 17/23 | 3/23 | 0.31 (chance 0.56, p 0.03) | +0.61 (chance +0.05, p 0.03) | 0.26 |
| MM-IMDb | 100 % | 54E | [r1, u1, r2, u2] | 3/23 | 0.4 | 11/23 | 18/23 | 59 % | 21/23 | 0/23 | 0.29 (chance 0.47, p 0.03) | +0.53 (chance +0.12, p 0.03) | 0.38 |
| MM-IMDb | 100 % | 54E | [h1, h2] | 1/23 | 0.2 | 8/23 | 12/23 | 49 % | 20/23 | 0/23 | 0.36 (chance 0.44, p 0.03) | +0.46 (chance +0.10, p 0.03) | 0.64 |
| MOSEI multitask, own pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0/7 | 0.0 | 1/7 | 6/7 | 48 % | 3/7 | 2/7 | 0.37 (chance 0.47, p 0.03) | +0.15 (chance +0.03, p 0.11) | 0.46 |
| MOSEI multitask, own pipeline | 100 % | A1 | [h1, h2] | 0/7 | 0.1 | 2/7 | 5/7 | 62 % | 6/7 | 0/7 | 0.49 (chance 0.52, p 0.36) | +0.25 (chance +0.03, p 0.06) | 0.27 |
| MOSEI multitask, own pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/7 | 0.0 | 1/7 | 4/7 | 52 % | 6/7 | 0/7 | 0.47 (chance 0.54, p 0.06) | +0.28 (chance +0.07, p 0.08) | 0.58 |
| MOSEI multitask, own pipeline | 100 % | 54E | [h1, h2] | 0/7 | 0.0 | 2/7 | 4/7 | 57 % | 7/7 | 0/7 | 0.36 (chance 0.54, p 0.06) | +0.48 (chance +0.03, p 0.03) | 0.34 |
| MOSEI multitask, FactorCL pipeline | 100 % | A1 | [r1, u1, r2, u2] | 1/7 | 0.0 | 1/7 | 4/7 | 71 % | 3/7 | 2/7 | 0.49 (chance 0.56, p 0.25) | +0.33 (chance +0.07, p 0.03) | 0.37 |
| MOSEI multitask, FactorCL pipeline | 100 % | A1 | [h1, h2] | 0/7 | 0.0 | 1/7 | 5/7 | 62 % | 5/7 | 2/7 | 0.50 (chance 0.55, p 0.25) | +0.21 (chance +0.01, p 0.03) | 0.44 |
| MOSEI multitask, FactorCL pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/7 | 0.0 | 2/7 | 2/7 | 24 % | 5/7 | 0/7 | 0.42 (chance 0.42, p 0.58) | +0.14 (chance +0.03, p 0.06) | 0.51 |
| MOSEI multitask, FactorCL pipeline | 100 % | 54E | [h1, h2] | 0/7 | 0.0 | 0/7 | 3/7 | 57 % | 6/7 | 0/7 | 0.58 (chance 0.56, p 0.69) | +0.30 (chance +0.10, p 0.03) | 0.41 |
| MOSEI multitask, CoMM pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0/7 | 0.0 | 1/7 | 3/7 | 43 % | 7/7 | 0/7 | 0.43 (chance 0.47, p 0.22) | +0.19 (chance +0.03, p 0.11) | 0.44 |
| MOSEI multitask, CoMM pipeline | 100 % | A1 | [h1, h2] | 0/7 | 0.0 | 1/7 | 6/7 | 52 % | 6/7 | 0/7 | 0.50 (chance 0.55, p 0.25) | +0.29 (chance +0.03, p 0.06) | 0.25 |
| MOSEI multitask, CoMM pipeline | 100 % | 54E | [r1, u1, r2, u2] | 1/7 | 0.0 | 1/7 | 4/7 | 43 % | 7/7 | 0/7 | 0.43 (chance 0.48, p 0.28) | +0.33 (chance -0.03, p 0.03) | 0.38 |
| MOSEI multitask, CoMM pipeline | 100 % | 54E | [h1, h2] | 1/7 | 0.1 | 1/7 | 3/7 | 43 % | 5/7 | 0/7 | 0.49 (chance 0.47, p 0.64) | +0.14 (chance +0.08, p 0.25) | 0.62 |
| MOSEI sentiment, own pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 33 % | 1/1 | 0/1 | 0.33 (chance 0.50, p 0.28) | +0.20 (chance -0.03, p 0.25) | 0.27 |
| MOSEI sentiment, own pipeline | 100 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 0/1 | 33 % | 1/1 | 0/1 | 0.67 (chance 0.61, p 0.78) | +0.33 (chance -0.03, p 0.14) | 0.23 |
| MOSEI sentiment, own pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.53 (chance 0.50, p 1.00) | +0.38 (chance +0.28, p 0.28) | 0.59 |
| MOSEI sentiment, own pipeline | 100 % | 54E | [h1, h2] | 0/1 | 0.0 | 1/1 | 1/1 | 67 % | 1/1 | 0/1 | 0.25 (chance 0.44, p 0.11) | +0.74 (chance +0.05, p 0.03) | 0.08 |
| MOSEI sentiment, FactorCL pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 0/1 | 1/1 | 0.50 (chance 0.67, p 0.33) | +0.48 (chance +0.02, p 0.06) | 0.16 |
| MOSEI sentiment, FactorCL pipeline | 100 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 0/1 | 1/1 | 0.50 (chance 0.58, p 0.33) | +0.26 (chance +0.03, p 0.25) | 0.32 |
| MOSEI sentiment, FactorCL pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 1/1 | 0/1 | 0.33 (chance 0.42, p 0.33) | +0.05 (chance +0.06, p 0.53) | 0.21 |
| MOSEI sentiment, FactorCL pipeline | 100 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.50 (chance 0.42, p 1.00) | +0.17 (chance +0.22, p 0.69) | 0.23 |
| MOSEI sentiment, CoMM pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 1/1 | 0/1 | 0.33 (chance 0.50, p 0.28) | +0.51 (chance -0.02, p 0.08) | 0.19 |
| MOSEI sentiment, CoMM pipeline | 100 % | A1 | [h1, h2] | 0/1 | 0.0 | 1/1 | 1/1 | 67 % | 1/1 | 0/1 | 0.25 (chance 0.42, p 0.11) | +0.45 (chance +0.15, p 0.17) | 0.14 |
| MOSEI sentiment, CoMM pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 33 % | 1/1 | 0/1 | 0.50 (chance 0.44, p 0.78) | +0.44 (chance +0.01, p 0.03) | 0.25 |
| MOSEI sentiment, CoMM pipeline | 100 % | 54E | [h1, h2] | 1/1 | 0.1 | 1/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.00 (chance 0.33, p 0.11) | +0.16 (chance +0.04, p 0.25) | 0.00 |
| UR-FUNNY, own pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.1 | 0/1 | 0/1 | 33 % | 0/1 | 0/1 | 0.67 (chance 0.67, p 0.78) | -0.01 (chance +0.05, p 0.56) | 0.32 |
| UR-FUNNY, own pipeline | 100 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 0/1 | 67 % | 0/1 | 0/1 | 0.33 (chance 0.56, p 0.22) | +0.28 (chance +0.19, p 0.14) | 0.45 |
| UR-FUNNY, own pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 0 % | 1/1 | 0/1 | 0.67 (chance 0.56, p 1.00) | -0.14 (chance -0.00, p 0.89) | 0.42 |
| UR-FUNNY, own pipeline | 100 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 1/1 | 0/1 | 0.67 (chance 0.56, p 1.00) | +0.27 (chance +0.08, p 0.11) | 0.19 |
| UR-FUNNY, FactorCL pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 0/1 | 0/1 | 0.92 (chance 0.67, p 1.00) | -0.07 (chance +0.00, p 0.69) | 0.41 |
| UR-FUNNY, FactorCL pipeline | 100 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.50 (chance 0.67, p 0.22) | +0.23 (chance -0.05, p 0.19) | 0.35 |
| UR-FUNNY, FactorCL pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 1/1 | 0/1 | 0.50 (chance 0.61, p 0.28) | +0.17 (chance +0.08, p 0.33) | 0.35 |
| UR-FUNNY, FactorCL pipeline | 100 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.42 (chance 0.42, p 0.56) | +0.03 (chance -0.10, p 0.14) | 0.81 |
| UR-FUNNY, CoMM pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 1/1 | 0/1 | 0.67 (chance 0.58, p 0.89) | -0.21 (chance -0.05, p 0.72) | 0.29 |
| UR-FUNNY, CoMM pipeline | 100 % | A1 | [h1, h2] | 0/1 | 0.1 | 0/1 | 1/1 | 33 % | 1/1 | 0/1 | 0.67 (chance 0.67, p 0.78) | -0.14 (chance +0.01, p 0.50) | 0.59 |
| UR-FUNNY, CoMM pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 33 % | 1/1 | 0/1 | 0.33 (chance 0.50, p 0.28) | +0.54 (chance -0.04, p 0.03) | 0.32 |
| UR-FUNNY, CoMM pipeline | 100 % | 54E | [h1, h2] | 0/1 | 0.0 | 1/1 | 0/1 | 0 % | 0/1 | 0/1 | 0.17 (chance 0.67, p 0.11) | +0.05 (chance -0.03, p 0.22) | 0.83 |
| MOSI, FactorCL pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 0 % | 1/1 | 0/1 | 0.67 (chance 0.61, p 0.67) | -0.06 (chance -0.01, p 0.69) | 1.84 |
| MOSI, FactorCL pipeline | 100 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 33 % | 1/1 | 0/1 | 0.75 (chance 0.67, p 0.78) | -0.06 (chance +0.03, p 0.61) | 1.66 |
| MOSI, FactorCL pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 33 % | 1/1 | 0/1 | 0.33 (chance 0.50, p 0.28) | +0.15 (chance +0.17, p 0.53) | 0.73 |
| MOSI, FactorCL pipeline | 100 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.83 (chance 0.67, p 1.00) | +0.06 (chance +0.12, p 0.61) | 1.75 |
| MOSI, CoMM pipeline | 100 % | A1 | [r1, u1, r2, u2] | 1/1 | 0.1 | 1/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.00 (chance 0.67, p 0.11) | +0.43 (chance -0.00, p 0.03) | 0.00 |
| MOSI, CoMM pipeline | 100 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.33 (chance 0.28, p 1.00) | -0.30 (chance -0.13, p 0.97) | 2.03 |
| MOSI, CoMM pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.33 (chance 0.58, p 0.11) | +0.24 (chance -0.08, p 0.03) | 0.43 |
| MOSI, CoMM pipeline | 100 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 100 % | 1/1 | 0/1 | 0.33 (chance 0.33, p 0.78) | +0.07 (chance +0.05, p 0.50) | 1.16 |
| MUsTARD, FactorCL pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.58 (chance 0.68, p 0.22) | -0.10 (chance +0.02, p 0.97) | 2.59 |
| MUsTARD, FactorCL pipeline | 100 % | A1 | [h1, h2] | 0/1 | 0.0 | 0/1 | 1/1 | 67 % | 0/1 | 1/1 | 0.50 (chance 0.44, p 0.83) | +0.27 (chance -0.05, p 0.03) | 0.71 |
| MUsTARD, FactorCL pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 33 % | 1/1 | 0/1 | 0.42 (chance 0.33, p 1.00) | -0.20 (chance -0.07, p 0.89) | 1.53 |
| MUsTARD, FactorCL pipeline | 100 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 0/1 | 0/1 | 0.75 (chance 0.65, p 0.78) | -0.33 (chance -0.09, p 0.94) | 2.30 |
| MUsTARD, CoMM pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.83 (chance 0.61, p 1.00) | -0.15 (chance -0.06, p 0.92) | 2.93 |
| MUsTARD, CoMM pipeline | 100 % | A1 | [h1, h2] | 0/1 | 0.1 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.67 (chance 0.67, p 0.78) | +0.04 (chance +0.05, p 0.50) | 1.63 |
| MUsTARD, CoMM pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0/1 | 0.0 | 0/1 | 0/1 | 33 % | 0/1 | 0/1 | 0.33 (chance 0.28, p 1.00) | +0.09 (chance -0.08, p 0.03) | 2.59 |
| MUsTARD, CoMM pipeline | 100 % | 54E | [h1, h2] | 0/1 | 0.0 | 0/1 | 0/1 | 0 % | 1/1 | 0/1 | 0.28 (chance 0.28, p 1.00) | +0.13 (chance +0.01, p 0.22) | 1.80 |

## TriFeature, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shape | R | R | R | R | R | exact | 3/3 | 3/3 | 0.00 | +0.96 | 0.87 | 0.00 | 29 % |
| deformation | 25/75/0 | 25/75/0 | U1 | 25/75/0 | 25/75/0 | neighbours | 3/3 | 3/3 | 0.17 | +0.97 | 0.52 | 0.17 | 27 % |
| texture | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | exact | 3/3 | 3/3 | 0.00 | +0.94 | 0.67 | 0.00 | 8 % |

## TriFeature, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shape | 50/25/25 | R | 75/0/25 | 75/0/25 | R | three seeds accept | 3/3 | 3/3 | 0.33 | +0.99 | 0.50 | 0.03 | 23 % |
| deformation | 0/25/75 | 0/50/50 | 0/50/50 | 25/0/75 | none (flat) | neighbours, FLAT | 3/3 | 3/3 | 0.17 | +0.66 | 0.91 | 0.24 | 90 % |
| texture | U1 | U1 | U2 | 0/50/50 | 0/50/50 | three seeds accept | 3/3 | 3/3 | 0.67 | +0.92 | 1.00 | 0.62 | 31 % |

## TriFeature, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shape | 25/50/25 | 25/25/50 | 25/25/50 | 25/50/25 | 50/25/25 | neighbours | 3/3 | 2/3 | 0.17 | +0.99 | 0.93 | 0.00 | 60 % |
| deformation | 25/75/0 | U1 | 25/50/25 | 25/75/0 | 25/75/0 | three seeds accept | 3/3 | 3/3 | 0.33 | +0.91 | 0.60 | 1.00 | 21 % |
| texture | 25/0/75 | U2 | 0/25/75 | 25/0/75 | 25/0/75 | neighbours | 3/3 | 3/3 | 0.25 | +0.95 | 0.67 | 0.17 | 17 % |

## TriFeature, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shape | U2 | U2 | U2 | U2 | none (flat) | exact, FLAT | 3/3 | 3/3 | 0.00 | +1.00 | 1.00 | 0.00 | 100 % |
| deformation | U2 | 25/0/75 | 50/50/0 | 50/50/0 | 0/50/50 | two seeds accept | 2/3 | 1/3 | 0.67 | +0.03 | 0.12 | 0.83 | 33 % |
| texture | U2 | 0/50/50 | 0/50/50 | 0/50/50 | none (flat) | three seeds accept, FLAT | 3/3 | 3/3 | 0.33 | +0.80 | 0.65 | 0.00 | 69 % |

## MM-IMDb, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| action | 75/0/25 | 75/0/25 | 25/25/50 | 50/0/50 | 50/0/50 | two seeds accept | 2/3 | 0/3 | 0.33 | +0.65 | 0.18 | 0.34 | 21 % |
| adventure | 75/0/25 | 25/25/50 | 25/25/50 | 25/25/50 | 25/25/50 | three seeds accept | 3/3 | 3/3 | 0.33 | +0.74 | 0.44 | 0.08 | 21 % |
| animation | R | U2 | 50/0/50 | 75/0/25 | 75/0/25 | two seeds accept | 2/3 | 1/3 | 0.67 | +0.74 | 0.13 | 0.75 | 19 % |
| biography | 50/0/50 | U2 | 50/0/50 | 25/0/75 | 25/0/75 | two seeds accept | 2/3 | 1/3 | 0.33 | +0.90 | 0.19 | 0.78 | 15 % |
| comedy | 25/0/75 | 25/25/50 | 50/0/50 | 50/0/50 | 50/0/50 | neighbours | 3/3 | 3/3 | 0.25 | +0.63 | 0.49 | 0.08 | 23 % |
| crime | 75/0/25 | 25/25/50 | 0/25/75 | 0/25/75 | 0/25/75 | three seeds accept | 3/3 | 3/3 | 0.50 | +0.69 | 0.29 | 0.32 | 27 % |
| documentary | 50/0/50 | 50/0/50 | 25/0/75 | 50/0/50 | 50/0/50 | neighbours | 3/3 | 2/3 | 0.17 | +0.73 | 0.50 | 0.25 | 12 % |
| drama | 25/0/75 | R | 25/25/50 | 50/0/50 | 50/0/50 | two seeds accept | 2/3 | 1/3 | 0.58 | +0.39 | 0.07 | 0.12 | 19 % |
| family | 25/0/75 | 25/0/75 | 75/0/25 | 75/0/25 | 50/0/50 | two seeds accept | 2/3 | 0/3 | 0.33 | +0.89 | 0.28 | 0.19 | 19 % |
| fantasy | 0/50/50 | 25/25/50 | 0/50/50 | 25/25/50 | 25/25/50 | neighbours | 3/3 | 2/3 | 0.17 | +0.57 | 0.56 | 0.18 | 15 % |
| history | centroid | 0/25/75 | 0/25/75 | 25/0/75 | 25/25/50 | two seeds accept | 2/3 | 0/3 | 0.28 | +0.36 | 0.17 | 1.31 | 23 % |
| horror | 25/0/75 | 25/25/50 | 50/0/50 | 25/25/50 | 50/0/50 | neighbours | 3/3 | 2/3 | 0.25 | +0.70 | 0.39 | 0.31 | 33 % |
| music | 0/25/75 | U2 | U2 | 0/25/75 | 25/25/50 | neighbours | 3/3 | 2/3 | 0.17 | +0.84 | 0.60 | 0.44 | 33 % |
| musical | 75/0/25 | 50/0/50 | 0/50/50 | 75/0/25 | 75/0/25 | three seeds accept | 3/3 | 2/3 | 0.50 | +0.33 | 0.28 | 0.70 | 38 % |
| mystery | 0/50/50 | centroid | 25/0/75 | 50/0/50 | 25/25/50 | three seeds accept | 3/3 | 2/3 | 0.42 | +0.28 | 0.36 | 0.24 | 44 % |
| romance | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | exact | 3/3 | 3/3 | 0.00 | +0.69 | 0.67 | 0.00 | 10 % |
| sci-fi | 25/25/50 | 0/25/75 | 0/25/75 | 0/25/75 | 0/25/75 | neighbours | 2/3 | 1/3 | 0.17 | +0.80 | 0.25 | 0.31 | 15 % |
| thriller | 75/0/25 | 75/0/25 | 25/25/50 | 25/25/50 | 25/25/50 | two seeds accept | 2/3 | 0/3 | 0.33 | +0.86 | 0.28 | 0.22 | 19 % |
| war | U2 | 0/25/75 | 50/0/50 | 0/25/75 | 0/25/75 | three seeds accept | 3/3 | 3/3 | 0.42 | +0.80 | 0.58 | 0.19 | 29 % |

## MM-IMDb, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| action | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | exact | 3/3 | 3/3 | 0.00 | +0.74 | 1.00 | 0.00 | 19 % |
| adventure | U2 | 25/0/75 | 0/25/75 | U2 | 0/25/75 | neighbours | 3/3 | 3/3 | 0.25 | +0.82 | 0.73 | 0.11 | 23 % |
| animation | 75/0/25 | 25/50/25 | 50/0/50 | 50/0/50 | none (flat) | three seeds accept, FLAT | 3/3 | 3/3 | 0.42 | +0.21 | 0.87 | 0.06 | 92 % |
| biography | U2 | 0/50/50 | U2 | U2 | U2 | three seeds accept | 3/3 | 2/3 | 0.33 | +0.91 | 0.42 | 0.24 | 19 % |
| comedy | U2 | 50/0/50 | U2 | 25/0/75 | 25/0/75 | three seeds accept | 3/3 | 3/3 | 0.33 | +0.76 | 0.67 | 0.10 | 25 % |
| crime | U2 | U2 | U2 | U2 | U2 | exact | 3/3 | 3/3 | 0.00 | +0.73 | 0.50 | 0.00 | 23 % |
| documentary | U2 | U2 | U2 | U2 | U2 | exact | 3/3 | 3/3 | 0.00 | +0.75 | 0.67 | 0.00 | 10 % |
| drama | U2 | 25/0/75 | U2 | U2 | U2 | neighbours | 2/3 | 0/3 | 0.17 | +0.83 | 0.33 | 0.05 | 8 % |
| family | 25/0/75 | U2 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours | 3/3 | 3/3 | 0.17 | +0.94 | 0.64 | 0.08 | 29 % |
| fantasy | 0/25/75 | 25/25/50 | U2 | 25/0/75 | 25/25/50 | three seeds accept | 3/3 | 2/3 | 0.33 | +0.81 | 0.60 | 0.24 | 33 % |
| history | U2 | 0/25/75 | U2 | U2 | U2 | neighbours | 3/3 | 3/3 | 0.17 | +0.90 | 0.50 | 0.10 | 25 % |
| horror | U2 | U2 | U2 | U2 | U2 | exact | 3/3 | 3/3 | 0.00 | +0.97 | 0.50 | 0.00 | 12 % |
| music | 0/25/75 | 0/25/75 | 25/0/75 | 25/0/75 | 0/25/75 | neighbours | 3/3 | 3/3 | 0.17 | +0.93 | 0.67 | 0.10 | 19 % |
| musical | 50/0/50 | R | 25/0/75 | R | 25/25/50 | three seeds accept | 3/3 | 2/3 | 0.50 | +0.60 | 0.53 | 0.39 | 54 % |
| mystery | U2 | U2 | U2 | U2 | U2 | exact | 3/3 | 3/3 | 0.00 | +0.82 | 0.64 | 0.00 | 29 % |
| romance | U2 | 0/25/75 | U2 | U2 | U2 | neighbours | 3/3 | 2/3 | 0.17 | +0.93 | 0.33 | 0.11 | 19 % |
| sci-fi | U2 | U2 | 0/25/75 | U2 | U2 | neighbours | 3/3 | 3/3 | 0.17 | +0.96 | 0.78 | 0.02 | 17 % |
| thriller | U2 | U2 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours | 2/3 | 1/3 | 0.17 | +0.83 | 0.28 | 0.22 | 10 % |
| war | U2 | 0/25/75 | 0/25/75 | 0/25/75 | 25/0/75 | neighbours | 3/3 | 3/3 | 0.17 | +0.94 | 0.83 | 0.24 | 21 % |

## MM-IMDb, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| action | U2 | 25/0/75 | U2 | 25/25/50 | 25/25/50 | neighbours | 3/3 | 2/3 | 0.17 | +0.74 | 0.45 | 0.29 | 44 % |
| adventure | 75/25/0 | 50/0/50 | 0/50/50 | 25/25/50 | 25/25/50 | three seeds accept | 3/3 | 2/3 | 0.58 | +0.02 | 0.26 | 0.20 | 42 % |
| animation | 25/25/50 | 50/0/50 | 0/50/50 | 25/25/50 | 25/25/50 | two seeds accept | 2/3 | 0/3 | 0.33 | +0.75 | 0.23 | 0.41 | 19 % |
| biography | 0/25/75 | 25/25/50 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours | 3/3 | 1/3 | 0.25 | +0.76 | 0.29 | 0.66 | 29 % |
| comedy | 50/25/25 | 0/25/75 | 75/0/25 | centroid | 50/25/25 | three seeds accept | 3/3 | 2/3 | 0.50 | +0.40 | 0.40 | 0.37 | 48 % |
| crime | 75/0/25 | 50/0/50 | 50/0/50 | 75/0/25 | 50/0/50 | neighbours | 3/3 | 3/3 | 0.17 | +0.83 | 0.37 | 0.27 | 31 % |
| documentary | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours | 3/3 | 3/3 | 0.17 | +0.95 | 0.58 | 0.24 | 31 % |
| drama | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | exact | 3/3 | 3/3 | 0.00 | +0.57 | 0.51 | 0.00 | 31 % |
| family | U2 | 25/0/75 | U2 | 25/0/75 | 25/0/75 | neighbours | 3/3 | 2/3 | 0.17 | +0.65 | 0.39 | 0.48 | 40 % |
| fantasy | 0/50/50 | 0/25/75 | 75/0/25 | 0/25/75 | 25/25/50 | two seeds accept | 2/3 | 1/3 | 0.58 | +0.14 | 0.11 | 0.51 | 21 % |
| film-noir | U2 | U2 | U2 | U2 | U2 | exact | 3/3 | 3/3 | 0.00 | +0.14 | 0.27 | 0.00 | 42 % |
| history | 50/25/25 | 0/75/25 | U2 | U2 | U2 | three seeds accept | 3/3 | 0/3 | 0.67 | -0.07 | 0.18 | 0.72 | 40 % |
| horror | 75/0/25 | 0/75/25 | 75/0/25 | 50/0/50 | none (flat) | three seeds accept | 3/3 | 3/3 | 0.50 | +0.42 | 0.55 | 0.10 | 62 % |
| music | 25/50/25 | 0/50/50 | 0/50/50 | 0/50/50 | 0/50/50 | neighbours | 3/3 | 2/3 | 0.17 | +0.52 | 0.38 | 0.29 | 33 % |
| musical | 25/0/75 | 0/50/50 | 25/25/50 | 0/50/50 | none (disagreement) | two seeds accept | 2/3 | 0/3 | 0.33 | +0.21 | 0.08 | 1.09 | 15 % |
| mystery | 50/0/50 | 25/0/75 | centroid | 25/0/75 | 50/0/50 | two seeds accept | 2/3 | 0/3 | 0.33 | +0.73 | 0.08 | 0.58 | 17 % |
| romance | 75/0/25 | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | three seeds accept | 3/3 | 1/3 | 0.33 | +0.76 | 0.27 | 0.23 | 29 % |
| sci-fi | 50/0/50 | 25/0/75 | 25/0/75 | 50/0/50 | 25/25/50 | neighbours | 3/3 | 3/3 | 0.17 | +0.64 | 0.51 | 0.23 | 38 % |
| short | U2 | 25/0/75 | centroid | U2 | U2 | three seeds accept | 3/3 | 2/3 | 0.44 | +0.06 | 0.24 | 1.16 | 27 % |
| sport | 0/25/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | two seeds accept | 2/3 | 0/3 | 0.33 | +0.71 | 0.16 | 0.69 | 23 % |
| thriller | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours | 3/3 | 2/3 | 0.17 | +0.85 | 0.56 | 0.05 | 10 % |
| war | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | exact | 3/3 | 3/3 | 0.00 | +0.74 | 0.37 | 0.00 | 31 % |
| western | centroid | 0/25/75 | centroid | centroid | centroid | three seeds accept | 3/3 | 3/3 | 0.28 | +0.63 | 0.53 | 0.11 | 48 % |

## MM-IMDb, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| action | U2 | U2 | U2 | U2 | U2 | exact | 3/3 | 3/3 | 0.00 | +0.69 | 0.57 | 0.00 | 23 % |
| adventure | 0/50/50 | 50/25/25 | U2 | 50/0/50 | 25/0/75 | two seeds accept | 2/3 | 1/3 | 0.58 | +0.33 | 0.20 | 0.55 | 38 % |
| animation | U2 | 50/0/50 | U2 | 25/0/75 | 0/25/75 | three seeds accept | 3/3 | 3/3 | 0.33 | +0.52 | 0.49 | 0.32 | 50 % |
| biography | U2 | 0/25/75 | 50/0/50 | 0/25/75 | 25/0/75 | three seeds accept | 3/3 | 3/3 | 0.42 | +0.71 | 0.42 | 0.44 | 62 % |
| comedy | 25/0/75 | U2 | U2 | U2 | 25/0/75 | neighbours | 3/3 | 3/3 | 0.17 | +0.92 | 0.68 | 0.00 | 56 % |
| crime | U2 | 0/25/75 | 0/25/75 | U2 | U2 | neighbours | 3/3 | 2/3 | 0.17 | +0.64 | 0.33 | 0.18 | 21 % |
| documentary | 25/0/75 | U2 | U2 | 25/0/75 | 25/0/75 | neighbours | 3/3 | 3/3 | 0.17 | +0.90 | 0.50 | 0.43 | 38 % |
| drama | U2 | U1 | U2 | 0/25/75 | 0/25/75 | two seeds accept | 2/3 | 2/3 | 0.67 | +0.18 | 0.33 | 0.18 | 21 % |
| family | U2 | U2 | U2 | U2 | U2 | exact | 3/3 | 3/3 | 0.00 | +0.73 | 0.50 | 0.00 | 23 % |
| fantasy | 0/25/75 | 0/50/50 | 25/0/75 | 0/50/50 | 0/50/50 | three seeds accept | 3/3 | 2/3 | 0.33 | +0.09 | 0.36 | 0.27 | 46 % |
| film-noir | U2 | 0/25/75 | 0/25/75 | 0/25/75 | U2 | neighbours | 2/3 | 0/3 | 0.17 | +0.37 | 0.07 | 1.70 | 15 % |
| history | 50/25/25 | 0/50/50 | 25/25/50 | 25/25/50 | centroid | three seeds accept | 3/3 | 2/3 | 0.33 | -0.01 | 0.48 | 0.51 | 60 % |
| horror | 0/50/50 | 0/50/50 | 25/75/0 | 25/25/50 | none (flat) | three seeds accept, FLAT | 3/3 | 3/3 | 0.33 | +0.08 | 0.63 | 0.23 | 73 % |
| music | U1 | U2 | U2 | 50/50/0 | none (flat) | three seeds accept | 3/3 | 2/3 | 0.67 | +0.15 | 0.43 | 0.67 | 58 % |
| musical | 50/50/0 | 25/75/0 | 25/75/0 | 25/75/0 | 50/50/0 | neighbours | 3/3 | 3/3 | 0.17 | +0.69 | 0.78 | 0.03 | 31 % |
| mystery | U2 | U2 | U2 | U2 | U2 | exact | 3/3 | 3/3 | 0.00 | +0.85 | 0.44 | 0.00 | 10 % |
| romance | U2 | 0/25/75 | 50/0/50 | 25/0/75 | 25/0/75 | three seeds accept | 3/3 | 2/3 | 0.42 | +0.90 | 0.47 | 0.31 | 40 % |
| sci-fi | 0/25/75 | 0/25/75 | 0/25/75 | 0/25/75 | 0/25/75 | exact | 3/3 | 3/3 | 0.00 | +0.88 | 1.00 | 0.00 | 38 % |
| short | centroid | U2 | U2 | 50/0/50 | 50/0/50 | three seeds accept | 3/3 | 1/3 | 0.44 | +0.41 | 0.37 | 1.14 | 33 % |
| sport | 25/0/75 | U2 | U1 | 25/0/75 | none (disagreement) | two seeds accept | 2/3 | 1/3 | 0.75 | +0.03 | 0.13 | 0.31 | 17 % |
| thriller | 25/0/75 | 0/25/75 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours | 3/3 | 3/3 | 0.17 | +0.78 | 0.62 | 0.01 | 52 % |
| war | 25/0/75 | U2 | 50/0/50 | 25/0/75 | 25/0/75 | three seeds accept | 3/3 | 2/3 | 0.33 | +0.90 | 0.60 | 0.20 | 23 % |
| western | 50/25/25 | 50/0/50 | 25/0/75 | 50/0/50 | 25/25/50 | two seeds accept | 2/3 | 1/3 | 0.33 | +0.64 | 0.27 | 0.31 | 31 % |

## MOSEI multitask, own pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours | 3/3 | 3/3 | 0.17 | +0.41 | 0.47 | 0.04 | 23 % |
| happy | 0/25/75 | U2 | 25/50/25 | 25/25/50 | 25/25/50 | two seeds accept | 2/3 | 2/3 | 0.50 | -0.24 | 0.20 | 0.52 | 42 % |
| sad | 75/0/25 | 75/25/0 | 75/25/0 | 75/0/25 | 75/0/25 | neighbours | 2/3 | 1/3 | 0.17 | +0.40 | 0.08 | 0.19 | 23 % |
| anger | 50/0/50 | 50/0/50 | 75/0/25 | 75/0/25 | 75/0/25 | neighbours | 2/3 | 1/3 | 0.17 | +0.46 | 0.12 | 0.18 | 17 % |
| surprise | 0/50/50 | 75/25/0 | 25/0/75 | 0/25/75 | 0/25/75 | three seeds accept | 3/3 | 2/3 | 0.67 | +0.05 | 0.15 | 0.38 | 25 % |
| disgust | R | 75/0/25 | 50/0/50 | 75/0/25 | 50/0/50 | three seeds accept | 3/3 | 2/3 | 0.33 | +0.43 | 0.56 | 0.15 | 21 % |
| fear | U1 | 50/25/25 | 0/25/75 | 0/25/75 | 25/25/50 | three seeds accept | 3/3 | 2/3 | 0.67 | -0.15 | 0.21 | 0.55 | 50 % |

## MOSEI multitask, own pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | U2 | U2 | 25/75/0 | 25/0/75 | none (disagreement) | two seeds accept | 2/3 | 0/3 | 0.67 | +0.28 | 0.17 | 0.26 | 23 % |
| happy | U1 | U1 | 0/75/25 | U1 | U1 | neighbours | 3/3 | 1/3 | 0.17 | +0.56 | 0.25 | 0.05 | 27 % |
| sad | 25/0/75 | 0/25/75 | 75/25/0 | 50/25/25 | none (disagreement) | two seeds accept | 2/3 | 0/3 | 0.58 | -0.05 | 0.10 | 0.36 | 25 % |
| anger | U1 | 50/50/0 | 25/75/0 | 25/75/0 | 25/75/0 | two seeds accept | 2/3 | 1/3 | 0.33 | +0.16 | 0.21 | 0.27 | 25 % |
| surprise | 25/75/0 | 25/75/0 | 25/75/0 | 25/75/0 | 25/75/0 | exact | 3/3 | 3/3 | 0.00 | +0.70 | 0.25 | 0.00 | 21 % |
| disgust | 75/25/0 | 0/50/50 | 0/25/75 | 50/0/50 | none (flat) | three seeds accept, FLAT | 3/3 | 3/3 | 0.58 | +0.23 | 0.66 | 0.23 | 71 % |
| fear | U2 | U1 | 25/50/25 | 25/75/0 | 0/75/25 | two seeds accept | 2/3 | 1/3 | 0.75 | +0.02 | 0.13 | 0.44 | 31 % |

## MOSEI multitask, own pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | centroid | 25/25/50 | U1 | 50/25/25 | 50/25/25 | two seeds accept | 2/3 | 0/3 | 0.53 | +0.38 | 0.29 | 0.59 | 17 % |
| happy | U1 | 25/25/50 | 25/75/0 | 25/75/0 | 25/75/0 | three seeds accept | 3/3 | 2/3 | 0.50 | +0.60 | 0.46 | 0.19 | 25 % |
| sad | 25/75/0 | 25/75/0 | 50/0/50 | 50/50/0 | none (flat) | three seeds accept | 3/3 | 2/3 | 0.50 | -0.27 | 0.42 | 0.42 | 67 % |
| anger | 25/75/0 | U1 | U1 | U1 | U1 | neighbours | 3/3 | 3/3 | 0.17 | +0.56 | 0.36 | 0.16 | 12 % |
| surprise | R | 50/25/25 | U1 | 75/25/0 | 75/25/0 | two seeds accept | 2/3 | 0/3 | 0.75 | +0.18 | 0.10 | 0.83 | 29 % |
| disgust | 50/0/50 | 0/75/25 | 25/75/0 | U1 | U1 | three seeds accept | 3/3 | 2/3 | 0.58 | +0.59 | 0.23 | 0.26 | 25 % |
| fear | 50/25/25 | centroid | 75/25/0 | 25/25/50 | 50/50/0 | two seeds accept | 2/3 | 2/3 | 0.28 | -0.09 | 0.13 | 1.63 | 31 % |

## MOSEI multitask, own pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 25/0/75 | 0/50/50 | 25/0/75 | 0/25/75 | 0/25/75 | three seeds accept | 3/3 | 1/3 | 0.33 | +0.20 | 0.29 | 0.27 | 42 % |
| happy | 0/75/25 | U1 | U1 | U1 | U1 | neighbours | 3/3 | 2/3 | 0.17 | +0.62 | 0.56 | 0.04 | 12 % |
| sad | 0/50/50 | centroid | 50/25/25 | 25/25/50 | none (flat) | three seeds accept, FLAT | 3/3 | 2/3 | 0.33 | +0.21 | 0.54 | 0.54 | 71 % |
| anger | U1 | 25/75/0 | 0/25/75 | U1 | 25/75/0 | three seeds accept | 3/3 | 2/3 | 0.58 | -0.22 | 0.28 | 0.41 | 52 % |
| surprise | 0/75/25 | 0/50/50 | 25/25/50 | 25/50/25 | none (flat) | three seeds accept, FLAT | 3/3 | 1/3 | 0.33 | -0.07 | 0.44 | 1.05 | 71 % |
| disgust | 75/0/25 | 25/75/0 | 0/75/25 | 25/75/0 | none (disagreement) | two seeds accept | 2/3 | 0/3 | 0.58 | +0.14 | 0.26 | 0.46 | 21 % |
| fear | centroid | 0/25/75 | 25/25/50 | 0/25/75 | none (flat) | three seeds accept | 3/3 | 2/3 | 0.28 | +0.19 | 0.29 | 0.47 | 50 % |

## MOSEI multitask, FactorCL pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 75/25/0 | 75/0/25 | R | 75/25/0 | 75/25/0 | neighbours | 2/3 | 1/3 | 0.25 | +0.36 | 0.13 | 0.36 | 19 % |
| happy | 75/25/0 | 25/25/50 | 75/25/0 | 25/25/50 | 50/0/50 | two seeds accept | 2/3 | 1/3 | 0.33 | +0.05 | 0.12 | 0.74 | 17 % |
| sad | 25/0/75 | 50/0/50 | 75/25/0 | R | 75/0/25 | three seeds accept | 3/3 | 1/3 | 0.50 | +0.63 | 0.33 | 0.17 | 21 % |
| anger | 75/25/0 | R | 75/0/25 | R | 75/0/25 | neighbours | 3/3 | 3/3 | 0.25 | +0.66 | 0.50 | 0.18 | 25 % |
| surprise | 0/25/75 | 25/50/25 | 0/25/75 | 0/25/75 | 0/25/75 | three seeds accept | 3/3 | 3/3 | 0.33 | +0.14 | 0.16 | 0.14 | 27 % |
| disgust | 75/25/0 | R | R | R | R | neighbours | 3/3 | 3/3 | 0.17 | +0.65 | 0.36 | 0.02 | 12 % |
| fear | R | R | R | R | R | exact | 3/3 | 3/3 | 0.00 | +0.79 | 1.00 | 0.00 | 6 % |

## MOSEI multitask, FactorCL pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 0/25/75 | 50/0/50 | 25/75/0 | 0/75/25 | none (flat) | three seeds accept, FLAT | 3/3 | 3/3 | 0.67 | -0.29 | 0.75 | 0.27 | 85 % |
| happy | 0/50/50 | U1 | 50/50/0 | 25/75/0 | 25/50/25 | two seeds accept | 2/3 | 1/3 | 0.50 | +0.22 | 0.32 | 0.45 | 38 % |
| sad | 0/75/25 | U1 | R | U1 | 0/75/25 | two seeds accept | 2/3 | 0/3 | 0.75 | -0.09 | 0.07 | 0.41 | 23 % |
| anger | 75/0/25 | 25/0/75 | 75/25/0 | 75/25/0 | none (flat) | three seeds accept | 3/3 | 2/3 | 0.50 | +0.20 | 0.34 | 0.38 | 48 % |
| surprise | U2 | 75/0/25 | U2 | 25/0/75 | U2 | three seeds accept | 3/3 | 2/3 | 0.50 | +0.25 | 0.28 | 0.61 | 27 % |
| disgust | 0/25/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours | 3/3 | 3/3 | 0.17 | +0.41 | 0.24 | 0.06 | 17 % |
| fear | U2 | 0/75/25 | 50/50/0 | R | none (disagreement) | two seeds accept | 2/3 | 1/3 | 0.75 | -0.08 | 0.10 | 0.77 | 21 % |

## MOSEI multitask, FactorCL pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 25/50/25 | 50/50/0 | 75/25/0 | 50/50/0 | 50/50/0 | three seeds accept | 3/3 | 2/3 | 0.33 | +0.05 | 0.20 | 0.21 | 35 % |
| happy | 25/25/50 | U1 | 0/75/25 | 75/25/0 | 0/75/25 | three seeds accept | 3/3 | 1/3 | 0.50 | +0.25 | 0.42 | 0.34 | 35 % |
| sad | centroid | 50/25/25 | 50/25/25 | 75/25/0 | 50/25/25 | neighbours | 2/3 | 1/3 | 0.11 | +0.35 | 0.16 | 0.49 | 21 % |
| anger | U2 | 0/50/50 | 50/50/0 | 50/50/0 | none (disagreement) | two seeds accept | 2/3 | 1/3 | 0.67 | -0.07 | 0.15 | 0.94 | 21 % |
| surprise | 75/0/25 | 0/25/75 | U1 | 75/0/25 | 75/0/25 | two seeds accept | 2/3 | 0/3 | 0.83 | +0.02 | 0.07 | 0.56 | 27 % |
| disgust | centroid | 25/50/25 | 25/50/25 | centroid | none (disagreement) | neighbours | 2/3 | 0/3 | 0.11 | +0.18 | 0.25 | 0.48 | 12 % |
| fear | 25/25/50 | 75/25/0 | 50/0/50 | 75/0/25 | 75/0/25 | two seeds accept | 2/3 | 0/3 | 0.42 | +0.20 | 0.21 | 0.51 | 25 % |

## MOSEI multitask, FactorCL pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | U1 | 50/25/25 | U1 | 25/75/0 | none (flat) | three seeds accept, FLAT | 3/3 | 3/3 | 0.50 | +0.48 | 0.96 | 0.16 | 98 % |
| happy | 0/50/50 | 25/75/0 | 25/75/0 | 25/75/0 | none (flat) | three seeds accept, FLAT | 3/3 | 3/3 | 0.33 | +0.52 | 0.79 | 0.16 | 88 % |
| sad | 75/25/0 | 0/75/25 | 50/25/25 | centroid | centroid | three seeds accept | 3/3 | 2/3 | 0.50 | +0.20 | 0.20 | 0.37 | 42 % |
| anger | 0/25/75 | 25/0/75 | U1 | 0/75/25 | none (disagreement) | two seeds accept | 2/3 | 2/3 | 0.67 | +0.37 | 0.11 | 0.76 | 21 % |
| surprise | R | 0/25/75 | 75/0/25 | 50/0/50 | 25/25/50 | two seeds accept | 2/3 | 1/3 | 0.67 | +0.16 | 0.22 | 0.72 | 40 % |
| disgust | 0/75/25 | 0/75/25 | 0/75/25 | 0/75/25 | 0/75/25 | exact | 3/3 | 3/3 | 0.00 | +0.52 | 0.20 | 0.00 | 33 % |
| fear | U1 | 75/0/25 | 0/50/50 | U1 | none (disagreement) | two seeds accept | 2/3 | 1/3 | 0.75 | +0.02 | 0.16 | 0.42 | 29 % |

## MOSEI multitask, CoMM pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 50/0/50 | 25/0/75 | 50/25/25 | 25/25/50 | 50/0/50 | two seeds accept | 2/3 | 2/3 | 0.33 | +0.68 | 0.10 | 0.56 | 21 % |
| happy | 25/50/25 | 75/0/25 | centroid | 25/25/50 | none (disagreement) | two seeds accept | 2/3 | 1/3 | 0.36 | +0.49 | 0.21 | 0.35 | 23 % |
| sad | R | 75/0/25 | 75/0/25 | 75/0/25 | none (disagreement) | neighbours | 2/3 | 2/3 | 0.17 | +0.54 | 0.33 | 0.30 | 6 % |
| anger | centroid | U2 | 50/25/25 | U2 | U2 | three seeds accept | 3/3 | 1/3 | 0.53 | +0.45 | 0.26 | 0.20 | 23 % |
| surprise | 0/75/25 | 25/25/50 | 75/0/25 | 0/25/75 | 0/25/75 | two seeds accept | 2/3 | 1/3 | 0.58 | +0.28 | 0.14 | 0.40 | 23 % |
| disgust | U2 | U2 | U2 | U2 | U2 | exact | 3/3 | 3/3 | 0.00 | +0.78 | 0.44 | 0.00 | 10 % |
| fear | R | R | R | R | R | exact | 3/3 | 3/3 | 0.00 | +0.48 | 1.00 | 0.00 | 6 % |

## MOSEI multitask, CoMM pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 25/0/75 | U2 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours | 2/3 | 1/3 | 0.17 | +0.76 | 0.11 | 0.13 | 10 % |
| happy | 0/25/75 | 25/0/75 | 0/25/75 | 0/25/75 | 0/25/75 | neighbours | 3/3 | 3/3 | 0.17 | +0.37 | 0.24 | 0.12 | 27 % |
| sad | R | 50/50/0 | 0/25/75 | 50/50/0 | none (disagreement) | two seeds accept | 2/3 | 1/3 | 0.75 | -0.13 | 0.09 | 0.24 | 31 % |
| anger | 0/25/75 | R | 0/25/75 | 75/25/0 | 75/25/0 | two seeds accept | 2/3 | 2/3 | 0.67 | +0.10 | 0.14 | 0.48 | 23 % |
| surprise | 0/75/25 | U2 | 0/75/25 | U2 | 0/50/50 | two seeds accept | 2/3 | 0/3 | 0.50 | +0.13 | 0.24 | 0.42 | 33 % |
| disgust | R | 75/0/25 | R | R | R | neighbours | 3/3 | 3/3 | 0.17 | +0.50 | 0.64 | 0.00 | 19 % |
| fear | R | 0/50/50 | 0/25/75 | 0/25/75 | none (disagreement) | two seeds accept | 2/3 | 0/3 | 0.75 | -0.31 | 0.08 | 1.12 | 35 % |

## MOSEI multitask, CoMM pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 50/0/50 | 50/0/50 | 0/75/25 | 50/0/50 | 50/0/50 | three seeds accept | 3/3 | 1/3 | 0.50 | +0.44 | 0.29 | 0.25 | 42 % |
| happy | 0/75/25 | 25/50/25 | 50/0/50 | 0/75/25 | 0/75/25 | three seeds accept | 3/3 | 2/3 | 0.50 | +0.69 | 0.30 | 0.36 | 31 % |
| sad | 50/25/25 | 25/0/75 | 0/75/25 | 25/0/75 | 25/0/75 | three seeds accept | 3/3 | 2/3 | 0.58 | +0.36 | 0.35 | 0.38 | 38 % |
| anger | 0/25/75 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | two seeds accept | 2/3 | 0/3 | 0.33 | +0.31 | 0.33 | 0.60 | 21 % |
| surprise | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | exact | 3/3 | 3/3 | 0.00 | +0.30 | 0.25 | 0.00 | 35 % |
| disgust | 25/0/75 | U1 | 50/25/25 | U1 | 50/25/25 | two seeds accept | 2/3 | 0/3 | 0.75 | -0.04 | 0.24 | 0.52 | 33 % |
| fear | 75/25/0 | 75/0/25 | 50/50/0 | 50/50/0 | 50/50/0 | two seeds accept | 2/3 | 1/3 | 0.33 | +0.22 | 0.15 | 0.53 | 15 % |

## MOSEI multitask, CoMM pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 0/50/50 | 0/75/25 | 25/75/0 | U1 | U1 | three seeds accept | 3/3 | 2/3 | 0.33 | +0.51 | 0.25 | 0.19 | 21 % |
| happy | 0/50/50 | 25/50/25 | 0/75/25 | 0/75/25 | 0/50/50 | neighbours | 3/3 | 3/3 | 0.25 | +0.64 | 0.41 | 0.08 | 25 % |
| sad | 50/25/25 | 50/25/25 | 0/50/50 | 25/25/50 | 75/25/0 | two seeds accept | 2/3 | 1/3 | 0.33 | -0.06 | 0.07 | 0.48 | 27 % |
| anger | 25/0/75 | U1 | 0/50/50 | 0/25/75 | 0/25/75 | two seeds accept | 2/3 | 1/3 | 0.67 | -0.14 | 0.14 | 0.38 | 29 % |
| surprise | 75/0/25 | 25/75/0 | 25/50/25 | 25/75/0 | 75/0/25 | two seeds accept | 2/3 | 0/3 | 0.50 | -0.06 | 0.16 | 0.84 | 27 % |
| disgust | 25/75/0 | 50/50/0 | 50/25/25 | 25/75/0 | 25/75/0 | three seeds accept | 3/3 | 2/3 | 0.33 | +0.63 | 0.25 | 0.13 | 29 % |
| fear | R | 75/25/0 | 25/0/75 | R | centroid | two seeds accept | 2/3 | 0/3 | 0.58 | -0.18 | 0.06 | 0.97 | 23 % |

## MOSEI sentiment, own pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours | 3/3 | 3/3 | 0.17 | +0.41 | 0.47 | 0.04 | 23 % |

## MOSEI sentiment, own pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | U2 | U2 | 25/75/0 | 25/0/75 | none (disagreement) | two seeds accept | 2/3 | 0/3 | 0.67 | +0.28 | 0.17 | 0.26 | 23 % |

## MOSEI sentiment, own pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | centroid | 25/25/50 | U1 | 50/25/25 | 50/25/25 | two seeds accept | 2/3 | 0/3 | 0.53 | +0.38 | 0.29 | 0.59 | 17 % |

## MOSEI sentiment, own pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 25/0/75 | 0/50/50 | 25/0/75 | 0/25/75 | 0/25/75 | three seeds accept | 3/3 | 1/3 | 0.33 | +0.20 | 0.29 | 0.27 | 42 % |

## MOSEI sentiment, FactorCL pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 75/25/0 | 75/0/25 | R | 75/25/0 | 75/25/0 | neighbours | 2/3 | 1/3 | 0.25 | +0.36 | 0.13 | 0.36 | 19 % |

## MOSEI sentiment, FactorCL pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 0/25/75 | 50/0/50 | 25/75/0 | 0/75/25 | none (flat) | three seeds accept, FLAT | 3/3 | 3/3 | 0.67 | -0.29 | 0.75 | 0.27 | 85 % |

## MOSEI sentiment, FactorCL pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 25/50/25 | 50/50/0 | 75/25/0 | 50/50/0 | 50/50/0 | three seeds accept | 3/3 | 2/3 | 0.33 | +0.05 | 0.20 | 0.21 | 35 % |

## MOSEI sentiment, FactorCL pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | U1 | 50/25/25 | U1 | 25/75/0 | none (flat) | three seeds accept, FLAT | 3/3 | 3/3 | 0.50 | +0.48 | 0.96 | 0.16 | 98 % |

## MOSEI sentiment, CoMM pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 50/0/50 | 25/0/75 | 50/25/25 | 25/25/50 | 50/0/50 | two seeds accept | 2/3 | 2/3 | 0.33 | +0.68 | 0.10 | 0.56 | 21 % |

## MOSEI sentiment, CoMM pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 25/0/75 | U2 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours | 2/3 | 1/3 | 0.17 | +0.76 | 0.11 | 0.13 | 10 % |

## MOSEI sentiment, CoMM pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 50/0/50 | 50/0/50 | 0/75/25 | 50/0/50 | 50/0/50 | three seeds accept | 3/3 | 1/3 | 0.50 | +0.44 | 0.29 | 0.25 | 42 % |

## MOSEI sentiment, CoMM pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 0/50/50 | 0/75/25 | 25/75/0 | U1 | U1 | three seeds accept | 3/3 | 2/3 | 0.33 | +0.51 | 0.25 | 0.19 | 21 % |

## UR-FUNNY, own pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | R | 25/0/75 | R | 0/75/25 | R | two seeds accept | 2/3 | 0/3 | 0.50 | +0.19 | 0.19 | 0.39 | 31 % |

## UR-FUNNY, own pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 0/25/75 | U2 | 50/0/50 | 0/50/50 | none (flat) | three seeds accept, FLAT | 3/3 | 2/3 | 0.42 | +0.06 | 0.50 | 0.11 | 65 % |

## UR-FUNNY, own pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 50/0/50 | R | 0/50/50 | 75/0/25 | 75/0/25 | three seeds accept | 3/3 | 0/3 | 0.67 | -0.14 | 0.20 | 0.42 | 40 % |

## UR-FUNNY, own pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | U2 | R | U2 | U2 | none (disagreement) | two seeds accept | 2/3 | 1/3 | 0.67 | -0.01 | 0.17 | 0.32 | 40 % |

## UR-FUNNY, FactorCL pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | exact | 3/3 | 3/3 | 0.00 | +0.18 | 1.00 | 0.00 | 6 % |

## UR-FUNNY, FactorCL pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | R | 25/0/75 | 0/50/50 | U2 | none (flat) | three seeds accept, FLAT | 3/3 | 2/3 | 0.75 | -0.03 | 0.88 | 0.28 | 94 % |

## UR-FUNNY, FactorCL pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 75/0/25 | U2 | 25/0/75 | centroid | centroid | three seeds accept | 3/3 | 2/3 | 0.50 | +0.17 | 0.25 | 0.35 | 40 % |

## UR-FUNNY, FactorCL pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | U1 | 0/25/75 | R | 50/50/0 | none (flat) | three seeds accept | 3/3 | 2/3 | 0.92 | -0.07 | 0.34 | 0.41 | 60 % |

## UR-FUNNY, CoMM pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 0/25/75 | 75/0/25 | U2 | 0/25/75 | 0/25/75 | three seeds accept | 3/3 | 3/3 | 0.58 | +0.26 | 0.42 | 0.15 | 44 % |

## UR-FUNNY, CoMM pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 75/25/0 | 50/25/25 | 0/75/25 | U1 | 25/25/50 | three seeds accept | 3/3 | 1/3 | 0.50 | -0.08 | 0.29 | 0.28 | 42 % |

## UR-FUNNY, CoMM pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 0/50/50 | 0/75/25 | 0/25/75 | 0/75/25 | 0/75/25 | three seeds accept | 3/3 | 1/3 | 0.33 | +0.54 | 0.26 | 0.32 | 21 % |

## UR-FUNNY, CoMM pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | U1 | 75/0/25 | 25/50/25 | U1 | U1 | three seeds accept | 3/3 | 2/3 | 0.67 | -0.21 | 0.23 | 0.29 | 44 % |

## MOSI, FactorCL pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 75/0/25 | 75/25/0 | 75/25/0 | 75/25/0 | 75/25/0 | neighbours | 3/3 | 1/3 | 0.17 | +0.62 | 0.50 | 0.29 | 12 % |

## MOSI, FactorCL pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | R | R | R | R | R | exact | 3/3 | 3/3 | 0.00 | +0.54 | 0.67 | 0.00 | 8 % |

## MOSI, FactorCL pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 0/50/50 | 0/75/25 | 25/75/0 | 0/75/25 | 0/75/25 | two seeds accept | 2/3 | 1/3 | 0.33 | +0.15 | 0.11 | 0.73 | 19 % |

## MOSI, FactorCL pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | U2 | 50/0/50 | 0/75/25 | 0/50/50 | 0/50/50 | three seeds accept | 3/3 | 0/3 | 0.67 | -0.06 | 0.28 | 1.84 | 46 % |

## MOSI, CoMM pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | U2 | 50/0/50 | 0/50/50 | 50/25/25 | 75/0/25 | two seeds accept | 2/3 | 0/3 | 0.50 | +0.01 | 0.11 | 2.10 | 23 % |

## MOSI, CoMM pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 75/0/25 | U1 | 25/75/0 | 25/25/50 | 25/25/50 | three seeds accept | 3/3 | 2/3 | 0.67 | +0.02 | 0.35 | 0.44 | 52 % |

## MOSI, CoMM pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 25/50/25 | U1 | 0/75/25 | 25/75/0 | 25/75/0 | three seeds accept | 3/3 | 3/3 | 0.33 | +0.24 | 0.44 | 0.43 | 54 % |

## MOSI, CoMM pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | U1 | U1 | U1 | U1 | 0/75/25 | exact | 3/3 | 3/3 | 0.00 | +0.43 | 0.50 | 0.00 | 50 % |

## MUsTARD, FactorCL pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 50/0/50 | 50/50/0 | R | 50/0/50 | 50/25/25 | two seeds accept | 2/3 | 1/3 | 0.50 | +0.48 | 0.22 | 1.66 | 33 % |

## MUsTARD, FactorCL pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 75/0/25 | U1 | centroid | 50/25/25 | none (flat) | three seeds accept, FLAT | 3/3 | 2/3 | 0.69 | +0.05 | 0.36 | 1.29 | 62 % |

## MUsTARD, FactorCL pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 25/25/50 | 25/50/25 | 75/25/0 | U2 | U2 | two seeds accept | 2/3 | 1/3 | 0.42 | -0.20 | 0.10 | 1.53 | 31 % |

## MUsTARD, FactorCL pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 75/0/25 | 25/75/0 | R | 0/25/75 | 75/0/25 | two seeds accept | 2/3 | 0/3 | 0.58 | -0.10 | 0.06 | 2.59 | 29 % |

## MUsTARD, CoMM pipeline, 54E, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | R | 75/25/0 | 25/75/0 | 50/50/0 | 75/25/0 | two seeds accept | 2/3 | 1/3 | 0.50 | -0.05 | 0.19 | 2.23 | 42 % |

## MUsTARD, CoMM pipeline, A1, 5-10 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | U2 | 50/0/50 | 50/0/50 | 50/25/25 | none (disagreement) | two seeds accept | 2/3 | 1/3 | 0.33 | +0.05 | 0.16 | 1.43 | 35 % |

## MUsTARD, CoMM pipeline, 54E, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 25/50/25 | 50/25/25 | 50/0/50 | 25/75/0 | none (disagreement) | two seeds accept | 2/3 | 1/3 | 0.33 | +0.09 | 0.17 | 2.59 | 25 % |

## MUsTARD, CoMM pipeline, A1, 100 %

| Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement | Seeds accepting V1 | Accepted by the held-out seed | Distance | Rank correlation | Overlap | Regret | Acceptable share of the grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sarcasm | 25/75/0 | 0/25/75 | R | R | 0/25/75 | two seeds accept | 2/3 | 0/3 | 0.83 | -0.15 | 0.06 | 2.93 | 33 % |
