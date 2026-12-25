# Exp69 Q6: common effect of the preference and task-specific part

Double centering per seed. Reproducible size: square root of the mean product between seeds, in points (negative = seeds disagree). p: tasks matched at random between seeds. Diagnostic only.

| Dataset | Labels | Model | Representation | Common effect | Task-specific part | Same, single seed (includes noise) | Correlation between seeds | p | Share of the reproducible effect that is task-specific | Test: common | Test: task-specific | Test: correlation | Test: p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | 5-10 % | A1 | [r1, u1, r2, u2] | 0.79 | 0.86 | 0.94 | +0.84 | 0.028 | 54 % | 0.97 | 0.85 | +0.95 | 0.028 |
| TriFeature | 5-10 % | A1 | [h1, h2] | 0.29 | 2.09 | 2.13 | +0.98 | 0.028 | 98 % | 0.36 | 1.80 | +0.99 | 0.028 |
| TriFeature | 5-10 % | 54E | [r1, u1, r2, u2] | 4.60 | 9.92 | 10.09 | +0.98 | 0.028 | 82 % | 5.30 | 10.35 | +0.98 | 0.028 |
| TriFeature | 5-10 % | 54E | [h1, h2] | 4.24 | 16.00 | 16.06 | +1.00 | 0.028 | 93 % | 4.01 | 15.04 | +1.00 | 0.028 |
| MM-IMDb | 5-10 % | A1 | [r1, u1, r2, u2] | 0.96 | 0.63 | 0.76 | +0.70 | 0.001 | 30 % | 0.73 | 0.45 | +0.55 | 0.001 |
| MM-IMDb | 5-10 % | A1 | [h1, h2] | 0.42 | 0.51 | 0.60 | +0.72 | 0.001 | 60 % | 0.42 | 0.44 | +0.64 | 0.001 |
| MM-IMDb | 5-10 % | 54E | [r1, u1, r2, u2] | 1.02 | 0.71 | 1.02 | +0.48 | 0.001 | 33 % | 1.14 | 0.82 | +0.64 | 0.001 |
| MM-IMDb | 5-10 % | 54E | [h1, h2] | 1.51 | 1.04 | 1.37 | +0.58 | 0.001 | 32 % | 1.54 | 0.95 | +0.58 | 0.001 |
| MOSEI multitask, own pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0.08 | 0.17 | 0.33 | +0.27 | 0.037 | 80 % | 0.24 | 0.22 | +0.33 | 0.003 |
| MOSEI multitask, own pipeline | 5-10 % | A1 | [h1, h2] | -0.02 | 0.13 | 0.25 | +0.26 | 0.010 | – | 0.13 | 0.17 | +0.36 | 0.004 |
| MOSEI multitask, own pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0.14 | 0.20 | 0.48 | +0.13 | 0.063 | 67 % | 0.51 | 0.43 | +0.52 | 0.001 |
| MOSEI multitask, own pipeline | 5-10 % | 54E | [h1, h2] | 0.35 | 0.39 | 0.57 | +0.48 | 0.001 | 55 % | 0.78 | 0.72 | +0.69 | 0.001 |
| MOSEI multitask, FactorCL pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | -0.11 | 0.24 | 0.54 | +0.23 | 0.044 | – | 0.13 | 0.22 | +0.32 | 0.006 |
| MOSEI multitask, FactorCL pipeline | 5-10 % | A1 | [h1, h2] | 0.16 | 0.29 | 0.43 | +0.45 | 0.002 | 75 % | 0.17 | 0.30 | +0.51 | 0.002 |
| MOSEI multitask, FactorCL pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0.54 | 0.53 | 0.75 | +0.52 | 0.001 | 49 % | 0.39 | 0.48 | +0.51 | 0.001 |
| MOSEI multitask, FactorCL pipeline | 5-10 % | 54E | [h1, h2] | 0.24 | 0.51 | 0.70 | +0.55 | 0.001 | 83 % | 0.22 | 0.60 | +0.61 | 0.001 |
| MOSEI multitask, CoMM pipeline | 5-10 % | A1 | [r1, u1, r2, u2] | 0.14 | 0.16 | 0.54 | +0.09 | 0.252 | 56 % | 0.25 | 0.22 | +0.25 | 0.022 |
| MOSEI multitask, CoMM pipeline | 5-10 % | A1 | [h1, h2] | 0.15 | 0.28 | 0.44 | +0.42 | 0.001 | 78 % | 0.24 | 0.33 | +0.55 | 0.001 |
| MOSEI multitask, CoMM pipeline | 5-10 % | 54E | [r1, u1, r2, u2] | 0.53 | 0.65 | 0.82 | +0.63 | 0.001 | 60 % | 0.75 | 0.57 | +0.67 | 0.001 |
| MOSEI multitask, CoMM pipeline | 5-10 % | 54E | [h1, h2] | 0.41 | 0.40 | 0.67 | +0.37 | 0.001 | 49 % | 0.59 | 0.59 | +0.61 | 0.001 |
| TriFeature | 100 % | A1 | [r1, u1, r2, u2] | 0.82 | 0.58 | 1.04 | +0.34 | 0.083 | 34 % | 0.87 | 0.91 | +0.78 | 0.028 |
| TriFeature | 100 % | A1 | [h1, h2] | 0.99 | 0.78 | 1.27 | +0.35 | 0.167 | 38 % | 0.80 | 0.59 | +0.42 | 0.056 |
| TriFeature | 100 % | 54E | [r1, u1, r2, u2] | 5.85 | 9.58 | 9.77 | +0.97 | 0.028 | 73 % | 7.06 | 10.29 | +0.98 | 0.028 |
| TriFeature | 100 % | 54E | [h1, h2] | 6.50 | 9.20 | 9.41 | +0.96 | 0.028 | 67 % | 6.95 | 9.87 | +0.98 | 0.028 |
| MM-IMDb | 100 % | A1 | [r1, u1, r2, u2] | 0.58 | 0.52 | 0.82 | +0.41 | 0.001 | 44 % | 0.70 | 0.35 | +0.30 | 0.001 |
| MM-IMDb | 100 % | A1 | [h1, h2] | 0.40 | 0.40 | 0.63 | +0.40 | 0.001 | 50 % | 0.38 | 0.33 | +0.43 | 0.001 |
| MM-IMDb | 100 % | 54E | [r1, u1, r2, u2] | 0.97 | 0.63 | 1.15 | +0.31 | 0.001 | 30 % | 1.09 | 0.43 | +0.20 | 0.001 |
| MM-IMDb | 100 % | 54E | [h1, h2] | 0.72 | 0.93 | 1.58 | +0.35 | 0.001 | 63 % | 0.79 | 0.59 | +0.36 | 0.001 |
| MOSEI multitask, own pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0.15 | 0.12 | 0.55 | +0.04 | 0.334 | 36 % | 0.22 | 0.32 | +0.32 | 0.009 |
| MOSEI multitask, own pipeline | 100 % | A1 | [h1, h2] | 0.18 | 0.17 | 0.46 | +0.15 | 0.066 | 47 % | 0.05 | 0.16 | +0.23 | 0.006 |
| MOSEI multitask, own pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0.61 | 0.30 | 0.89 | +0.11 | 0.125 | 19 % | 0.96 | 0.47 | +0.46 | 0.001 |
| MOSEI multitask, own pipeline | 100 % | 54E | [h1, h2] | 0.81 | 0.58 | 0.93 | +0.38 | 0.001 | 34 % | 1.04 | 0.51 | +0.41 | 0.001 |
| MOSEI multitask, FactorCL pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0.30 | 0.27 | 0.69 | +0.15 | 0.052 | 45 % | 0.31 | 0.23 | +0.17 | 0.030 |
| MOSEI multitask, FactorCL pipeline | 100 % | A1 | [h1, h2] | 0.15 | 0.30 | 0.62 | +0.24 | 0.005 | 81 % | 0.23 | 0.29 | +0.35 | 0.004 |
| MOSEI multitask, FactorCL pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0.22 | 0.22 | 0.81 | +0.07 | 0.155 | 51 % | 0.18 | 0.33 | +0.28 | 0.005 |
| MOSEI multitask, FactorCL pipeline | 100 % | 54E | [h1, h2] | 0.27 | 0.32 | 0.74 | +0.18 | 0.001 | 58 % | 0.15 | 0.23 | +0.14 | 0.025 |
| MOSEI multitask, CoMM pipeline | 100 % | A1 | [r1, u1, r2, u2] | 0.22 | 0.31 | 0.69 | +0.21 | 0.057 | 68 % | 0.36 | 0.15 | +0.08 | 0.175 |
| MOSEI multitask, CoMM pipeline | 100 % | A1 | [h1, h2] | 0.23 | 0.31 | 0.55 | +0.31 | 0.001 | 64 % | 0.24 | 0.14 | +0.12 | 0.118 |
| MOSEI multitask, CoMM pipeline | 100 % | 54E | [r1, u1, r2, u2] | 0.49 | 0.43 | 0.85 | +0.26 | 0.014 | 43 % | 0.61 | 0.35 | +0.31 | 0.002 |
| MOSEI multitask, CoMM pipeline | 100 % | 54E | [h1, h2] | 0.33 | -0.06 | 0.81 | -0.01 | 0.505 | – | 0.51 | 0.29 | +0.21 | 0.004 |
