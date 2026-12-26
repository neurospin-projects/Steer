# Exp84: reliability next to steering

A1: state without the penalty. Span and rank correlation of 54E: Exp78, four heads, 100 % of the labels, mean over the tasks (range); units differ between datasets. Six rows, four datasets: no test and no causal claim.

| Dataset | B/V in A1 | B/V in A1, same length | Gradient agreement in A1 | Span of 54E | Rank correlation between seeds | B/V of 54E over the 16 preferences, encoder 1; 2 |
|---|---|---|---|---|---|---|
| TriFeature | 0.141 | – | 0.87 | 28.7 (5.3 to 41.9) | 0.95 | 0.00 to 0.97; 0.00 to 0.94 |
| MM-IMDb | 0.006 | 0.006 | 0.09 | 2.7 (-0.7 to 5.7) | 0.55 | 0.00 to 0.23; -0.00 to 0.16 |
| MOSEI, ours | 0.015 | 0.018 | 0.13 | 2.4 (1.2 to 5.3) | 0.28 | 0.01 to 0.14; 0.00 to 0.17 |
| MOSEI, FactorCL pipeline | 0.113 | 0.041 | 0.43 | 0.4 (-0.5 to 2.5) | 0.14 | -0.00 to 0.78; -0.00 to 0.81 |
| MOSEI, CoMM pipeline | 0.112 | 0.093 | 0.78 | 1.2 (-1.0 to 2.8) | 0.33 | -0.04 to 0.72; -0.02 to 0.80 |
| AV-MNIST | 0.011 | – | 0.06 | 2.0 (2.0 to 2.0) | 0.67 | 0.01 to 0.08; 0.00 to 0.06 |
