# Exp80: how much of the lower penalty is concentration?

A1 is set, at each preference, to the variance 54E has there (a concentration where 54E is more concentrated, an expansion where it is less), and 54E to the variance of A1. The bandwidth is recomputed at the centroid, as in training. Penalty without gamma. Fraction: part of the difference A1 minus 54E.

| Dataset | Preferences | Pairs | A1 | 54E | A1 concentrated | Fraction by concentration | 54E expanded | Fraction lost by expansion | Concentration lowers the penalty in all seeds |
|---|---|---|---|---|---|---|---|---|---|
| TriFeature | R heavier than own U | held-out | 0.535 (0.536, 0.533, 0.536) | 0.120 (0.119, 0.122, 0.120) | 0.468 (0.464, 0.464, 0.475) | 16 % | 0.156 (0.153, 0.163, 0.151) | 9 % | yes |
| TriFeature | R heavier than own U | training | 0.534 (0.535, 0.532, 0.535) | 0.122 (0.121, 0.124, 0.122) | 0.468 (0.463, 0.464, 0.475) | 16 % | 0.156 (0.153, 0.164, 0.152) | 8 % | yes |
| TriFeature | own U heavier than R | held-out | 0.151 (0.150, 0.154, 0.149) | 0.085 (0.085, 0.086, 0.085) | 0.136 (0.135, 0.139, 0.134) | 23 % | 0.086 (0.086, 0.086, 0.086) | 1 % | yes |
| TriFeature | own U heavier than R | training | 0.152 (0.151, 0.155, 0.150) | 0.085 (0.085, 0.085, 0.085) | 0.137 (0.137, 0.140, 0.134) | 22 % | 0.085 (0.085, 0.086, 0.085) | 1 % | yes |
| TriFeature | all unequal | held-out | 0.343 (0.343, 0.343, 0.343) | 0.103 (0.102, 0.104, 0.102) | 0.302 (0.300, 0.302, 0.304) | 17 % | 0.121 (0.120, 0.125, 0.118) | 8 % | yes |
| TriFeature | all unequal | training | 0.343 (0.343, 0.343, 0.343) | 0.104 (0.103, 0.104, 0.103) | 0.302 (0.300, 0.302, 0.305) | 17 % | 0.121 (0.119, 0.125, 0.119) | 7 % | yes |
| MM-IMDb | R heavier than own U | held-out | 0.622 (0.622, 0.622, 0.622) | 0.528 (0.538, 0.525, 0.521) | 0.615 (0.616, 0.615, 0.614) | 8 % | 0.591 (0.594, 0.590, 0.591) | 68 % | yes |
| MM-IMDb | R heavier than own U | training | 0.613 (0.613, 0.614, 0.613) | 0.465 (0.472, 0.463, 0.461) | 0.586 (0.586, 0.586, 0.584) | 19 % | 0.564 (0.562, 0.564, 0.565) | 67 % | yes |
| MM-IMDb | own U heavier than R | held-out | 0.087 (0.086, 0.087, 0.087) | 0.085 (0.085, 0.085, 0.085) | 0.086 (0.085, 0.086, 0.086) | 67 % | 0.085 (0.086, 0.085, 0.085) | 12 % | yes |
| MM-IMDb | own U heavier than R | training | 0.096 (0.096, 0.095, 0.096) | 0.087 (0.087, 0.088, 0.088) | 0.093 (0.092, 0.093, 0.094) | 33 % | 0.088 (0.088, 0.088, 0.088) | 9 % | yes |
| MM-IMDb | all unequal | held-out | 0.354 (0.354, 0.354, 0.354) | 0.306 (0.311, 0.305, 0.303) | 0.350 (0.351, 0.350, 0.350) | 9 % | 0.338 (0.340, 0.338, 0.338) | 67 % | yes |
| MM-IMDb | all unequal | training | 0.354 (0.354, 0.354, 0.355) | 0.276 (0.279, 0.275, 0.274) | 0.339 (0.339, 0.340, 0.339) | 19 % | 0.326 (0.325, 0.326, 0.326) | 63 % | yes |
| AV-MNIST | R heavier than own U | held-out | 0.619 (0.619, 0.619, 0.619) | 0.593 (0.595, 0.595, 0.589) | 0.616 (0.616, 0.616, 0.615) | 13 % | 0.605 (0.605, 0.605, 0.605) | 47 % | yes |
| AV-MNIST | R heavier than own U | training | 0.616 (0.616, 0.616, 0.615) | 0.576 (0.576, 0.577, 0.575) | 0.610 (0.610, 0.610, 0.610) | 14 % | 0.596 (0.596, 0.596, 0.595) | 49 % | yes |
| AV-MNIST | own U heavier than R | held-out | 0.089 (0.089, 0.089, 0.089) | 0.086 (0.086, 0.086, 0.086) | 0.086 (0.086, 0.086, 0.087) | 84 % | 0.088 (0.088, 0.089, 0.088) | 80 % | yes |
| AV-MNIST | own U heavier than R | training | 0.092 (0.091, 0.092, 0.092) | 0.086 (0.086, 0.086, 0.086) | 0.088 (0.088, 0.088, 0.088) | 70 % | 0.089 (0.088, 0.090, 0.089) | 57 % | yes |
| AV-MNIST | all unequal | held-out | 0.354 (0.354, 0.354, 0.354) | 0.339 (0.340, 0.340, 0.338) | 0.351 (0.351, 0.351, 0.351) | 21 % | 0.347 (0.347, 0.347, 0.346) | 50 % | yes |
| AV-MNIST | all unequal | training | 0.354 (0.354, 0.354, 0.354) | 0.331 (0.331, 0.332, 0.331) | 0.349 (0.349, 0.349, 0.349) | 21 % | 0.342 (0.342, 0.343, 0.342) | 50 % | yes |

