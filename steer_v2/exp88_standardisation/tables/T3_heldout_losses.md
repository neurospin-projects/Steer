# Held-out losses without weights

Definitions of Exp74: new pairs, ordinary loss, no preference weight, stored statistics. First three columns: centroid (lower is better). Own gain: loss at the centroid minus loss at the vertex of the objective (positive = the vertex specialises). *: same sign in three seeds. Never compared with training logs.

| Dataset | Model | L_R, C | L_U1, C | L_U2, C | Own gain, R | Own gain, U1 | Own gain, U2 |
|---|---|---|---|---|---|---|---|
| TriFeature | P (plain) | 2.380 | 0.827 | 0.200 | – | – | – |
| TriFeature | P-Std | 2.410 | 0.840 | 0.205 | – | – | – |
| TriFeature | A1 | 2.395 | 0.825 | 0.199 | +0.058* | +0.004 | +0.017* |
| TriFeature | A1-PrefStd | 2.437 | 0.829 | 0.197 | +0.070* | -0.003* | +0.014* |
| TriFeature | 54E | 2.471 | 1.102 | 0.417 | +0.180* | +0.195* | +0.193* |
| TriFeature | 54E-FixedStd | 6.678 | 6.712 | 8.987 | +1.839* | +1.601* | +2.978* |
| TriFeature | 54E-PrefStd | 2.476 | 1.082 | 0.359 | +0.127* | +0.146* | +0.132* |
| MM-IMDb | P (plain) | 3.715 | 0.716 | 0.074 | – | – | – |
| MM-IMDb | P-Std | 3.400 | 0.720 | 0.069 | – | – | – |
| MM-IMDb | A1 | 3.665 | 0.720 | 0.072 | -0.026* | +0.006* | +0.020* |
| MM-IMDb | A1-PrefStd | 3.371 | 0.723 | 0.063 | -0.040* | +0.008* | +0.011* |
| MM-IMDb | 54E | 3.625 | 0.750 | 0.073 | -0.148* | -0.000 | +0.019* |
| MM-IMDb | 54E-FixedStd | 3.112 | 0.817 | 0.076 | +0.057* | +0.047* | +0.009* |
| MM-IMDb | 54E-PrefStd | 3.384 | 0.736 | 0.064 | -0.039* | +0.019* | +0.011* |
| AV-MNIST | P (plain) | 4.756 | 0.242 | 0.462 | – | – | – |
| AV-MNIST | P-Std | 4.760 | 0.235 | 0.461 | – | – | – |
| AV-MNIST | A1 | 4.762 | 0.242 | 0.461 | -0.002 | +0.006* | +0.012* |
| AV-MNIST | A1-PrefStd | 4.755 | 0.241 | 0.466 | -0.004* | +0.010* | +0.013* |
| AV-MNIST | 54E | 4.733 | 0.630 | 0.501 | +0.024* | +0.356* | +0.053* |
| AV-MNIST | 54E-FixedStd | 4.734 | 0.467 | 0.488 | +0.036* | +0.194* | +0.034* |
| AV-MNIST | 54E-PrefStd | 4.756 | 0.339 | 0.468 | +0.045* | +0.083* | +0.020* |
