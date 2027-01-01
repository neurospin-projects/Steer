# Held-out losses without preference weights

Mean of three seeds; lower is better. The same two versions of the unique losses are measured for every model, whatever it was trained with. Three seeds. One star: same sign in the three seeds (consistent). Two stars: the 95 % t interval over seeds also excludes zero (supported, as defined in the protocol).

| Loss | Negatives of the test loss, preference | P (plain) | A1-standard | A1 | 54E-standard | 54E | without penalty | with penalty | interaction |
|---|---|---|---|---|---|---|---|---|---|
| TriFeature, L_R | centroid | 2.380 | 2.362 | 2.395 | 2.419 | 2.471 | +0.034 ** | +0.052 ** | +0.018 * |
| TriFeature, L_R | own vertex | 2.380 | 2.331 | 2.338 | 2.272 | 2.291 | +0.006 * | +0.019 ** | +0.012 |
| TriFeature, L_U1 | as trained, weighted, centroid | 0.827 | 0.959 | 0.825 | 1.274 | 1.102 | -0.133 ** | -0.172 ** | -0.039 ** |
| TriFeature, L_U1 | as trained, weighted, own vertex | 0.827 | 0.950 | 0.821 | 1.021 | 0.907 | -0.129 ** | -0.114 ** | +0.015 ** |
| TriFeature, L_U2 | as trained, weighted, centroid | 0.200 | 0.267 | 0.199 | 0.512 | 0.417 | -0.069 ** | -0.095 ** | -0.026 ** |
| TriFeature, L_U2 | as trained, weighted, own vertex | 0.200 | 0.252 | 0.181 | 0.266 | 0.224 | -0.071 ** | -0.041 ** | +0.029 ** |
| TriFeature, L_U1 | ordinary, centroid | 0.643 | 0.659 | 0.635 | 0.877 | 0.845 | -0.024 ** | -0.032 ** | -0.008 * |
| TriFeature, L_U1 | ordinary, own vertex | 0.643 | 0.664 | 0.640 | 0.739 | 0.731 | -0.024 * | -0.008 | +0.016 * |
| TriFeature, L_U2 | ordinary, centroid | 0.138 | 0.131 | 0.141 | 0.254 | 0.280 | +0.009 ** | +0.025 ** | +0.016 ** |
| TriFeature, L_U2 | ordinary, own vertex | 0.138 | 0.122 | 0.132 | 0.150 | 0.202 | +0.009 ** | +0.052 ** | +0.043 ** |
| MM-IMDb, L_R | centroid | 3.715 | 3.659 | 3.665 | 3.622 | 3.625 | +0.006 | +0.003 | -0.003 |
| MM-IMDb, L_R | own vertex | 3.715 | 3.690 | 3.691 | 3.772 | 3.774 | +0.001 | +0.001 | +0.001 |
| MM-IMDb, L_U1 | as trained, weighted, centroid | 0.716 | 0.712 | 0.720 | 0.760 | 0.750 | +0.008 * | -0.010 * | -0.018 * |
| MM-IMDb, L_U1 | as trained, weighted, own vertex | 0.716 | 0.706 | 0.714 | 0.740 | 0.750 | +0.008 ** | +0.010 ** | +0.002 |
| MM-IMDb, L_U2 | as trained, weighted, centroid | 0.074 | 0.073 | 0.072 | 0.077 | 0.073 | -0.001 * | -0.004 * | -0.003 * |
| MM-IMDb, L_U2 | as trained, weighted, own vertex | 0.074 | 0.053 | 0.052 | 0.055 | 0.054 | -0.001 ** | -0.001 * | +0.000 * |
| MM-IMDb, L_U1 | ordinary, centroid | 0.693 | 0.673 | 0.695 | 0.710 | 0.714 | +0.022 ** | +0.005 * | -0.017 * |
| MM-IMDb, L_U1 | ordinary, own vertex | 0.693 | 0.667 | 0.689 | 0.696 | 0.722 | +0.022 ** | +0.026 ** | +0.004 * |
| MM-IMDb, L_U2 | ordinary, centroid | 0.069 | 0.066 | 0.068 | 0.068 | 0.068 | +0.002 ** | -0.000 | -0.002 * |
| MM-IMDb, L_U2 | ordinary, own vertex | 0.069 | 0.048 | 0.049 | 0.049 | 0.051 | +0.001 ** | +0.002 ** | +0.000 * |
| AV-MNIST, L_R | centroid | 4.756 | 4.756 | 4.762 | 4.732 | 4.733 | +0.005 * | +0.002 | -0.004 |
| AV-MNIST, L_R | own vertex | 4.756 | 4.760 | 4.764 | 4.710 | 4.709 | +0.003 | -0.000 | -0.003 |
| AV-MNIST, L_U1 | as trained, weighted, centroid | 0.242 | 0.240 | 0.242 | 0.587 | 0.630 | +0.002 * | +0.043 | +0.041 |
| AV-MNIST, L_U1 | as trained, weighted, own vertex | 0.242 | 0.234 | 0.236 | 0.267 | 0.274 | +0.002 ** | +0.006 ** | +0.005 ** |
| AV-MNIST, L_U2 | as trained, weighted, centroid | 0.462 | 0.463 | 0.461 | 0.497 | 0.501 | -0.001 | +0.003 | +0.004 |
| AV-MNIST, L_U2 | as trained, weighted, own vertex | 0.462 | 0.450 | 0.449 | 0.447 | 0.448 | -0.000 | +0.001 | +0.001 * |
| AV-MNIST, L_U1 | ordinary, centroid | 0.237 | 0.234 | 0.238 | 0.571 | 0.614 | +0.004 ** | +0.043 | +0.039 |
| AV-MNIST, L_U1 | ordinary, own vertex | 0.237 | 0.228 | 0.232 | 0.263 | 0.268 | +0.003 ** | +0.005 ** | +0.002 |
| AV-MNIST, L_U2 | ordinary, centroid | 0.475 | 0.475 | 0.475 | 0.513 | 0.516 | -0.001 | +0.004 | +0.004 |
| AV-MNIST, L_U2 | ordinary, own vertex | 0.475 | 0.463 | 0.463 | 0.466 | 0.467 | +0.000 | +0.001 | +0.000 |
