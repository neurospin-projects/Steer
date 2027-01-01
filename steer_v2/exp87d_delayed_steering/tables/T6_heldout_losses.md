# Held-out losses without preference weights

Mean of three seeds; lower is better. The same two versions of the unique losses are measured for every model, whatever it was trained with. Three seeds. One star: same sign in the three seeds (consistent). Two stars: the 95 % t interval over seeds also excludes zero (supported, as defined in the protocol).

| Loss | Negatives of the test loss, preference | P (plain) | A1 | A1-delayed | 54E | 54E-delayed | A1-delayed - A1 | 54E-delayed - 54E | difference |
|---|---|---|---|---|---|---|---|---|---|
| TriFeature, L_R | centroid | 2.380 | 2.395 | 2.398 | 2.471 | 2.495 | +0.003 | +0.025 | +0.022 |
| TriFeature, L_R | own vertex | 2.380 | 2.338 | 2.344 | 2.291 | 2.298 | +0.006 | +0.007 ** | +0.002 |
| TriFeature, L_U1 | as trained, weighted, centroid | 0.827 | 0.825 | 0.827 | 1.102 | 1.111 | +0.002 | +0.009 | +0.007 |
| TriFeature, L_U1 | as trained, weighted, own vertex | 0.827 | 0.821 | 0.827 | 0.907 | 0.913 | +0.005 | +0.006 * | +0.001 |
| TriFeature, L_U2 | as trained, weighted, centroid | 0.200 | 0.199 | 0.199 | 0.417 | 0.493 | +0.000 | +0.075 | +0.075 * |
| TriFeature, L_U2 | as trained, weighted, own vertex | 0.200 | 0.181 | 0.185 | 0.224 | 0.226 | +0.004 | +0.002 * | -0.002 |
| TriFeature, L_U1 | ordinary, centroid | 0.643 | 0.635 | 0.636 | 0.845 | 0.854 | +0.002 | +0.008 | +0.007 |
| TriFeature, L_U1 | ordinary, own vertex | 0.643 | 0.640 | 0.645 | 0.731 | 0.738 | +0.005 | +0.007 | +0.002 |
| TriFeature, L_U2 | ordinary, centroid | 0.138 | 0.141 | 0.137 | 0.280 | 0.336 | -0.004 | +0.057 * | +0.060 * |
| TriFeature, L_U2 | ordinary, own vertex | 0.138 | 0.132 | 0.130 | 0.202 | 0.200 | -0.002 * | -0.001 | +0.001 |
| MM-IMDb, L_R | centroid | 3.715 | 3.665 | 3.683 | 3.625 | 3.795 | +0.018 * | +0.170 ** | +0.151 ** |
| MM-IMDb, L_R | own vertex | 3.715 | 3.691 | 3.709 | 3.774 | 4.214 | +0.018 * | +0.441 ** | +0.423 ** |
| MM-IMDb, L_U1 | as trained, weighted, centroid | 0.716 | 0.720 | 0.716 | 0.750 | 0.874 | -0.004 ** | +0.125 * | +0.128 * |
| MM-IMDb, L_U1 | as trained, weighted, own vertex | 0.716 | 0.714 | 0.713 | 0.750 | 0.766 | -0.001 | +0.016 ** | +0.016 ** |
| MM-IMDb, L_U2 | as trained, weighted, centroid | 0.074 | 0.072 | 0.073 | 0.073 | 0.072 | +0.000 | -0.001 | -0.001 |
| MM-IMDb, L_U2 | as trained, weighted, own vertex | 0.074 | 0.052 | 0.053 | 0.054 | 0.054 | +0.001 * | -0.000 | -0.001 ** |
| MM-IMDb, L_U1 | ordinary, centroid | 0.693 | 0.695 | 0.692 | 0.714 | 0.829 | -0.003 ** | +0.114 * | +0.118 * |
| MM-IMDb, L_U1 | ordinary, own vertex | 0.693 | 0.689 | 0.689 | 0.722 | 0.733 | -0.001 * | +0.011 ** | +0.012 ** |
| MM-IMDb, L_U2 | ordinary, centroid | 0.069 | 0.068 | 0.068 | 0.068 | 0.067 | +0.000 | -0.000 | -0.000 |
| MM-IMDb, L_U2 | ordinary, own vertex | 0.069 | 0.049 | 0.050 | 0.051 | 0.051 | +0.001 * | -0.000 | -0.001 ** |
