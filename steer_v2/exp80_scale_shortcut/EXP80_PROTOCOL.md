# EXP80 protocol: does the removal penalty of 54E admit a scaling shortcut?

Written before any score of this experiment. Requested on 2026-12-26. Existing checkpoints only: A1 and 54E, TriFeature, MM-IMDb, AV-MNIST, seeds 42, 43, 44, 16 preferences. No training, no change of architecture. Mechanistic diagnostic.

## What the code implies
Encoder output before normalisation g, after normalisation h = g / |g|. Heads (linear, ReLU, linear, normalisation) and penalty receive h only.

    P = (l_R W + l_U B) / (V + e),  B = V - W,  e = 1e-6,  K = 1/2 (h'h)^2 + 1/2 mean of three Gaussians (bandwidth: median distance on training data at the centroid)

1. **Magnitude.** g -> s g leaves h unchanged: penalty, losses and predictions cannot change.
2. **Only the share counts.** For e << V: P = l_U + (l_R - l_U) W / V. For l_R = l_U the penalty is constant.
3. **Concentration.** h -> normalise(mean + s (h - mean)) can make h almost constant without a change of |g|. For small distances 1 - K is proportional to the squared distance, so W / V tends to a constant, the share of ordinary variance. Concentration is free of charge asymptotically and changes P only through the curvature of the kernel. Whether it lowers P must be measured. Prediction from (2): if it lowers W / V, it helps the preferences with l_R > l_U and hurts those with l_U > l_R.
4. **Heads.** A head can undo s exactly with weights / s and a changed bias. Concentration alone removes no information.

The variance reported in Exp78 was that of h (between 0 and 1): it measured concentration, not magnitude.

## Measurements
1. Every preference: variance and mean norm of g, relative variance of g, variance of h, effective rank, spectrum; L_R, L_U1, L_U2 on training and held-out pairs (code of Exp74); probe scores.
2. AV-MNIST: concentration and held-out L_U1 over the 16 preferences and the snapshots at epochs 10, 30, 50, 70, 100. Also the same loss computed on the encoder output without the head (centred, standardised): is the information lost in the encoder or in the head?
3. s = 1, 0.5, 0.1, 0.01, for (a) g before normalisation, (b) h without renormalisation (hypothetical network), (c) concentration. Penalty with the bandwidth kept and recomputed; losses with the trained heads and with heads that undo s; probe trained at s = 1 and applied unchanged, and probe refitted.
   Matched control: A1 concentrated to the variance of 54E, and 54E expanded to the variance of A1, same preference and seed. Fraction of the A1 to 54E change of P that concentration reproduces.
4. Probes on [h1, h2] after: none (g), one global scale, standardisation of g, L2 (h), h centred with one global scale, h standardised (benchmark). All statistics from training data. Regularisation chosen on validation from one wide grid for all.
   Diversity: reproducible span of Exp69 (preferences chosen on two seeds, scored on the third).
5. Isotropy: normalised spectra; variance ratio to the centroid along each principal direction (spread of its logarithm: 0 = isotropic; noise level from two halves of the test data); share of the variance explained by each label; linear CKA between preferences.

## Reading, fixed now
- *Shortcut through magnitude*: only if (a) changes P.
- *Shortcut through concentration*: P of A1 falls when concentrated to the variance of 54E, in the three seeds. Size = the fraction above. Below 10 % negligible, 10 to 50 % partial, above 50 % dominant.
- *Directional specialisation survives*: the span after centring with one global scale is above 0 in the three seeds, and the spread of the log ratios is above the noise level.
- *Variance explains the AV-MNIST failure*: held-out L_U1 recovers at U1, follows concentration over preferences and epochs, and the concentration control reproduces it. If a head that undoes s removes the effect, concentration is not sufficient by itself.
- Correlations are descriptive: preferences are not independent samples. Negative results are reported.
