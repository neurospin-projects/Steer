# EXP80: no magnitude shortcut, a partial concentration effect, and directional steering survives scale control

A1 and 54E, TriFeature, MM-IMDb and AV-MNIST, seeds 42, 43, 44, all 16 preferences. Existing checkpoints only, no training. The readings were fixed in [the protocol](EXP80_PROTOCOL.md) before the scores. Losses at factor 1 reproduce Exp74 on the same batches (difference at most 1.2e-5).

## Answers

1. **Is the penalty partially satisfied through global scaling?** Through the magnitude: no, this is impossible in our network. Through *concentration* (all outputs move towards one common direction): partly.
2. **Does directional specialisation remain after controlling for scale?** Yes, on the three datasets and in every seed. On MM-IMDb about half of the span disappears.
3. **Does the encoder keep useful information despite the lower variance?** At the centroid mostly yes, with small losses on TriFeature and MM-IMDb. At R on TriFeature no: deformation and texture are really suppressed.
4. **Does the variance reduction explain the AV-MNIST failure?** Not by itself. It accompanies the failure, but concentrating A1 to the same level reproduces only 13 % of it.
5. **Is a scale-invariant penalty or a variance constraint justified?** The penalty is already invariant to magnitude. A correction for concentration is a legitimate ablation, but these results give no reason to expect better downstream scores.

**Correction.** I said earlier that the penalty "shrinks the encoder outputs". This was wrong. The variance of Exp78 was measured after L2 normalisation, so it measures concentration. On AV-MNIST the raw norm of 54E is *larger* at the centroid (25.5) than in A1 (5.3): a common offset grows.

## 1. Analysis of the implemented penalty

    h = g / |g|,   P = (l_R W + l_U B) / (V + e),   B = V - W,   e = 1e-6
    for V >> e:    P = l_U + (l_R - l_U) W / V

- Heads and penalty receive only h. Multiplying g by any factor changes nothing.
- P depends on the *share* W / V, not on the amount of variance.
- When l_R = l_U (centroid), P is constant: the penalty gives almost no gradient there. The strong concentration at the centroid must therefore come through parameters shared with other preferences. This follows from the formula; it was not tested separately.
- Concentration changes W / V only through the curvature of the kernel. It can help when l_R > l_U and hurts when l_U > l_R.

## 2. Multiplication by 1, 0.5, 0.1, 0.01

A1, penalty without gamma at R, bandwidth as in training ([table 3](tables/EXP80_table_3_multiplication.md)):

| Operation | Dataset | 1 | 0.5 | 0.1 | 0.01 |
|---|---|---|---|---|---|
| Encoder output multiplied (our network) | all | same | same | same | same |
| Multiplied, not renormalised (hypothetical) | TriFeature | 0.812 | 0.919 | 0.989 | 1.000 |
| Distance to the mean multiplied | TriFeature | 0.812 | 0.763 | 0.667 | 0.652 |
| | MM-IMDb | 0.995 | 0.992 | 0.982 | 0.978 |
| | AV-MNIST | 0.989 | 0.986 | 0.980 | 0.978 |

- At the unique vertices concentration *raises* the penalty (TriFeature 0.122 to 0.242), as predicted.
- With the bandwidth recomputed on the concentrated outputs, the gain at R disappears or reverses at strong concentration (TriFeature 0.863 at 0.01).
- Losses with unchanged heads collapse under concentration. If the head rescales its input they return almost fully (AV-MNIST L_U1 0.24, then 0.28 at factor 0.1). A refitted probe returns to within 2.5 points.

![Multiplication](figures/EXP80_penalty_under_multiplication.png)

### How much of the lower penalty of 54E is concentration?

Preferences where R is heavier, held-out pairs ([table 4](tables/EXP80_table_4_matched_concentration.md)):

| Dataset | A1 | 54E | A1 with the variance of 54E | Reproduced by concentration | Lost when 54E gets the variance of A1 |
|---|---|---|---|---|---|
| TriFeature | 0.535 | 0.120 | 0.468 | 16 % | 9 % |
| MM-IMDb | 0.622 | 0.528 | 0.615 | 8 % (training pairs 19 %) | 68 % |
| AV-MNIST | 0.619 | 0.593 | 0.616 | 13 % | 47 % |

With the fixed limits: partial on TriFeature and AV-MNIST, negligible on held-out MM-IMDb. The two directions disagree on the real datasets. Concentration alone does little, but the directions 54E has learned count fully in the kernel only when the outputs are concentrated. There the two effects cannot be separated into one percentage. On TriFeature the reduction is mainly directional.

When the own unique objective is heavier, the matching reproduces 23, 67 and 84 % of the difference, but on the real datasets this difference is only 0.001 to 0.003.

![Matched](figures/EXP80_matched_concentration.png)

## 3. AV-MNIST: centroid against U1

Image encoder ([table 2](tables/EXP80_table_2_avmnist_centroid_and_U1.md)). The "0.51" quoted before was the average of the two encoders.

| | Variance of h | L_U1, new recordings | L_U1, training recordings | U1 loss without the head, new | Digit |
|---|---|---|---|---|---|
| A1, centroid | 0.815 | 0.24 | 0.23 | 1.40 | 71.5 |
| 54E, centroid | 0.016 | 0.63 (0.60, 0.77, 0.52) | 0.58 | 1.64 | 71.5 |
| 54E, U1 | 0.881 | 0.27 (0.27, 0.27, 0.28) | 0.26 | 2.25 | 70.2 |
| A1, U1 | 0.816 | 0.24 | 0.22 | 1.40 | 71.3 |

- **Yes, the held-out U1 loss recovers with the variance**, in the three seeds, almost to the level of A1.
- It also follows concentration over the 16 preferences (rank correlation -0.83 to -0.89) and over the epochs after the penalty starts. This is descriptive: the weight of U1 changes at the same time, and A1 shows a similar correlation in a very narrow range.
- **Concentration alone does not reproduce the failure.** A1 with the variance of 54E, and a head that adapts: 0.29. This is 0.05 of the 0.38 increase.
- The recovery is in the pair encoder + head. Without the head, the U1 loss at U1 is worse than at the centroid.
- **It is not a generalisation failure.** The loss at the centroid rises on the training recordings as well (0.36 to 0.60). Exp72 said the opposite because the training log averages preferences weighted by their U1 weight, while the held-out check uses the centroid. Exp72 is corrected.
- Not tested: concentration may still make the heads harder to *train*. This needs a new run.

![AV-MNIST](figures/EXP80_avmnist_U1_loss_and_concentration.png)

## 4. Diversity after scale control

Reproducible span in points on [h1, h2]: best and worst preference chosen on validation with two seeds, difference on the third. Statistics from training data only ([table 5](tables/EXP80_table_5_preprocessing.md)).

| 54E (A1 in brackets) | None | One global scale | Standardised | L2 | L2, centred, one scale | L2, standardised |
|---|---|---|---|---|---|---|
| TriFeature deformation | 38.8 (3.6) | 40.4 (2.6) | 37.8 (3.1) | 38.4 (2.9) | 34.5 (3.4) | 34.3 (4.0) |
| TriFeature texture | 44.0 (6.0) | 45.0 (6.0) | 42.5 (5.2) | 44.4 (6.4) | 44.8 (6.0) | 44.1 (5.0) |
| MM-IMDb mean AP | 6.3 (0.8) | 6.5 (0.9) | 2.5 (0.9) | 6.6 (0.9) | 3.2 (1.1) | 3.2 (0.9) |
| AV-MNIST digit | 1.8 (0.1) | 1.7 (0.1) | 1.8 (0.2) | 2.0 (0.5) | 1.8 (0.5) | 2.0 (0.5) |

- The span of 54E stays above 0 in every seed after every control. On the 200 TriFeature test images: deformation 31.5, texture 41.3 after centring with one scale.
- MM-IMDb: about half of the raw span came from scale or offset.
- **A span is not a gain.** Much of it is damage at the wrong preferences. After centring, the selected preference adds 0.4 (deformation), 7.6 (texture), 0.7 (MM-IMDb) and 0.3 (AV-MNIST) over the centroid of 54E. On MM-IMDb the selected A1 stays better (63.2 against 61.1).

![Spans](figures/EXP80_span_after_preprocessing.png)

## 5. Isotropic or selective?

Selective ([table 6](tables/EXP80_table_6_isotropy.md)).

| Encoder 1 / encoder 2 | Spread of the log variance ratios, A1 | 54E | Noise | Smallest CKA between centroid and vertices, A1 | 54E |
|---|---|---|---|---|---|
| TriFeature | 0.03 / 0.08 | 0.74 / 1.07 | 0.05 / 0.04 | 0.91 / 0.92 | 0.01 / 0.00 |
| MM-IMDb | 0.02 / 0.21 | 1.03 / 0.89 | 0.03 / 0.03 | 0.99 / 0.59 | 0.06 / 0.01 |
| AV-MNIST | 0.04 / 0.03 | 0.48 / 0.65 | 0.03 / 0.02 | 0.96 / 0.93 | 0.08 / 0.04 |

- An isotropic contraction gives spread 0 and CKA 1.
- **TriFeature shows what is suppressed.** At R, shape explains 100 % of the remaining variance in both encoders, and the variance explained by deformation or texture is no longer measurable. At U2, shape explains 0.1 % of encoder 2 (centroid 21.9 %) and texture 64.4 % (42.7 %). At U1, shape explains 1.9 % of encoder 1 (11.0 %).
- This is variance, not proof of removal: probes on the four heads still read deformation at 43.8 and texture at 27.3 at R (chance 10). Shape in u1 at centroid, R, U1, U2 is 78, 98, 57, 78 and in u2 97, 100, 92, 46 (Exp76, linear probe, chance 6.7).
- Real data: selective too, but the variance explained by the label mostly moves with the total. The suppressed directions are not clearly tied to the task.

![Spectra](figures/EXP80_normalised_spectra.png)
![Label variance](figures/EXP80_total_and_label_variance.png)
![CKA](figures/EXP80_cka_between_preferences.png)

## 6. Information kept at the centroid

| L2, standardised, linear probe | A1 | 54E | Without centring (L2 only), 54E |
|---|---|---|---|
| TriFeature deformation / texture | 72.1 / 66.9 | 70.6 / 64.0 | 71.0 / 62.4 |
| MM-IMDb mean AP | 62.8 | 60.3 | 59.1 |
| AV-MNIST digit | 70.0 | 70.0 | 70.0 |

Unstandardised features needed very weak regularisation to reach these scores. A method that uses the raw distances of h could do worse.

## 7. Is a modified penalty justified?

- *Invariance to magnitude*: already present, nothing to add.
- *Bandwidth recomputed for each preference*: the most direct correction, since it removes the gain from strong concentration at R.
- *Minimum variance*: would prevent concentration, but it does not target the measured cause of the AV-MNIST failure.
- Neither is needed to defend the directional claim. Either would be a new experiment with its own protocol. Expected value: it would tell whether concentration harms the *training* of the heads. Nothing was implemented.

**For the paper:** a useful ablation. It supports "the penalty changes directions, not only scale". It does not support "removes information", nor a downstream benefit on real data.

## Limits
Three seeds. Kernel penalties are measured on evaluation batches. Preferences are not independent samples. The matched control changes the distance to the mean only. The effect of concentration on optimisation is untested.

Every preference: [table 1](tables/EXP80_table_1_every_preference.md). Full spectra are plotted above. Code: `scale80.py`, `tables80.py`, `fig80.py`, `theory80.py`.
