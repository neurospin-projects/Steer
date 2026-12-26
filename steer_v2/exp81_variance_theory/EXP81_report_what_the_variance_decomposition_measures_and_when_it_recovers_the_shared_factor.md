# EXP81–84: what the variance decomposition measures, and when it recovers the shared factor

54E is unchanged and nothing was trained. Models: P (plain, no steering), A1 (three losses, no penalty), 54E, Exp70, Exp71; seeds 42, 43, 44. The protocol and the predictions T1–T6 were committed before the scores (`EXP81_84_PROTOCOL.md`). Two parts were added after the first results and are exploratory: the same-label neighbours of Exp84, and the comparison of AV-MNIST with the attenuation formula.

- Theory: `latex/steer_variance_main.pdf` (concise), `latex/steer_variance_appendix.pdf` (proofs, counterexamples, literature).
- Tables: `exp82_latent_simulation/tables`, `exp83_trifeature_oracle/tables`, `exp84_cross_dataset_neighbours/tables`.

## Answers

**1. What does the estimator estimate?** B/V is the share of the kernel variance of encoder i that is *predictable from the shared head of the other modality*. It is an existing statistic, the graph-based measure of association of Deb, Ghosal and Sen (2020), with soft neighbours. W/V is everything else: private factors, interactions, nuisance and noise. V = W + B holds by definition in the code. It is the law of total variance only for exact groups.

**2. When does it recover shared and specific variation?** B recovers the variation explained by S alone if (a) the reference determines S, (b) encoder i is independent of the reference given S, (c) the neighbourhoods are small compared with the changes of the representation. W is only an *upper bound* of private variation. It equals private variation for an additive representation and a linear kernel, not in general for our kernel or after L2 normalisation.

**3. Can the error of the neighbourhoods be quantified?** Yes, exactly: smoothing + insufficient reference + unequal use of the images − leakage + sampling. Wrong neighbours at random multiply B by 1 − δK/(K−1); any contamination that ignores the outputs biases W by at most δ. The second bound is valid but loose.

**4. Does 54E satisfy the assumptions?** Partly.

| Assumption | TriFeature | Real data |
|---|---|---|
| Private factors independent of S and of each other | yes, by construction | unknown |
| Reference determines S | nearly (79–91 % correct neighbours) | not testable; clearly false for the digit on AV-MNIST |
| Vanishing neighbourhoods | no: fixed at 1/16 of the batch, harmless with 15 separated shapes | no |
| Additive representation, no interaction | no (interaction 5–9 % of V) | unknown |
| Encoder and reference independent of the batch | held-out batches only | held-out batches only |

**5. Does the evidence support the interpretation?** For B on TriFeature, yes. For "W = unique", no. The shares rank the preferences like a linear probe does (0.69 to 0.98 inside a seed), but a share near 0 does not mean that the factor is gone: shape is still read at 88 to 99 % from the encoders.

**6. Does it explain synthetic versus real steering?** In part. On MM-IMDb, AV-MNIST and our MOSEI pipeline the reference explains 0.6–1.5 % of the variance and the gradient changes direction from batch to batch. This is a sufficient reason for a weak penalty effect. It is not the whole explanation: two other MOSEI pipelines have a high explained share and a stable gradient, and they still do not steer.

**7. Which result deserves the main paper?** The error decomposition together with the attenuation formula (Theorem 2 of the concise version). The formula has no free parameter and is confirmed. The recovery propositions are standard and need one sentence and a citation.

**8. What is new compared with existing kernel measures?** Not the statistic, not the decomposition. As far as our search shows: its use as a regulariser whose sign follows the preference and which is neutral at λR = λUi; the detached reference from the other modality; the error analysis of this regulariser. The proofs are elementary.

**9. How to formulate the contribution?** "We regularise the share of each encoder's kernel variance that is predictable from the other modality, in a direction set by the preference. When the cross-modal reference identifies the shared factor, this share estimates the variation due to that factor, and we characterise the error when it does not." Avoid: "unique information", "disentangles", "recovers the PID", "guarantees steering".

## Exp83 A. True, learned, random and wrong neighbours

![](figures/fig5_oracle_and_learned_across_the_simplex.png)

Composite kernel, normalised outputs, centroid, batches as in training:

| Model | Encoder | True shape | Learned | Random | Own private factor | Weight on the right shape |
|---|---|---|---|---|---|---|
| P | 1 / 2 | 0.202 / 0.133 | 0.182 / 0.117 | 0.001 / 0.000 | 0.082 / 0.134 | 0.89 / 0.85 |
| A1 | 1 / 2 | 0.189 / 0.127 | 0.170 / 0.111 | 0.001 / −0.001 | 0.083 / 0.136 | 0.88 / 0.84 |
| 54E | 1 / 2 | 0.033 / 0.098 | 0.032 / 0.089 | 0.000 / −0.001 | 0.105 / 0.235 | 0.91 / 0.79 |
| Exp70 | 1 / 2 | 0.299 / 0.371 | 0.282 / 0.319 | 0.000 / −0.001 | 0.040 / 0.033 | 0.88 / 0.76 |
| Exp71 | 1 / 2 | 0.365 / 0.542 | 0.352 / 0.500 | 0.000 / 0.000 | 0.071 / 0.038 | 0.94 / 0.89 |

- Mean absolute error over the 16 preferences: 0.013 to 0.042; largest 0.107 (Exp70, encoder 2). Rank correlation with the true shares, inside a seed: 0.96 to 1.00.
- The learned share is too low in 88 to 100 % of the cases, as the theory predicts without leakage. The private factor of the other modality explains nothing (−0.003 to 0.000): no leakage.
- Purity explains most of the error: for A1 the formula gives 0.167 and 0.104, observed 0.170 and 0.111. It is too pessimistic when the wrong shapes resemble the right one (Exp70, encoder 2: 0.272 against 0.319).
- With 2,944 images and 16 neighbours the purity reaches 0.90–1.00: the reference contains the shape; the batch is too small to find 16 good neighbours for each image.
- The conclusions hold for the four kernels and for the outputs before normalisation (table 2).

**W is not the private factor.** In A1, W/V = 0.81 and 0.87. The labelled private factor alone explains 0.08 and 0.14, the interaction 0.09 and 0.08, and 0.63 to 0.66 is variation of single images.

**The neutral point is not neutral after training.** At the centroid the penalty has no gradient, yet the share of shape in encoder 1 is 0.035 in 54E and 0.19 in A1. At U2, where the penalty of encoder 1 is exactly zero, it is 0.53 against 0.16. The parameters are shared between preferences, so the local gradient result does not describe the trained model.

## Exp83 B. Controlled contamination

![](figures/fig3_contamination_and_error.png)
![](figures/fig4_contamination_and_gradient.png)

- **How many wrong neighbours are acceptable?** There is no single threshold. Random errors reduce B in proportion, exactly as predicted. Without the penalty (A1) the gradient, summed over batches, keeps its direction up to 75 % (cosine 0.99 or more) and is reversed at 100 % (−0.98 to −1.00).
- **Do the errors matter by their kind?** Yes. Images that share the private factor rotate the gradient: in A1 encoder 1 the cosine is 0.81 at 50 % and −0.20 at 75 %.
- **Is 54E robust?** Much less. With 30 % of such neighbours its cosine is between −0.19 and 0.38. With perfect neighbours, gradients of two batches already agree only at −0.03 to 0.23 (A1: 0.79 to 0.97). The learned neighbours give a cosine of 0.92–0.95 for encoder 1 but only 0.49–0.68 for encoder 2.
- **The gradient norm** falls with random errors in A1 (0.47 at 50 %) and *rises* in 54E at R (1.7 to 3.8). The calibration divides by this norm, so it restores the size of the update, not its direction.
- **Bound:** never exceeded, but loose: at least about 4 times the error, and more than 100 times where B is close to 0.

## Exp83 D. Shares and accessibility

![](figures/fig6_shares_and_accessibility.png)

Linear probes, 3,000 held-out pairs. Spearman correlation over the 16 preferences inside each seed: mean (range of the seeds), 100 % of the labels.

| Share | Factor | Read from | A1 (no penalty) | 54E |
|---|---|---|---|---|
| B/V, encoder 1 | shape | h1 | 0.93 (0.92 to 0.95) | 0.82 (0.80 to 0.84) |
| B/V, encoder 1 | shape | u1 | 0.92 (0.90 to 0.93) | 0.98 (0.97 to 0.98) |
| W/V, encoder 1 | deformation | h1 | 0.69 (0.52 to 0.82) | 0.97 (0.96 to 0.98) |
| W/V, encoder 1 | deformation | u1 | 0.73 (0.62 to 0.88) | 0.93 (0.90 to 0.95) |
| B/V, encoder 2 | shape | h2 | accuracy constant at 100 % | 0.83 (0.80 to 0.87) |
| B/V, encoder 2 | shape | u2 | 0.96 (0.94 to 0.98) | 0.97 (0.96 to 0.97) |
| W/V, encoder 2 | texture | h2 | 0.91 (0.85 to 0.95) | 0.98 (0.98 to 0.98) |
| W/V, encoder 2 | texture | u2 | 0.91 (0.87 to 0.96) | 0.95 (0.94 to 0.96) |

- **The shares rank the preferences well.** This also holds in A1, where no penalty acts on them. Where the shape accuracy of h2 is saturated in A1, the cross-entropy still follows B/V (0.96). Other heads, 5 % of the labels, margins, the four heads and the 200 test images: table 7. On the 200 images the correlations of A1 are lower and less stable, because its accuracies differ by a few points only.
- **They do not measure what remains readable.** In 54E, with B/V below 0.005, shape is still read at 88 to 91 % from h1 and 98 to 99 % from h2 (chance 6.7), and at 57 to 65 % from u1 and 46 to 61 % from u2. A share close to 0 is not removal.
- **One clear exception.** At U2, B/V of encoder 1 is 0.53 but its shape accuracy is among the lowest (87 to 88 %).
- **This is not a causal test.** In 54E both the share and the accuracy follow the preference. The link between seeds is weaker: with the 48 points pooled, A1 falls to 0.47–0.90 (54E 0.81–0.98).
- The margin of h1 and h2 can go against the accuracy (−0.70 for shape in h1 of 54E): it is divided by the spread of the scores and is not a good measure here.

Shape in the unique heads, linear probe, 100 % of the labels, 3,000 held-out / 200 test:

| Model | Head | Centroid | R | U1 | U2 |
|---|---|---|---|---|---|
| A1 | u1 | 72.8 / 76.2 | 85.6 / 86.7 | 69.5 / 70.7 | 70.1 / 70.7 |
| A1 | u2 | 84.5 / 82.8 | 91.9 / 91.3 | 81.6 / 78.7 | 77.3 / 76.5 |
| 54E | u1 | 78.1 / 79.3 | 97.4 / 98.2 | 57.2 / 59.3 | 78.1 / 78.0 |
| 54E | u2 | 96.9 / 96.5 | 100.0 / 100.0 | 92.1 / 92.7 | 45.6 / 46.7 |

Deformation and texture in the same heads: table 8. The probe solver was changed before any result was read: the first version fitted one preference at a time and would have taken hours. The new one minimises the same objective and reached a lower loss in the comparison; accuracies differed by at most 0.6 point.

## Exp82. Simulation with known latents

![](figures/fig2_true_and_estimated_shared_share.png)
![](figures/fig7_sensitivity.png)

- Exact neighbours: every kernel recovers its own true share. The kernels do not agree on the value: at a linear share of 0.50 the composite kernel has a true share of 0.29. The number is only comparable at a fixed kernel.
- Continuous S: the composite kernel gives 0.18 for a true 0.29, and 0.58 for a true 1.00. The bias remains with more pairs at a fixed fraction (0.167 to 0.183), and falls with a fixed number of 8 neighbours (0.100 to 0.249).
- Noise in the reference, private content of the reference and dimension all lower the estimate. Private content does so although the population share does not change.
- U1 and U2 correlated, nothing shared: a "shared" share appears (0.13 composite, 0.43 linear at correlation 0.8).
- S and U1 correlated: the shared and private shares overlap; "within" and "between" lose their meaning.

## Exp84. Four datasets

![](figures/fig8_datasets.png)

| Dataset | B/V in A1 | Batches of equal length | Gradient agreement between batches | Mean span of 54E | Rank correlation between seeds |
|---|---|---|---|---|---|
| TriFeature | 0.141 | – | 0.87 | 28.7 | 0.95 |
| MOSEI, CoMM pipeline | 0.112 | 0.093 | 0.78 | 1.2 | 0.33 |
| MOSEI, FactorCL pipeline | 0.113 | 0.041 | 0.43 | 0.4 | 0.14 |
| MOSEI, ours | 0.015 | 0.018 | 0.13 | 2.4 | 0.28 |
| AV-MNIST | 0.011 | – | 0.06 | 2.0 | 0.67 |
| MM-IMDb | 0.006 | 0.006 | 0.09 | 2.7 | 0.55 |

- These are proxies of reliability. They do not show that a true shared factor is found, except on TriFeature. The spans have different units. Four datasets allow no causal claim.
- Sequence length explains about two thirds of the share in the FactorCL pipeline: at equal length, retrieval falls from 55 % to 6 %.
- **AV-MNIST (exploratory).** Neighbours with the same digit explain 16.7 % of encoder 1 and 1.5 % of encoder 2; learned neighbours 1.5 % and 0.6 %. The learned neighbours have the right digit for 18 % and 46 % of the weight (chance 10 %). With these purities the formula predicts 1.5 % and 0.6 %. So digit variation exists in encoder 1, and the reference does not find it. Image and sound show the same digit in only 44 % of the pairs, which limits any reference.

## Limits

- Only TriFeature has known factors, with discrete and well separated shapes: the most favourable case for these neighbourhoods.
- Contamination was applied to frozen models. The effect of contamination during training was not measured.
- The purity formula assumes errors at random; learned errors are not exactly random.
- Three seeds. The 16 preferences of one seed are not independent, so no p-value is given over them.
- The novelty statement rests on a search, which cannot prove absence.
