# STEER_EXP54 analysis: the penalty reaches zero while shape stays readable in low-variance directions

Trifeature, seed 42 only. Written 2026-12-24, after the results: everything here is exploratory. The verdict of the report (NO for 54E and 54B) and its thresholds are unchanged.
Values are linear/MLP on held-out 3,000 [test 200]. Labels are used for analysis only. Code: `steer_exp54/analysis_fable/`.

## Answer

1. **At U1 and U2 the penalty did its job, but its job is not removal.** The between share it minimises falls from 23 % (h1) and 10 % (h2) to 0 within batch noise by about epoch 55 to 65, and stays there. Shape is still read at 88/85 and 98/87 (54E).
2. **Shape now sits in small directions.** At U2 (54E) the first 8 components hold 95 % of the variance and read shape at 6/8 (chance 6.7). Erasing all linear shape would cost 0.7 % of the variance.
3. **A better reference would not help:** with the TRUE shape labels as condition the penalty is also about zero. A larger gamma would not help either: there is nothing left to push on.
4. **The flaw is in the formulation.** A share of variance bounds no information, because the encoder has no noise floor (derived below).
5. **At R the unique factor is mostly lost for our probes, but the geometry has collapsed:** one direction holds 98.5 to 99.5 % of the variance. This is more than a 15-class factor needs.
6. **The jump at 0.4 to 0.5** is where the large output driven by the R adapters is cancelled and the output changes direction.
7. **Best supported single change:** a fixed noise floor on h, in training and at reading. It is not tested in training, and a check on A1 and C1 must come first.

## Check of the extraction

Representations were recomputed from the final weights of 54E and 54B. Largest difference to the published h1 and h2 probes at the four points, held-out: linear 0.27 points; MLP 1.1 (54E) and 3.9 (54B, shape in h2 at U2: 75.2 here, 79.1 published). The other differences are close to zero (median 0.03 or less). No verdict changes.
The weights of A1 and C1 are not available locally. For them only the published numbers are used, so spectra, truncation and noise readings have **no matched control**.

## 1. Why shape resists at U1 and U2

**The penalty is at its floor** (training log, between share B/V at the own vertex)

| | start of removal | from update 1,800, mean ± sd over batches | shape at the end |
|---|---|---|---|
| h1 at U1, 54E / 54B | 0.228 (same start) | 0.004 ± 0.005 / 0.005 ± 0.004 | 88/85 / 88/87 |
| h2 at U2, 54E / 54B | 0.102 (same start) | 0.001 ± 0.008 / 0.001 ± 0.008 | 98/87 / 93/79 |

Shape even comes back while its variance falls: h2 at U2 (54E), epoch 60 to 200: linear 94 to 98, MLP 86 to 87, shape share of variance 0.012 to 0.005. That last value is the chance level of this statistic (14/3,000).

**(a) Low-variance directions: confirmed.** Probes on principal components of h (each component standardised), held-out:

| h, vertex, run | first 8 | first 16 | all but the first 16 | all | variance lost if linear shape is erased |
|---|---|---|---|---|---|
| h2 at C, 54E | shape 93/91 | 99/98 | 100/99 | 100/99 | 22.8 % |
| h2 at U2, 54E | shape **6/8**, texture 68/61 | shape 34/47, texture 74/72 | shape 97/92 | 98/87 | **0.7 %** |
| h2 at U2, 54B | shape **7/7**, texture 68/68 | shape 41/48, texture 70/72 | shape 89/87 | 93/75 | **0.7 %** |
| h1 at C, 54E | shape 35/35 | 88/87 | 88/86 | 95/94 | 14.4 % |
| h1 at U1, 54E | shape **9/10**, deformation 55/65 | shape 19/37, deformation 67/77 | shape 86/84 | 88/85 | **3.5 %** |
| h1 at U1, 54B | shape **9/12**, deformation 54/62 | shape 30/54, deformation 68/79 | shape 84/84 | 88/87 | **4.8 %** |

Standardised, raw and whitened probes agree within about 3 points for shape at U1 (linear and MLP) and for linear shape at U2. The MLP reads shape at U2 9 to 14 points better on whitened h (54E 87 to 96, 54B 75 to 89), so the published MLP drop at U2 is partly a limit of the probe.

**(b) Weak or wrong neighbours: ruled out.** On augmented training batches the reference puts 0.80 to 0.90 (54E) and 0.76 to 0.79 (54B) of its weight on the same shape. The share is the same with true labels: h1 at U1 0.0026 against 0.0029, h2 at U2 0.0002 against 0.0021 (54E).

**(c) Strength or conflict: not the limit.** At the own vertex the removal/acquisition ratio on the base is 0.53 / 0.34 (U1) and 0.97 / 0.95 (U2), cosines between 0.00 and 0.07. gamma of h1 did reach its cap in 54E, but the quantity it multiplies is already zero.

**(d) Do the unique objectives need shape? Partly for U1, hardly for U2.** Increase of the trained loss at the own vertex when a part of h is erased (heads not refitted, so these are upper bounds):

| | shape erased | 14 random directions erased | unique factor erased |
|---|---|---|---|
| L_U1 at U1, 54E / 54B | +0.91 / +0.99 | +0.53 / +0.60 | +2.16 / +2.08 |
| L_U2 at U2, 54E / 54B | +0.08 / +0.13 | +0.32 / +0.35 | +0.64 / +0.77 |

So at U1 removal also works against the objective. This agrees with the specialists of STEER_CEILING, which keep shape.

**(e) Inflation asymmetry: not as proposed; another asymmetry exists.** At U1 and U2 the between part itself goes to zero, so W is not merely inflated around it. The real difference is the starting margin. Separability of the class means (trace of within⁻¹ × between, chance about 1):

| | C | vertex | divided by | reading at the vertex |
|---|---|---|---|---|
| deformation, h1 at R, 54E / 54B | 19 / 15 | 4.9 / 5.2 | 4 / 3 | 40/38, 45/40 |
| texture, h2 at R, 54E / 54B | 30 / 28 | 3.5 / 3.2 | 9 / 9 | 26/22, 29/17 |
| shape, h1 at U1, 54E / 54B | 62 / 117 | 29 / 33 | 2 / 4 | 88/85, 88/87 |
| shape, h2 at U2, 54E / 54B | 537 / 847 | 101 / 96 | 5 / 9 | 98/87, 93/79 |

Shape in h2 is weakened about as much as the unique factors at R, but it starts 18 to 31 times more separable than texture. After the loss it is still far above what a probe needs.

### The flaw, exactly

With w = W/V and V = W + B, up to eps: P / gamma = l_Ui + (l_R − l_Ui) w.

- **The penalty is linear in one scalar w.** Taken alone, its optimum is w = 0 for every l_R > l_Ui and w = 1 for every l_R < l_Ui. The preference sets the sign and the strength, not a target level. The sign changes at (1/2, 1/2).
- **B/V bounds no information.** Let h = a c(S) + n(U) + δ z, with shape code c, unique part n (independent of S), small variation z in the directions of c, and a, δ → 0 with a/δ fixed. For a smooth kernel, B is of order a², so B/V → 0. An affine probe sees only a/δ, so its accuracy does not change. With δ = 0 shape is read perfectly for every a > 0. So the lowest possible B/V among encoders that keep ALL of shape is 0. The same holds for W/V and the unique factor.
- **The push fades with the target.** The gradient with respect to a is of order a, so it vanishes as shape shrinks, and any fixed benefit of keeping shape stops the descent at a > 0. Check: multiplying the remaining shape means at U2 by 4 raises B/V only to 0.019.

This is the result of Exp51 on the heads, now shown on the encoder with the penalty at its floor.

## 2. What happens at R

| | A1 | 54E | 54B |
|---|---|---|---|
| output norm before normalisation, h1 / h2 | 4.4 / 8.8 | 128 / 510 | 199 / 782 |
| length of the mean of normalised h (1 = all equal), h1 / h2 | 0.54 / 0.53 | 0.99 / 0.99 | 1.00 / 0.93 |
| variance held by ONE direction, h1 / h2 | not available | 99.5 / 98.5 % | 98.7 / 99.4 % |
| within share W/V in training, h1 / h2 | - | 0.64 to 0.03 / 0.40 to 0.05 | 0.64 to 0.02 / 0.40 to 0.01 |

- **Genuine collapse of the variance, not of the information.** Fifteen separated classes may use up to 14 directions. Here one direction carries almost everything, on top of a large constant vector. Shape is still read at 98/98 (54E) and 92/91 (54B), but the first direction alone gives 62/60 in h1. The report calls a low rank "expected" at R; that is only partly right.
- **The loss of the unique factor is mostly real for the tested probes.** Whitening gives 39/40 and 42/44 (deformation) and 29/27 and 28/26 (texture). Going from 500 to 4,100 labels gives only 32 to 40 and 33 to 45 (deformation), 24 to 32 and 24 to 29 (texture). It is **not removed**: chance is 10.
- **Norm growth.** All losses and the penalty use normalised h, so none limits the norm; weight decay is negligible (total shrink about 0.01 %). Growth in the R adapters of six layers multiplies (conv5 adapter/base weight 1.9 and 2.4). Supported, not proven.
- **The constant vector alone does not explain the low W/V:** a 10 times larger one at C changes W/V only from 0.95 to 0.91 (h1) and 0.88 to 0.84 (h2) in 54E.
- **Fragile (diagnostic only):** noise of 0.02 per dimension on normalised h brings shape at R from 98 to 29 (h1) and 100 to 33 (h2), against 91 and 98 at C (54E, linear).

## 3. Why centroid-fitted probes jump between 0.4 and 0.5

Median over 500 held-out images. "Cosine" compares h with h at R for the same image.

| weight of U | 0 | 0.3 | 0.4 | 0.45 | 0.5 | 0.55 | 0.6 | 1 |
|---|---|---|---|---|---|---|---|---|
| h1 54E, output norm | 128 | 24 | 7.1 | 2.4 | **1.1** | 1.2 | 1.5 | 7.6 |
| h1 54E, cosine | 1 | 1.00 | 0.99 | 0.95 | 0.50 | 0.15 | 0.00 | -0.04 |
| h2 54E, output norm | 510 | 53 | 21 | 11 | **7.2** | 8.8 | 12 | 83 |
| h2 54E, cosine | 1 | 1.00 | 0.99 | 0.95 | 0.61 | 0.21 | 0.07 | 0.06 |
| h1 54B, cosine | 1 | 1.00 | 1.00 | 0.99 | 0.97 | 0.84 | 0.43 | -0.04 |
| h2 54B, cosine | 1 | 1.00 | 0.99 | 0.97 | 0.87 | 0.61 | 0.38 | 0.10 |

- With all adapters off the output norm is 1.7 (h1) and 17 (h2) in 54E. **Established:** the output driven by the R adapters dominates up to about 0.4. It then falls below the adapter-free output, and the direction turns.
- **It is not a simple overtaking of the base.** With the R adapters alone at weight 0.5 the norm of h1 is still 44; adding the U adapters at 0.5 brings it to 1.1. The U adapters cancel the R output.
- The turn sits near the weight where the penalty changes sign. This agrees with section 1 but is not a causal proof.

## 4. Why u2 is dirty again at the centroid

Shape share of variance (published measurements, held-out), and the ratio u2/h2, which says how much the head lets through:

| | h2 at C | u2 at C | ratio at C | h2 at U2 | u2 at U2 | ratio at U2 |
|---|---|---|---|---|---|---|
| A1 | 0.292 | 0.028 | 0.10 | 0.239 | 0.024 | 0.10 |
| C1 | 0.319 | 0.012 | 0.04 | 0.125 | 0.008 | 0.06 |
| 54E | 0.224 | 0.068 | 0.30 | 0.005 | 0.014 | 2.8 |
| 54B | 0.454 | 0.071 | 0.16 | 0.005 | 0.008 | 1.6 |

- **Supported:** in C1 the encoder gives similar inputs at C and U2, so a head cleaned at U2 is also clean at C. In 54B the encoder has already taken shape out of the variance at U2, so the head is hardly asked to filter it. At C it receives 0.45 of shape variance and lets 4 times more through than C1.
- **Ruled out as the only cause:** "C is never trained". The trained point (1/2, 0, 1/2) is dirty too: u2 84/88 (54B) against 56/77 (C1).
- **Side finding:** near R, h barely varies, so L_U2 gives large gradients to the head. Preferences with weight of U2 below 0.5 carry 61 to 73 % of its acquisition gradient in 54B (5 to 20 % in C1). At the final weights this gradient does not push shape into u2 at C, so it is a disturbance, not a shown cause.

**Shape in the unique heads** (chance 6.7)

| | A1 | C1 | 54E | 54B |
|---|---|---|---|---|
| u1 at C | 70/81 [72/84] | 60/78 [68/84] | 76/82 [81/85] | 86/87 [86/87] |
| u1 at U1 | 65/75 [69/76] | 52/74 [59/78] | 57/64 [60/62] | 56/66 [56/63] |
| u2 at C | 79/91 [77/93] | 41/65 [42/68] | 96/96 [94/95] | 85/88 [88/90] |
| u2 at U2 | 71/84 [73/86] | 20/37 [19/32] | 39/40 [39/39] | 19/20 [18/20] |

These are the plain refitted probes. The report quotes the strongest reading over its variants, so some of its values are higher.

## 5. What it implies

**As written, the formulation cannot guarantee selective steering at U.** It moves shape out of the main directions, which is real steering of the variance, but it cannot make shape unreadable. More gamma, better neighbours or longer training would act on a quantity that is already zero.

**What a noise floor would change.** If the rest of h is independent of S, then I(S; h + σε) ≤ tr(Σ_B) / (2σ²) nats, with Σ_B the covariance of the class means. A small between variance then does imply little information. Without noise there is no such bound. Shape kept in higher moments is not covered.

Offline reading of the existing encoders through noise σ = 0.05 (**diagnostic, not removal; one of three values tried: 0.02, 0.05, 0.1**):

| | wanted, C to vertex | unwanted, C to vertex |
|---|---|---|
| h1 at U1, 54E | deformation 60/66 to 60/68 | shape 80/78 to 38/39 [77/72 to 34/38] |
| h1 at U1, 54B | deformation 49/50 to 61/68 | shape 77/77 to 47/47 [70/76 to 44/44] |
| h2 at U2, 54E | texture 55/52 to 62/61 | shape 89/90 to 15/13 [88/91 to 14/14] |
| h2 at U2, 54B | texture 51/51 to 64/62 | shape 79/78 to 14/11 [78/75 to 13/12] |
| h1 at R, 54E | shape 80/78 to **18/16** (lost) | deformation 60/66 to 11/11 |
| h2 at R, 54E | shape 89/90 to **18/18** (lost) | texture 55/52 to 10/10 |

The hidden steering becomes visible at U1 and U2, and the collapse at R becomes a failure. Training under the floor should also make the collapse at R costly for L_R. That is a prediction.

**Truncation is not a substitute.** Keeping 99 % of the variance of h2 at U2 gives shape 13/22 and critic AUC 0.61 (54E). Keeping 99.5 % gives 74/78 and 0.89. The result depends on the threshold.

| status | statement |
|---|---|
| established (seed 42) | the penalty is at its floor at U1 and U2 while shape is readable; shape sits in small directions; true labels would not change it; the derivation above |
| supported | the starting margin of shape explains the R/U asymmetry; u2 at C is dirty because its head is not asked to filter; norm growth from missing scale control |
| speculative | a noise floor in training gives selective steering and prevents the collapse at R |

**Correction to the protocol of Exp54.** It expected the penalties of the 15 preferences to largely cancel on the common base. At the final weights they do not: the gradients of the R end and the U end are orthogonal (cosine -0.01 to 0.02), 53 to 57 % of the summed norm remains, and the net penalty is 0.4 to 0.8 of the net acquisition gradient. Exact cancellation needs the same h at both ends. The base is therefore not protected.

## Recommended next step

**Step 0, no training.** Read A1 and C1 through the same noise, σ = 0.05, same probes (needs their weights). Go on only if suppression of shape from C to the own vertex is at least 10 points larger in 54E than in A1, linear and MLP, for h1 at U1 and h2 at U2. Otherwise the gain above comes from the noise, not from the encoder removal.

**Step 1, one change to 54B.** h is replaced by normalise(h) + σε, σ = 0.05 fixed, renormalised, everywhere h is read: heads, losses, penalty, and all evaluations. Same start (A1, epoch 30), noise from epoch 40, everything else unchanged. Exp47B collapsed with noise 0.25 from scratch; the late start and the smaller σ are meant to avoid that.

Decision rule to fix before the run, all on the noisy h:
- **Success:** at the four vertices the unwanted factor is at least 10 points below C (linear and MLP, and lower on the test set), the wanted factor is at most 3 points below C, and at C shape and the unique factors are within 3 points of A1 read through the same noise.
- **"Removed"** only if linear, MLP and a fresh critic all fall to chance.
- **Stop** if shape at R is more than 10 points below C (collapse persists), or if deformation or texture at C is more than 10 points below A1 read through the same noise.
- The noise-free reading is always reported next to it. Seed 42 has been used to choose the idea, so a success counts only after seeds 43 and 44.

**Decision needed from the user:** noise becomes part of the representation. Anyone reading h without it could still find shape. If this is not acceptable, a variance penalty should not be presented as removal.

## Not tested

- One seed. No A1 or C1 weights: no spectrum, noise or truncation control, and no direct test of the head explanation.
- Causes during training: only final weights of 54E and 54B were available, so gradients and head effects are read at the end.
- Whether the encoder would hide shape in another way under a noise floor (for example in higher moments).

## Independent check

The main numbers were recomputed with separately written code (`analysis_fable/independent_check.py`, other noise draws, same probe fitting function): component probes, one-direction share at R, shape share at U2 (0.005) and the readings through noise. All component and noise readings agree within about 4 points. The penalty floor was read again from the training logs. The loss-erasure, adapter-cancellation and head results of sections 1d, 3 and 4 were not recomputed.
