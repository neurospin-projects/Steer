# EXP78: 54E remains the best balance; neither Exp70 nor Exp71 combines A1's quality with 54E's steering

Night of 2026-12-25 to 26. Three seeds (42, 43, 44) everywhere. Protocols committed before the scores. Primary representation: the four heads [r1, u1, r2, u2]. The preference is chosen by V1 on two seeds and scored on the third. *Better / worse*: the 95 % interval and the three seeds are on the same side; otherwise *level*. The emphasis on 100 % of the labels was decided after exploratory results.

| Model | Penalty reaches |
|---|---|
| A1 | nothing (no penalty) |
| 54E | encoder base and adapters |
| Exp70 | adapters only |
| Exp71 | projection heads only |

## The six questions

**1. Does Exp70 preserve A1's performance while retaining 54E's steering? No.**
On TriFeature it keeps the span (31 and 40 points) but the centroid falls from 76.8 to 64.7 (deformation) and from 62.0 to 45.4 (texture). On MM-IMDb it is worse than A1 and 54E on mean AP (59.3 against 60.2 and 60.0), and its preferences are less reproducible (rank correlation 0.47 against 0.94 and 0.93).

**2. Does Exp71 improve head specialization without damaging the encoder? No.**
Little steering (8.0 and 7.6 points), texture 56.4 against 65.4 for A1. The expected vertex U2 is significantly worse than the best preference for texture. Shape in u2 at U2 falls (76 to 61) but remains high. This was expected in the protocol: the heads do not receive the preference.

**3. Which model gives the best balance? 54E.**
It has the largest spans together with selected scores level with or above A1 on TriFeature and AV-MNIST, and on MM-IMDb with the four heads. A1 is the better representation when encoders are used (MM-IMDb mean AP 61.8 against 60.5).

**4. Which model should be the main STEER architecture? 54E**, with A1 as the ablation without penalty.

**5. Does any method satisfy the three objectives on several real datasets? No.** See the last table.

**6. Another modification, or freeze and write? Recommendation: freeze 54E and write.** Moving the penalty to the adapters or to the heads was the natural repair, and neither works in the form tested. This does not prove that no repair exists.

## Why Exp70 fails
The measurements agree with this reading: with the base protected, only the adapters can lower the penalty, and the mixed preferences pay for it. It is an interpretation, not an isolated cause.
- MM-IMDb, held-out losses at the centroid: L_R 4.13 (chance 4.16; A1 3.66), L_U1 3.68 (A1 0.72). At the U1 vertex L_U1 is good again.
- TriFeature: encoder variance at the centroid 0.02 (A1 0.72, 54E 0.68); below 0.05 at 7 of 16 preferences.
- The penalty strength stops at its limit (10 times the first value) for both images and all seeds. In 54E the same limit is reached for image 1 only. Same ratio rule, but not the same final strength: 25 to 27 against 31 to 38 (image 1), 11 to 12 against 6 to 9 (image 2).

## A warning about 54E
After L2 normalisation its encoder outputs point in almost one direction at some preferences (concentration, not a small magnitude; see Exp80): variance below 0.05 at 3 of 16 (TriFeature), 4 of 16 (MM-IMDb) and 10 of 16 preferences (AV-MNIST). Our probes standardise the features and still read them; a use without standardisation could fail.

## TriFeature, 100 % of the labels, 3,000 held-out images
| Model | Shape at R | Deformation at U1 | Texture at U2 | Selected (shape / deformation / texture) | Span |
|---|---|---|---|---|---|
| A1 | 100 | 76.8 | 64.5 | 100 / 76.0 / 65.4 | 0.0 / 1.6 / 7.5 |
| 54E | 100 | 79.0 | 69.5 | 100 / 79.1 / 67.8 | 5.3 / 41.9 / 39.0 |
| Exp70 | 100 | 73.7 | 68.4 | 99.5 / 74.1 / 68.4 | 8.8 / 31.0 / 40.3 |
| Exp71 | 100 | 76.3 | 51.4 | 99.7 / 75.7 / 56.4 | 0.3 / 8.0 / 7.6 |

For shape, 16, 8, 3 and 11 preferences reach 100 %: the choice among them is a tie, not a preference. Exp70 has the cleanest vertices with 5 to 10 % of the labels (the three expected vertices are the best ones) but lower scores than 54E on deformation.

**Shape read in the unique heads** (linear probe, 100 % of the labels, 3,000 held-out / 200 test):

| Model | u1 at C | u1 at R | u1 at U1 | u1 at U2 | u2 at C | u2 at R | u2 at U1 | u2 at U2 |
|---|---|---|---|---|---|---|---|---|
| A1 | 73/76 | 86/87 | 68/71 | 69/70 | 84/83 | 92/91 | 81/79 | 76/75 |
| 54E | 78/80 | 98/98 | 57/60 | 78/77 | 97/96 | 100/100 | 92/92 | 46/46 |
| Exp70 | 91/91 | 93/92 | 60/62 | 87/88 | 99/98 | 100/100 | 96/96 | 47/46 |
| Exp71 | 75/77 | 93/93 | 65/68 | 75/76 | 88/89 | 100/100 | 79/79 | 61/62 |

Chance is 6.7 (15 shapes). No model removes shape; no separation is claimed.

## MM-IMDb, 100 % of the labels, four heads, selected preference
| Metric | A1 | 54E | Exp70 | Exp71 | SimCLR | FactorCL | CoMM | CLIP | GMC |
|---|---|---|---|---|---|---|---|---|---|
| weighted F1 | 61.2 | 61.4 | 61.0 | 60.7 | **61.9** | 61.0 | 60.8 | 60.3 | 60.2 |
| macro F1 | 54.0 | 54.3 | 53.7 | 53.7 | **55.5** | 53.1 | 53.3 | 54.0 | 52.8 |
| mean AP | 60.2 | 60.0 | 59.3 | 59.3 | **61.4** | 61.0 | 60.1 | 61.0 | 59.0 |

Baselines use the representation with the best selection score, often their encoders. **With the same format for everyone, A1 is better than SimCLR, CLIP, GMC, FactorCL, CoMM and P on mean AP in all three formats** (encoders 61.8, heads 60.2, both 62.1). This does not extend to weighted and macro F1, where SimCLR and CoMM stay ahead of A1 with encoders + heads. It is a gain of the A1 representation at its selected preference; the comparison alone does not show that preference selection causes it.

## AV-MNIST
54E: selected 71.4, centroid 71.5, span 2.0, entirely below the centroid. Better than SimCLR, CoMM, CLIP and GMC; level with FactorCL and P. **With encoders and heads joined for every method, CLIP is the best (72.2; A1 71.7, 54E 71.8; both worse than CLIP).** With 5 to 10 % of the labels CLIP is the best method (69.2; A1 68.5, 54E 68.3). The three seeds of 54E failed the training check on the held-out unique losses; they were continued under the deviation approved before their scores were known (EXP72 protocol).

## CLIP and GMC (Exp79)
The V1 baseline called SimCLR on real data was cross-modal, that is CLIP. The present SimCLR trains each modality alone. On MOSEI and UR-FUNNY CLIP is 2 to 14 points below SimCLR. On TriFeature CLIP and GMC keep shape (100, 99.6) and lose texture (11.4, 28.3 against 70.5 for SimCLR). On MM-IMDb GMC is low (weighted F1 60.2, macro F1 52.8, mean AP 59.0): A1 and 54E are better than GMC on the three metrics.

## The three objectives, 100 % of the labels, 54E
| Dataset | Steering | Preference reproducible | Better than FactorCL and CoMM | Better than the strongest baseline |
|---|---|---|---|---|
| TriFeature, deformation | yes | yes | yes | yes |
| TriFeature, texture | yes | yes | level (better than FactorCL) | level (SimCLR) |
| MM-IMDb, weighted and macro F1 | yes | yes | yes | no (SimCLR) |
| MM-IMDb, mean AP | yes | yes | no (worse than FactorCL) | no (SimCLR) |
| AV-MNIST | yes, only downwards | yes | level (better than CoMM) | level (P) |
| MOSEI (7 tasks, 3 pipelines) | mostly yes | depends on the task | only happiness, own pipeline | no |
| UR-FUNNY | no or inconclusive | depends on the pipeline | no | no |

MOSI and MUsTARD: A1 and 54E are below CoMM and FactorCL by about 3 to 10 points, and the untrained input features are above every trained model.

## What the paper can claim
- A preference given to the encoder steers the representation reproducibly, strongly on controlled data and by 2 to 3 points on MM-IMDb.
- On real data the span is mostly a loss at the wrong preferences, not a gain above the centroid.
- No general superiority over SimCLR.

## Files
Tables 1 to 6 in `tables/`, all numbers in `tables/EXP78_summary.csv`, held-out losses in `tables/losses/`, figures in `figures/`. Base and adapter exchange: Exp77. Same format for every method: Exp75.
