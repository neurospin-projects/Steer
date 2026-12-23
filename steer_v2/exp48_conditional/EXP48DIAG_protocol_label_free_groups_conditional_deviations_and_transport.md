# EXP48 diagnostics protocol: label-free shared groups, conditional deviations and transport correspondences

Frozen 2026-12-23, before looking at any trained checkpoint. No network training: only clustering, matching and evaluation probes. Trifeature V2.

## Question

Handcrafted mining puts deformation in the encoder, but it is specific to this dataset. Can the learned representations supply cross-shape partners by themselves, without labels or a handcrafted descriptor?

## Models

| code | model | mining in training | seeds |
|---|---|---|---|
| A, B | Exp48, 512/256, SimCLR / conditional | no | 42 |
| D, E | Exp48, 256/64 and 256/128, conditional | no | 42 |
| F | Exp48 extension, E + mining | **yes (U1)** | 42 |
| X | `exp29_off_unifull_C` | **yes (U1)** | 42, 43, 44 |

**Deformation results of F and X are circular**, because these models were trained on handcrafted partners. They are shown but do not count as evidence. Texture was never mined in any of these models.

## Conditioning rule

Modality 1 is always conditioned on r2 and modality 2 on r1. The other modality cannot contain the unique factor being looked for. Conditioning h1 on r1 would subtract part of the deformation, because r1 contains it.

## Diagnostic 1: groups

K-means on r1, r2 and both together (9,600 training pairs). K is chosen without labels by the silhouette among 5, 8, 10, 12, 15, 20, 25, 30; K = 15 is reported only as a reference. Scores: ARI, NMI, and shape purity of the 10 nearest training neighbours, on held-out 3,000 and test 200.

## Diagnostic 2: conditional deviation

d_i = h_i - sum_j w_ij h_j, with w a Gaussian kernel on the other modality's shared head, summing to 1 over the training pool and excluding the image itself.

- **Main neighbourhood: 5 % effective neighbours.** The 50 % used in the Exp48 loss is so wide that the conditional mean would be close to the global mean. 50 % and 1 % are reported for the linear probe on the deviation.
- Shape, deformation and texture are probed (linear and MLP) in the original encoder, the conditional mean and the deviation.
- **Additivity is tested directly,** because good probes on d do not prove it: (a) variance of the class means split into shape, unique factor and interaction; (b) a linear probe of the unique factor trained on 10 shapes and tested on 5 unseen ones.

## Diagnostic 3: correspondences

For every pair of groups, images are matched by entropic optimal transport with uniform marginals (cosine cost, regularisation 0.05). Each image gets one partner in every other group.

- **Primary method:** deviation of h, transport, groups from Diagnostic 1 with label-free K.
- Comparisons: nearest neighbour instead of transport, centred h instead of the deviation, deviation of u, random partners, true shape groups (oracle, not label-free), and the two existing handcrafted partner sets scored by the same code.
- Scores: same deformation, same texture, same shape, shape NMI for the single best partner, and diversity (effective number of distinct partners / number of images).
- Reported on the 9,600 pairs that would be mined and on held-out 3,000. The 200-image test set is too small to match within groups (about 13 images each), so it is used for Diagnostics 1 and 2 only.
- **Stability:** 3 clustering restarts for every model, 3 training seeds for X. A, B, D and E have one training seed, so their stability across training seeds stays unknown.

## Reading rule (primary method, mining-free cases)

| result over all correspondences | reading |
|---|---|
| same wanted factor at least 50 %, same shape at most 10 % | promising: worth a training run |
| 25-50 % | weak |
| below 25 % | not useful |

Chance is 10 %. The limits come from earlier runs: partners at 15-23 % gave no gain in Exp18, while handcrafted ones at about 60-77 % gave most of the oracle gain in Exp22. Even a promising result needs a training run before any claim of generality.

## Verification

- Synthetic data with known structure: 97 % correct partners when the encoder is additive, 10 % (chance) when the unique factor exists only as an interaction with shape. The additivity score separates the two cases.
- Random partners give chance. A full run on a briefly trained local model completed.

## Expectations written beforehand

- Groups: close to the true shapes from r2, slightly less from r1.
- The deviation should lose most linear shape and keep the unique factor.
- Matching is the uncertain step. In mining-free models h1 holds only about 50 % deformation linearly, and position, size or colour may dominate the similarity. Weak deformation partners are the most likely outcome; texture may do better.
