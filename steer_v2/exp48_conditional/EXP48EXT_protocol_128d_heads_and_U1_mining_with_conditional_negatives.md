# EXP48 extension protocol: 128-d heads and U1 mining with conditional negatives

Frozen 2026-12-23, before training. Trifeature V2, seed 42, two new configurations. Extends the [Exp48 protocol](EXP48_protocol_shared_conditioned_SimCLR_and_joint_dimension_reduction.md); everything not listed here is unchanged.

## Question

Exp48 D (encoder 256, heads 64) lowers the shape read linearly from the unique heads, but loses wanted information between encoder and head (linear: deformation 50.4 -> 38.5, texture 72.8 -> 47.7). Do 128-d heads recover it without giving the shape back? Does U1 mining then add deformation?

| config | encoder | heads | conditional weighting | U1 mining | status |
|---|---:|---:|---|---|---|
| D | 256 | 64 | yes | no | Exp48, reused |
| E | 256 | 128 | yes | no | new |
| F | 256 | 128 | yes | yes | new |

## Architecture

| module | D | E, F |
|---|---|---|
| encoder (AlexNet convolutions, one linear layer 9216 -> 256) | 4,829,248 | same |
| each head | 256 -> 256 -> 64 (82,240) | 256 -> 256 -> 128 (98,688) |
| total, 2 encoders + 4 heads | 9,987,456 | 10,053,248 |

Only the last linear layer of each head changes. Depth, hidden width, activation and normalisation are those of D.

## Matching

- E and F continue the **same** Stage A checkpoint (30 epochs, standard SimCLR), then train for 170 epochs. Conditional weights ramp up over the first 10 of these epochs.
- E and F use the same batches and the same augmented views. The partner images of F use their own random stream (checked).
- E starts from the same encoders and the same first head layers as D (checked), with the same seeds and loader settings. The last head layer cannot be matched, because its size differs. D's Stage A checkpoint cannot be reused for the same reason.

## Objectives

- L_R = InfoNCE(r1, r2). L_U2 = conditional SimCLR with weights from r1. Both identical in D, E and F.
- L_U1 in E: conditional SimCLR with weights from r2, as in D.
- L_U1 in F: the Exp29 unified objective. For each anchor, the candidates are the other in-batch views and one view of each batch image's mined partner:

  L = -log p(other view) - a log p(mined partner), with one shared denominator.

  The partner weight a ramps from 0 to 1 over 10 epochs, together with the conditional weights.
- **Conditional weights in F** cover all negatives, partner views included. A partner view is weighted with r2 of its own modality-2 image. Weights sum to the number of negatives.
- **Never negatives:** any view of the anchor image or of its designated partner.
- The bandwidth rule (50 % effective negatives, recalibrated every 6 steps) is that of Exp48. In F it is calibrated on the in-batch views; the fraction reached over all candidates is logged.
- Partners are those of Exp29 for seed 42: a label-free but **dataset-specific** shape-residual descriptor, 77 % same deformation and almost never the same shape. Labels are not read during training.
- No CLUB, HSIC, noise, preference conditioning or PaLoRA. Gradient routing as in Exp48; conditional weights are detached.

## Verification before launch (passed)

- At zero conditional weighting, the F objective equals the Exp29 implementation (difference 0). At full weighting it equals an independent explicit computation (difference below 1e-14).
- Both positives and the anchor have zero negative weight.
- L_U1 of F updates only encoder 1 and head u1.

## Reading rules (linear probe primary, MLP secondary; held-out 3,000, with test 200 reported)

An effect needs linear and MLP changes of the same sign, both of at least 3 points. One seed: pilot evidence only.

1. **Recovery, E - D:** deformation in u1 and texture in u2 rise as an effect.
2. **Leakage reduction kept:** at least half of the linear reduction from C to D remains, i.e. shape at most 67.6 in u1 and 82.2 in u2.
3. **Mining, F - E:** deformation in u1 rises as an effect.
4. **Integrity:** shape at least 90 in r1 and r2; no collapse (effective rank at least 5, mean cosine below 0.9).
5. **Ready for the CLUB test:** deformation and texture within 3 linear points of the strongest existing heads (83.4 and 62.1).

Also reported: information lost from h1 to u1 and from h2 to u2, unique information in r1 and r2, fresh-critic AUC, effective rank, and Exp27 / Exp29 references. "Removed" is used only if the MLP probe and the fresh critic also fall.

## Expectations written beforehand

- **E should land between D (heads 64) and B (encoder 512, heads 256: deformation 48, texture 55, shape 74 / 92).** More capacity probably brings back some linear shape.
- **E cannot reach 83 % deformation,** because its encoder holds only about 50 % linearly.
- **F should raise deformation in h1 and u1.** Texture should not change much, since U2 is unchanged.

## Limits of the two contrasts

- E - D changes the size of all four heads, including the shared heads that set the conditional weights.
- F - E changes more than the positives: it also adds partner views as negatives and raises the total weight of L_U1 (up to 1 + 1), as in Exp29. Exp12 found that raising the U1 weight alone did not lift deformation.
- F uses dataset-specific mining. It can support a mechanism test for CLUB, not a claim of generality.
