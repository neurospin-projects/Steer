# EXP51 protocol (B-linear): remove unique information from the shared heads with a within-group variance penalty

Frozen 2026-12-23, before any Jean Zay run. Trifeature V2, seed 42, pilot. Number 51 is used because Exp50 stays reserved for steering. Code: `train51.py`, `analyze51.py`.

## Question

The shared heads of Exp48 F keep all the shape but also carry unique information. Can groups found without labels be used to remove it?

| F, held-out, linear / MLP | unwanted factor | shape |
|---|---|---|
| r1 | deformation 67.8 / 78.0 | 98.1 / 97.7 |
| r2 | texture 61.5 / 62.0 | 100 / 100 |

## Design

- **Start:** Exp48 F (`exp48_red128_condmine_s42`), architecture unchanged (encoders 256-d, heads 128-d).
- **Trainable:** `proj_r1` and `proj_r2` only. Encoders and unique heads are frozen. Every 25 updates all their parameters and buffers are checked for zero change. The networks have no batch normalisation, so there are no running statistics to drift.
- **Groups:** the k-means procedure of the Exp48 diagnostics, K chosen by the silhouette, no labels, on the 9,600 training pairs at the start, then fixed. Groups for r1 come from r2; groups for r2 come from r1. The other head cannot contain the factor to be removed. In the diagnostics, F gave K = 15 and an agreement with the true shapes (ARI, training pairs) of 1.00 for r2 and 0.98 for r1.
- **Loss:** InfoNCE(r1, r2) + alpha [W(r1) / (V(r1) + eps) + W(r2) / (V(r2) + eps)], alpha = 1, eps = 1e-6. W = mean squared distance to the group mean, V = total variance, both on the L2-normalised head outputs of the batch, which are the outputs evaluated.
- **Batches:** 128 pairs, balanced over the groups found from r2 (8 per group when K = 15, plus a random fill). The smallest group of each batch is logged; a group with a single member is left out of the statistics.

| arm | loss |
|---|---|
| control | InfoNCE only (the penalty is measured but not applied) |
| B-linear | InfoNCE + penalty |

- **Matched:** groups, batches, augmentations, optimiser (new AdamW, 3e-4, 20-update warm-up as in Exp49, weight decay 1e-4), 1,000 updates.
- **Checkpoints:** 0 (= F, already evaluated), 300 and 1,000. The final one decides.

## Evaluation

`eval47b.py`: linear (primary) and MLP probes for both encoders and all four heads, matched-instance and same-shape retrieval, effective rank, fresh critics. Held-out 3,000 and test 200.

## Prespecified reading (held-out, at 1,000 updates, for r1 and r2 separately)

| criterion | requirement |
|---|---|
| unwanted factor, linear | at least -15 points, against F **and** against the control |
| survives nonlinear probing | MLP at least -10 points against both |
| shape kept | linear at least 95 |
| frozen parts | probe values of h1, h2, u1, u2 identical to F |

- **SUCCESS** needs all of them. A linear reduction alone reads "hidden from the linear probe", not "removed".
- The -10 points for the MLP is set here, as in Exp49, because the request gives no number for it.
- **Cooperation or conflict:** mean cosine between the InfoNCE and penalty gradients on each head. Above +0.05 cooperate, below -0.05 conflict, otherwise nearly independent. The validation InfoNCE against the control shows the cost.

## Limits known beforehand

- **A smaller variance is not less information.** The heads have no noise, and the probes rescale every dimension. Deformation can shrink to a tiny amplitude, make W / V small, and stay fully readable. The probes decide, not the penalty.
- The penalty acts on squared distances to group means. It does not target nonlinear dependence.
- Two images with the same shape remain distinguishable for InfoNCE only through what the two modalities share. By construction that is shape alone, so on new images removing the unique factors should cost InfoNCE little. On training pairs, unique information can help to memorise the pairs, which would appear as conflict.
- Balanced, discrete shapes make this an easy case for clustering. One seed.

After this experiment: stop for discussion. No kernel variant, CLUB, HSIC or preference conditioning is built.
