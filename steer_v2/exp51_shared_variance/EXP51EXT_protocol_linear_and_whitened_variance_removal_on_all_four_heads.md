# EXP51 extension protocol: linear and whitened variance removal on all four heads

Frozen 2026-12-23, before any run. Trifeature V2, seed 42, pilot. Code: `train51full.py`, `escape51.py`, `analyze51full.py`. Background: [Exp51 report](EXP51_report_variance_penalty_shrinks_unique_information_in_shared_heads_but_does_not_remove_it.md).

## Question

Can a variance penalty remove unique information from r1, r2 and shape from u1, u2 while keeping the wanted factors? Does whitening prevent the network from only shrinking the unwanted signal?

## Setup

- **Start:** Exp48 F. Both encoders frozen (256-d); the four 128-d heads trained. No CLUB, noise, new heads or preference conditioning.
- **Four configurations, trained together** on identical batches and encoder outputs, each with its own heads and optimiser: AdamW 3e-4, 20-update warm-up, weight decay 1e-4, 1,000 updates. Evaluation at 0, 300, 1,000.
- **Acquisition, unchanged:** InfoNCE(r1, r2); conditional unified objective of F with mined partners for u1; conditional SimCLR for u2. The weights of the negatives use r1 and r2 of the **starting** checkpoint (frozen copies).
- **Groups, no labels, fixed:** r1 and u1 use k-means groups of the initial r2; r2 and u2 use groups of the initial r1.

| configuration | shared heads | unique heads | weight |
|---|---|---|---|
| control | - | - | 0 |
| B-linear | tr(S_W) / tr(S_V) | tr(S_B) / tr(S_V) | 1 |
| B-linear strong | same | same | 5 |
| B-whitened | tr[(S_V + eps I)^-1 S_W] / d | tr[(S_V + eps I)^-1 S_B] / d | 1 |

- **Covariance batch:** 128 images per group, 1,920 for 15 groups, for 128 dimensions. They come from the cached encoder outputs of four augmented views of the 9,600 training pairs, because the contrastive batch is too small for a 128-d covariance.
- **Numerics:** S_V = S_W + S_B, float64, Cholesky solve, gradients through both terms, eps = 1e-6 (heads are unit-norm, so the mean variance per direction is at most 0.008).
- **Routing:** L_R updates r1, r2; L_U1 updates u1; L_U2 updates u2; each penalty updates its own head.

## Verification before training (passed locally, repeated by the job)

- Gradients of the whitened penalty agree with finite differences. Routing is correct for all seven losses.
- **Rescaling:** when one private coordinate is shrunk 10 times, its linear penalty falls to 1 % and its whitened penalty stays at 99 %.
- **Limit of the protection:** it ends near eps. At a variance of 0.8 eps the whitened penalty of a private coordinate is down to 44 %, at 0.008 eps to 1 %.

## Two properties of the whitened penalty, known before the runs

1. **Shared heads can lower it substantially only by crossing eps.** With 15 groups, S_B has rank at most 14. If all 128 directions keep variance well above eps, the penalty is at least 114/128 = 0.89. It approaches 0 only when the other directions fall below eps. A low value is therefore not evidence of removal: standardised probes may still read those directions.
2. **It is weak on the unique heads.** S_B has rank at most 14, so the penalty is at most 14/128 = 0.11 because of the division by d. In the dry run its median gradient was 0.3 % (u1) and 0.9 % (u2) of the contrastive gradient, on a weakly trained test checkpoint. The formula and the weight are kept as specified. If the median ratio stays below 5 %, the head is read as **not tested**, not as a failure of whitening.

## Evaluation

- Linear (primary) and MLP probes, held-out 3,000 and test 200, for the four heads and both encoders; fresh critics; retrieval; effective rank; mean cosine.
- **Escape test:** each final head is split into directions with variance of at least 100 eps ("seen" by the penalty) and below ("low"). The unwanted factor is probed in each part. The whitened penalty is also computed at other values of eps.
- TensorBoard: all losses, variances, penalties, spectra, gradient norms and cosines, retrieval, collapse and drift, probes.

## Prespecified reading (held-out, update 1,000)

Success for one head, against **both** F and the control:

- unwanted factor at least -15 (linear) and at least -10 (MLP);
- shared heads: linear shape at least 95; unique heads: wanted factor at most 3 points lower (linear);
- no collapse (effective rank at least 2, mean cosine at most 0.95).

A fall in the linear probe only is "hidden", not removed. A configuration succeeds only if all four heads do.

**Escape** is concluded for B-whitened if the unwanted factor falls by the success margins in the seen part but not in the whole head.

## Expectations written beforehand

- B-linear repeats Exp51 on r1 and r2: large variance reduction, partial removal.
- B-linear strong lowers shape in u1 and u2 further, with some risk for deformation, which is mixed with shape.
- B-whitened pushes private directions of r1 and r2 towards eps, where they may stay readable; it changes u1 and u2 little.
- One seed: pilot results. Stop for discussion afterwards.
