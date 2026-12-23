# EXP51 kernel extension protocol (B-nonlinear): kernel variance removal on all four heads

Frozen 2026-12-23, before any run. Trifeature V2, seed 42, pilot. Code: `train51kernel.py`, `escape51.py`, `analyze51kernel.py`. Background: [Exp51 extension report](EXP51EXT_report_strong_variance_penalty_passes_on_shared_heads_but_information_moves_to_tiny_directions_and_shape_stays_nonlinear_in_unique_heads.md).

## Question

B-linear strong aligns the group means only: in u1 and u2 the linear probe loses shape but the MLP keeps it (52.6 / 75.1 and 21.8 / 87.6). Does matching the whole group distributions with a kernel also remove the nonlinear part, while keeping deformation and texture? And does the kernel version clean r1 and r2 further?

## Setup

- **Start:** B-linear strong (Exp51 extension, weight 5, update 1,000), identical for the three configurations. Encoders (256-d) frozen; r1, r2, u1, u2 (128-d) trained. No CLUB, noise, PCA or new modules.
- **Unchanged:** InfoNCE; conditional objectives for u1 (with mining) and u2; AdamW 3e-4 with a 20-update warm-up; 1,000 updates; identical batches and encoder outputs for all.
- **Fixed:** label-free groups and references of the conditional negatives, both from Exp48 F as in the previous extension.

| configuration | r1, r2 | u1, u2 | weight |
|---|---|---|---|
| control | none | none | 0 |
| B-linear strong | tr S_W / tr S_V | tr S_B / tr S_V | 5 |
| B-nonlinear strong | W_k / (V_k + eps) | B_k / (V_k + eps) | 5 |

## Kernel

- V_k = 1 - mean K; W_k = 1 - weighted mean of K inside groups; B_k = V_k - W_k = half the weighted sum of squared MMDs between all pairs of groups. All pairs are used, diagonal included, so V_k = W_k + B_k exactly. eps = 1e-6.
- **Bandwidth:** fixed for each head, from the median squared distance m of the start on 3,000 random training views.
- **Three scales, one kernel:** k is the average of Gaussians with sigma^2 = m, m/4 and m/16. An average of Gaussian kernels is still characteristic. Reason, from the verification below: at sigma^2 = m alone the kernel is almost linear in this geometry.
- **Batch:** 1,920 images (128 per group), as before.
- **Shuffled groups:** B_k is never exactly 0 on a finite sample. The value with random groups (10 shuffles) is logged as the floor, with the distance to it in standard deviations.

## Verification (passed locally, repeated by the job)

- V_k = W_k + B_k and the MMD identity hold to 1e-12 or better; gradients agree with finite differences; routing is correct for all seven losses.
- **Test with equal group means and different covariances:** the linear penalty is 0 and has no gradient. The kernel penalty is 13 standard deviations above shuffled groups, with a clear gradient. By scale: m gives -12 (blind), m/4 gives 38, m/16 gives 143.
- **Tiny private directions in a shared head:** the kernel penalty is 3-5 times larger than the linear one, but it still falls when the directions shrink. A fixed bandwidth therefore **does not prevent** hiding information in tiny directions.

## Evaluation

At 0, 300 and 1,000 updates: linear (primary) and MLP probes of both encoders and all four heads, held-out 3,000 and test 200; fresh critics; retrieval; geometry. The unwanted factor is also probed separately in directions with variance of at least 1e-4 and below. TensorBoard: losses, kernel and linear variances, penalties, shuffled baselines, gradient norms and cosines, effective rank, collapse, retrieval, drift, probes.

## Prespecified reading (held-out, update 1,000)

The **highest reading** of the unwanted factor (whole head, main directions, tiny directions) is used for each probe.

| verdict for one head | condition |
|---|---|
| near chance | highest reading at most 20 for both probes |
| reduced | MLP at least 10 points below the start **and** the control, with no increase of the linear probe above 3 points |
| no sufficient reduction | otherwise |

- **Wanted factor kept:** linear shape at least 97 in r1 and r2; deformation (u1) and texture (u2) at most 3 points below the start and the control.
- **Collapse:** effective rank below 2 or mean cosine above 0.95.
- **Not tested:** median removal gradient below 5 % of the acquisition gradient.
- **Main question:** is shape in u1 and u2 at least "reduced" with B-nonlinear, and by at least 10 MLP points more than with the B-linear continuation?

A low B_k alone is not evidence of removal; only probes and fresh critics are.

## Expectations written beforehand

- u2: the MLP reading of shape falls clearly. u1: smaller effect, because deformation is mixed with shape, and some deformation may be lost.
- r1, r2: some further reduction, but the remainder stays readable in tiny directions. In the dry run, on a weakly trained checkpoint, the kernel penalty opposed InfoNCE on r1 and r2 more than the linear one did, so InfoNCE is watched.
- Control: unique information partly returns to r1 and r2, and linear shape returns to u1 and u2.
- One seed: pilot results. Stop for discussion afterwards.
