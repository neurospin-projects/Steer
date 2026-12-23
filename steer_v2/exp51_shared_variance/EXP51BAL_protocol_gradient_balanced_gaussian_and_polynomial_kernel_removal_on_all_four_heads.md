# EXP51 balanced kernel extension protocol: gradient-balanced nonlinear disentanglement on all four heads

Frozen 2026-12-23, before any run. Trifeature V2, seed 42, pilot. Code: `train51bal.py`, `escape51.py`, `analyze51bal.py`. Background: [Exp51 kernel report](EXP51KERNEL_report_kernel_penalty_does_not_remove_nonlinear_shape_from_unique_heads_but_cleans_the_main_directions_of_shared_heads.md).

## Question

In Exp51KERNEL the kernel gradient on u1 and u2 was 8-9 % of the contrastive gradient and almost parallel to the linear one (cosine 0.96), and the penalty was barely minimised. Can a stronger (A) and genuinely nonlinear (B) removal gradient make all four heads selective with one mechanism?

## Runs

| run | kernel | removal strength | source |
|---|---|---|---|
| control | - | none | Exp51KERNEL |
| linear, weight 5 | linear | fixed 5 | Exp51KERNEL |
| Gaussian, weight 5 | mean of three Gaussians | fixed 5 | Exp51KERNEL |
| **A** | mean of three Gaussians | balanced, rho = 0.5 | new |
| **B** | 0.5 (z.z')^2 + 0.5 Gaussian mean | balanced, rho = 0.5 | new |

- **Unchanged:** start (B-linear strong), frozen encoders (256-d), four trained heads (128-d), contrastive objectives, mining, fixed references and groups, AdamW 3e-4 with a 20-update warm-up, 1,000 updates, fixed bandwidths (sigma^2 = m, m/4, m/16). No CLUB, PCA, noise or new modules.
- **Matching:** the seeds of batches, augmentations and covariance samples are those of Exp51KERNEL. The analyzer verifies settings, bandwidths and first-step losses, and says so if the runs do not match. In the local dry run the first-step losses were identical.
- **Penalties:** W_k/(V_k + eps) for r1 and r2, B_k/(V_k + eps) for u1 and u2, with V_k = W_k + B_k exactly.

## Gradient balancing: one rule for the four heads

coefficient = 0.5 x median |acquisition gradient| / (median |removal gradient| + 1e-8), on the parameters of the head.

- **First value:** 20 separate batches before training. **Then** every 50 updates, from the last 50 updates. The coefficient is a number: no gradient passes through it.
- **Safeguards:** at most a factor 2 per recalibration; never above 10 times the first value of that head.
- **The ratio is a median target**, not a constraint at each update: single batches vary around it.
- **Consequence for the shared heads:** in Exp51KERNEL the ratio was 1.09 (r1) and 0.80 (r2). With rho = 0.5, removal is therefore about half as strong there as before, and 5-6 times stronger on u1 and u2.

## Kernel diagnostic (before training, by the job)

On the start, over 20 batches: each Gaussian alone, their mean, the polynomial and the combination, for each head. Reported on head parameters: gradient norm, cosine with the linear gradient, orthogonal component and its reproducibility between two halves of the batches, gradient norm with random groups, penalty against random groups, and the coefficient given by the rule. It does not change the configurations.

## Verification (passed locally, repeated by the job)

- V = W + B and k(z, z) = 1 for every kernel; gradients agree with finite differences; routing correct for all seven losses; safeguards behave as stated.
- **Groups with identical means and different covariances:** the linear penalty is 0. Distance from random groups, in standard deviations: polynomial 292, combination 284, Gaussian mean 14.

## Evaluation

At 0, 300 and 1,000 updates: linear (primary) and MLP probes of both encoders and all four heads, held-out 3,000 and test 200; the unwanted factor also in the main (variance of at least 1e-4) and tiny directions; fresh critics; effective rank; retrieval; collapse. TensorBoard: losses, variances, every kernel penalty, coefficients, gradient ratios and cosines, random-group levels, probes, drift.

## Prespecified reading (held-out, update 1,000)

Highest reading of the unwanted factor over the whole head, main and tiny directions, for each probe; same rules as Exp51KERNEL.

| verdict for one head | condition |
|---|---|
| near chance | at most 20 for both probes |
| reduced | MLP at least 10 points below the start and the control, linear not up by more than 3 |
| no sufficient reduction | otherwise |

- **Wanted factor kept:** linear shape at least 97 in r1, r2; deformation (u1) and texture (u2) at most 3 points below the start and the control. **Collapse:** effective rank below 2 or mean cosine above 0.95.
- **Was the penalty minimised?** If more than 50 % of its initial excess remains (above random groups for u), a failure is read as "penalty not minimised", not as evidence against matching distributions.
- **Strength:** A against Gaussian weight 5. **Nonlinear sensitivity:** B against A. An effect counts if the highest MLP reading is at least 10 points lower, on u1 or u2.
- **The unified framework succeeds** only if all four heads are at least "reduced", with the wanted factors kept.

## Expectations written beforehand

- A lowers the penalty on u1 and u2 more than before, but may push mostly along the linear direction.
- B lowers the MLP reading of shape more than A, if second-order structure carries it. Shape could also sit in higher-order structure, which the polynomial does not see.
- Risk: stronger removal may cost deformation in u1, where both factors are mixed.
- r1, r2: the main directions stay clean or slightly less clean than with weight 5; tiny directions stay readable, because nothing here removes them. **So a full success on r1 and r2 is unlikely without PCA.**
- One seed: pilot results. No larger grid; stop for discussion.
