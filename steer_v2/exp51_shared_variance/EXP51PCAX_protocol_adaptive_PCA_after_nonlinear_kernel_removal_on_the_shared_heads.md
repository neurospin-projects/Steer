# EXP51 protocol: adaptive PCA after nonlinear kernel removal, on the shared heads and, by amendment, on all four heads

**The amendment at the end replaces "unique heads unchanged": PCA is applied to r1, r2, u1 and u2.**

Frozen 2026-12-24, before any probe of the projected models. Trifeature V2, seed 42, pilot. **Nothing is trained.** Code: `pca51all.py`, `escape51.py` and `eval47b.py` (unchanged), `analyze51pcax.py`. Background: [Exp51PCA](EXP51PCA_report_adaptive_PCA_keeps_shape_and_brings_unique_factors_close_to_chance_without_training_and_further_training_brings_them_back.md), [Exp51KERNEL](EXP51KERNEL_report_kernel_penalty_does_not_remove_nonlinear_shape_from_unique_heads_but_cleans_the_main_directions_of_shared_heads.md), [Exp51BAL](EXP51BAL_report_balanced_gaussian_and_polynomial_kernel_strongly_reduces_shape_in_u2_and_keeps_texture_but_not_in_u1_or_shared_heads.md).

## Question

Does nonlinear removal followed by adaptive PCA make r1 and r2 more selective than Exp51PCA, while the desired information stays intact?

## Models

| source | checkpoint | status |
|---|---|---|
| B-linear strong | `exp51_full_linear5_s42` | reference, results of Exp51PCA reused |
| B-nonlinear (Gaussian, weight 5) | `exp51_kern_kernel5_s42` | new projection |
| balanced A (Gaussian) | `exp51_bal_gaussbal_s42` | new projection |
| balanced B (Gaussian + polynomial) | `exp51_bal_combobal_s42` | new projection |

## Procedure: that of Exp51PCA, unchanged

- **Basis:** eigenvectors of the mean of the covariances of r1 and r2, each centred on its own modality, on the 9,600 clean training images. One common basis per source model. No label is used.
- **k:** smallest number of components that keeps at least 99.5 % of the variance in r1 **and** in r2. The threshold is fixed; k at other thresholds is only reported.
- **Projection:** folded into the last linear layer of both heads, then the usual L2 normalisation.
- **Before / after:** "before" keeps all 128 components in PCA coordinates, the same function as the source; "after" keeps k. Values in the original coordinates are also given.
- **Unchanged:** both encoders, u1 and u2, copied as they are. PCA cannot change them, so their shape content is that of the source.
- **Check in the job:** applied to B-linear strong, the script must give the saved Exp51PCA model. Passed locally: k = 14, difference 0.

## Evaluation

Linear (primary) and MLP probes, held-out 3,000 and test 200: shape and deformation in r1 and u1; shape and texture in r2 and u2. Also k and variance kept, fresh critics, retrieval, effective rank.

**Strongest leakage:** the unwanted factor is probed over the whole head, over its directions with variance of at least 1e-4, and over those below. After PCA, all three are inside the retained subspace. The highest reading counts, for each probe.

## Prespecified reading (held-out), criteria of Exp51PCA

| verdict for one head | strongest leakage |
|---|---|
| at chance | at most 12.5 for both probes |
| near chance | at most 20 for both probes |
| partial | at least 15 (linear) and 10 (MLP) points below its own "before" |
| no sufficient reduction | otherwise |

- Shape at least 97 (linear) in the head, otherwise "shape lost".
- **A source succeeds** if r1 and r2 are both near chance or better, with shape kept.
- **Better than Exp51PCA:** at least 5 points lower in one head for one probe, no head or probe at least 5 points higher, and success not lost. If a source passes where Exp51PCA narrowly failed (r1, MLP 23.4 against 20) by less than 5 points, this is said and not read as an improvement.
- **Unique heads** are reported beside this and do not enter the verdict on r1 and r2. A model selective in all four heads also needs u1 and u2 to pass their own rules; according to Exp51BAL, only u2 of balanced B is "reduced".

## Known before the evaluation

- **Main directions, from the earlier reports** (unwanted factor, linear / MLP, separate basis per head): r1 is 15.1 / 20.4 for B-linear strong, 10.8 / 11.1 for B-nonlinear, 17.0 / 17.7 for balanced A, 15.9 / 25.6 for balanced B. r2 is between 10.0 and 11.5 for the three nonlinear models. These numbers were seen before this protocol was written, so the outcome is partly predictable.
- **k = 12 for B-nonlinear** (99.76 / 99.75 % kept) was seen in the local test. Fifteen groups can span up to 14 directions, so shape must be checked.

## Expectations written beforehand

- B-nonlinear: both heads near or at chance, the best candidate for an improvement.
- Balanced A: r1 near the limit of 20. Balanced B: r1 probably above 20 for the MLP, because its balanced removal on r1 was about half as strong as in B-nonlinear.
- The model with the cleanest shared heads is thus probably not the one with the cleanest u2.
- PCA removes information from the output of the head, not from the encoder. One seed; stop for discussion.

## Amendment, 2026-12-24: PCA on all four heads

Requested by the user after the version above was frozen. Written before any probe of a projected unique head.

**Seen before this amendment:** the shared-head version was run locally on B-nonlinear as a test of the chain. After PCA (k = 12), the strongest leakage is 11.1 / 11.8 in r1 and 10.4 / 10.5 in r2 (at chance), with shape 98.1 and 100. The rules for r1 and r2 are unchanged, and the shared heads of the new models are the same functions.

**Procedure**

- **r1, r2:** as above, one common basis and one k. They are compared with each other, so they need the same space.
- **u1, u2:** same 9,600 clean training images, same 99.5 % rule, no labels, but one basis and one k for each head. They are never compared with each other.
- **Sources:** all four, B-linear strong included, since Exp51PCA projected only its shared heads. "Before" is now all four heads with 128 components in PCA coordinates.
- **Outputs:** checkpoints `exp51_pca4_*`, tables `EXP51PCA4_tables.md`.

**Rules for u1 and u2** (those of Exp51BAL, against the common start, B-linear strong before PCA; strongest leakage of shape):

| verdict | condition |
|---|---|
| near chance | at most 20 for both probes |
| reduced | MLP at least 10 points below the start, linear not up by more than 3 |
| no sufficient reduction | otherwise |

- Wanted factor (linear) at most 3 points below the start, otherwise "wanted factor lost".
- **PCA helps a head** if the strongest leakage falls by at least 5 points for one probe against its own "before", rises by less than 5 for the other, and the wanted factor loses at most 3 points (linear). This separates the effect of PCA from that of the removal before it.
- **Selective in all four heads:** r1 and r2 near chance or better, u1 and u2 at least "reduced", with the wanted factors kept.

**Known and expected**

- Components kept in the unique heads: B-linear strong u1 95, u2 112; B-nonlinear u1 90, u2 115, of 128. For the shared heads: 14 and 12.
- In the unique heads, shape is readable from the directions with variance of at least 1e-4, which PCA keeps. **PCA is therefore expected to change little in u1 and u2.** The penalty of the shared heads concentrates shape into a few directions and shrinks the rest; the penalty of the unique heads does not concentrate anything.
- The threshold is not lowered for the unique heads: choosing it after seeing factor probes would use the labels.
