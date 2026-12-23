# EXP51 PCA extension protocol: adaptive PCA and smaller shared heads from B-linear strong

Frozen 2026-12-23, before any run. Trifeature V2, seed 42, pilot. Code: `train51pca.py`, `escape51.py`, `analyze51pca.py`. Background: [Exp51 extension report](EXP51EXT_report_strong_variance_penalty_passes_on_shared_heads_but_information_moves_to_tiny_directions_and_shape_stays_nonlinear_in_unique_heads.md).

## Question

In B-linear strong, the unique information left in r1 and r2 sits in directions with about 0.1 % of the variance. Does removing these directions, without labels, remove the information, and does it stay removed when training continues?

## Setup

- **Start:** B-linear strong (alpha 5, update 1,000). Encoders (256-d) and u1, u2 (128-d) frozen. No noise, CLUB or new modules.
- **Common PCA basis:** eigenvectors of the average of the two covariance matrices of r1 and r2 on the 9,600 clean training images. Each covariance is centred on its own modality, so the constant offset between modalities does not count as a direction.
- **Reduction:** the basis is folded into the last linear layer of both heads, followed by the usual L2 normalisation. The output is exactly the projected and renormalised r (checked to 1e-7). The mean is not subtracted, so the cosines used by InfoNCE keep their meaning.

| model | shared dimension | training |
|---|---|---|
| start | 128 | none |
| continued 128 (control) | 128 | 1,000 updates |
| A1 | 32 | 1,000 updates |
| A2 | 16 | 1,000 updates |
| B, adaptive PCA | smallest k keeping at least 99.5 % of the variance in r1 **and** in r2 | none |

- **Training:** InfoNCE(r1, r2) + 5 tr(S_W)/tr(S_V), AdamW 3e-4 with a 20-update warm-up, identical batches for the three trained models. Same label-free groups as Exp51 (from r2 / r1 of Exp48 F), same covariance batches (1,920 images).
- **Same coordinates for all:** the control is also expressed in PCA coordinates (all 128 components, the same function as the start). Otherwise, probes that standardise each coordinate would treat the models differently. The start is reported both as saved and in PCA coordinates.
- **Added:** PCA to 32 and 16 without training (update 0). This separates the effect of the projection from the effect of training.

## Evaluation

At 0, 300 and 1,000 updates: linear (primary) and MLP probes of both encoders and all four heads, held-out 3,000 and test 200, including shape in u1 and u2; fresh critics; retrieval; geometry. TensorBoard: InfoNCE, within-group variance, spectra and effective rank, gradient norms and cosines, retrieval, collapse, drift, probes.

**Highest reading.** The last report showed that a probe of the whole head can miss information in tiny directions. The unwanted factor is therefore also probed separately in directions with variance of at least 1e-4 and below. The verdict uses the highest of the three readings, for each probe.

## Prespecified reading (held-out)

| verdict for one head | highest reading of the unwanted factor |
|---|---|
| at chance | at most 12.5 for both probes |
| near chance | at most 20 for both probes |
| partial | at least 15 (linear) and 10 (MLP) points below the start in PCA coordinates |
| no sufficient reduction | otherwise |

- Shape must stay at 97 or more (linear) in the head; otherwise "shape lost".
- **A method succeeds** if both r1 and r2 are near chance or better with shape kept.
- **Return of unique information:** an increase of at least 5 points in the highest reading between the PCA start and update 1,000, for either probe.
- If several methods succeed, the simplest is preferred: adaptive PCA first, since it needs no training and no chosen dimension.

## Known before the runs

- In the last report, the 14-15 directions with variance of at least 1e-4 read deformation at 15.1 / 20.4 (r1) and texture at 10.1 / 15.9 (r2). Those directions were computed for each head separately; here the basis is common. r1 is therefore borderline for "near chance" with the MLP.
- 15 groups need at most 14 directions. With 32 dimensions, about 17 spare directions remain, and probes may still read them.
- k is chosen without labels, but the 99.5 % threshold suits this case because the penalty already concentrated the variance. k is also reported for other thresholds.

## Expectations written beforehand

- Adaptive PCA selects about 14-16 components and does most of the work; 16 dimensions behave similarly.
- 32 dimensions keep more of the unique factors.
- Shape in u1 and u2 does not change, because these heads are frozen.
- One seed: pilot results. Stop for discussion before changing the unique heads or adding seeds.
