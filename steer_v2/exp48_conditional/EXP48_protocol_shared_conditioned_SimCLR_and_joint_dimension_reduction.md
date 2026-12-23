# EXP48 protocol: shared-conditioned SimCLR and joint dimensional reduction

Frozen 2026-12-23, before training. Trifeature V2, seed 42, 2 × 2 pilot. No factor label, descriptor, external model or noise is used in training.

## Architectures (per modality; both modalities identical)

| layer | original | reduced |
|---|---|---|
| AlexNet convolutions | 2,469,696 parameters | the same, with identical initial weights |
| final encoder mapping, then L2 normalisation | Linear 9216 → 512 | Linear 9216 → 256 |
| encoder parameters | 7,188,800 | 4,829,248 |
| each head (r, u), then L2 normalisation | Linear 512 → 512, ReLU, Linear 512 → 256 | Linear 256 → 256, ReLU, Linear 256 → 64 |
| parameters per head | 393,984 | 82,240 |
| **trained total (2 encoders, 4 heads)** | **15,953,536** | **9,987,456** |

The head's hidden width equals its input width in the existing design, so it also falls from 512 to 256. No layer is added or removed. Smaller dimensions are not claimed to bound mutual information.

## Objectives

- L_R = InfoNCE(r1, r2), unchanged. Total loss = L_R + L_U1 + L_U2 in both stages.
- **Standard:** SimCLR (NT-Xent) on two augmented views.
- **Conditional:** the same positive; negative j of anchor i gets weight w_ij ∝ exp(−‖r_i − r_j‖² / 2σ²), rescaled so each row sums to the number of negatives (2B − 2 = 254).
  - U1 uses r2 and U2 uses r1, L2-normalised and detached. View a pairs with view a, and b with b.
  - The anchor and its positive carry no weight.
- **Bandwidth rule (both architectures):** σ is set by bisection so that the mean effective number of negatives, (Σw)² / Σw², is **50 %** of 254. It uses the shared representations of the last 8 training batches and is recomputed every 6 steps, because a smoke test showed the shared heads drifting within an epoch.
- **Why 50 %:** in Exp13, a similar weighting with 12–28 % effective negatives cost 8 points of deformation. Softer weighting in Exp18 lost much less. The choice therefore draws on earlier labelled evaluations, though not on labels in training. No other value is run.

## Schedule

- **Stage A:** epochs 1–30, standard SimCLR, one run per architecture.
- **Label-free gate:** log N − L_R ≥ 1 nat on the 200 validation pairs. If it fails, Stage B does not start for that architecture.
- **Stage B:** epochs 31–200. Both continuations start from the same Stage A weights, optimiser state and data order. The conditional weights ramp linearly from uniform over 10 epochs.
- Recipe: AdamW 3e-4, weight decay 1e-4, cosine over 200 epochs, 2,400 of 9,600 pairs per epoch, batch 128, temperature 0.1, same augmentations. Final weights are evaluated.

| configuration | architecture | unique objective in Stage B |
|---|---|---|
| A | original | standard |
| B | original | conditional |
| C | reduced | standard |
| D | reduced | conditional |

## Gradient routing

L_R → both encoders, r1, r2. L_U1 → encoder 1, u1. L_U2 → encoder 2, u2. No gradient passes through the weights.

**Verified before launch:** with unit weights the loss equals NT-Xent (difference 0.0); the weighted loss matches the formula (< 1e-14); routing is exact for both architectures at full weighting. The trainer rechecks routing every 100 steps and stops on any leak.

## Evaluation

- Stage A and final checkpoints. Refitted linear and MLP probes on h1, h2, r1, r2, u1, u2; held-out 3,000 and test 200.
- Effective rank (absolute and per dimension), collapse, retrieval, fresh-critic AUC, CKA and HSIC, as monitoring only.
- References at the centroid: Exp27 D, `exp29_off_unifull_C`, `exp29_cond_v1steer_mined`, Exp43. The linear probe is identical; the reference MLP uses a slightly different early-stopping split.
- Contrasts: B − A, C − A, D − C, D − B, (D − C) − (B − A).
- With one seed, a contrast counts as an effect only if linear and MLP agree in sign and both reach 3 points on held-out.

**A configuration is promising if** shape stays ≥ 90 % in r1 and r2 (both probes); deformation in u1 and texture in u2 are within 3 points of the strongest existing model, or better; and nothing collapses (effective rank ≥ 5, mean cosine < 0.9). Leftover shape in u1 and u2 is reported and is not a failure.

## Expectations, written before the run

- **Deformation will probably miss the reference.** The strongest models reach about 83 % using mined positives. Instance-only objectives gave 47–60 % in Exp12–18.
- **The conditional weighting may trade deformation for less shape,** as in Exp13 and Exp18, where deformation appeared to be read through shape. New here: weights come from the other modality's learned shared head, start after a warm-up, are softer, and are applied to texture too.
- **64-d heads cost about 10 points of deformation in Exp27h.** Here the encoder shrinks as well.

## Next

Exp49 (CLUB) and Exp50 (preference conditioning) are not built or launched.
