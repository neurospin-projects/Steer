# STEER_EXP50 C1: continuous variance removal with adapter learning rate x1, branched from A1

Written 2026-12-24, before any C1 result and before any A1 result after epoch 30. Trifeature, seed 42.

## 1. Question

With routing, the x10 adapter rate stopped texture learning (epoch 30, one seed: 17/14 against 53/50 with x1). Does the corrected setting, with the removal of Exp50 C, give acquisition, encoder steering and cleaner heads at the same time?

## 2. Configuration

C1 = Exp50 C with one change, adapter learning rate x1 (3e-4, as the backbone). Equivalently C1 = A1 + the removal of C. Code: `steer_exp50/train50c.py --config C1`, the trainer of C; objective, detached conditioning, neighbourhoods, bandwidths, calibration, target 0.5, ramp and routing are the same functions. 256-d encoders, 128-d heads, rank 4, 15 preferences, both encoders and four heads trained together, 200 epochs, 3,600 updates. No gradient clipping, as in A1 and C.

Removal: medians and calibration from epoch 40 (update 720), applied from update 740, full strength after 180 more updates.

## 3. Branching from A1

A1 and C1 are the same run until epoch 40, so C1 starts from A1's state of epoch 30: encoders, heads, adapters, optimiser, scheduler, calibration buffers, random states. Sampling and augmentation are seeded per epoch. The folder of A1 is only read.

Checked locally on a compressed 6-epoch schedule (removal from epoch 2):

| check | result |
|---|---|
| C1 branched against C1 from scratch, all snapshots to the end, including active removal | difference 0.0 |
| C1 against A1, weights and logged losses, until calibration starts | 0.0 |
| gradient of a calibration update against the A1 update, double precision | 4e-14 (rounding) |

So from update 720 to 740 the two runs separate by rounding only, amplified by training; from 740 by the removal. In the real run the log prints the weight difference to A1 at the branch, and at epoch 40 if A1 has already saved that epoch.

## 4. Reading, fixed now (rules of STEER_EXP50, CD and NR, unchanged)

Final model, held-out 3,000, test 200 next to it. Primary comparison: **C1 against A1**.

| rule | condition |
|---|---|
| Steering, deformation in h1 and texture in h2 | own vertex minus centroid >= +5 linear held-out; MLP and test positive |
| Clean head, at C and at the own vertex | strongest reading <= 20 for both probes, or MLP at least 10 below A1 with linear at most 3 above |
| Wanted factor kept | at most 3 points below A1, both probes, at C and at the own vertex |
| **Success** | both factors steer, four clean heads, four wanted factors kept |

Reported next to it: texture recovered against C (h2 at least +10 at C and U2, both probes; u2 higher); steering of A1 maintained (gain at most 3 points lower, span at least 80 %); distance to Exp48 F.

Added for this run, not part of success: **stable** = the largest encoder output before normalisation, over both encoders and four vertices, stays within 10 times its epoch-30 value.

"Removed" only if linear probe, MLP and fresh critic all fall. PCA is a diagnostic after training, reported separately before and after.

| comparison | differences | status |
|---|---|---|
| A1 - C1 | removal | matched, primary |
| C - C1 | adapter rate | matched |
| CN - C1, N1 - C1 | two each | contextual |
| Exp48 F | architecture, starting weights | contextual |

## 5. Monitoring

Live validation and sizes after epochs 40, 42, 50, 60, 80, 100, 120, 150, 175, 200: linear (ridge) and MLP probes of h, r, u at R, C, U1, U2; size per layer, adapter/base ratio, CKA between vertices, with a warning above 10 times the epoch-30 size. Every 10 updates: losses, penalties, coefficients. Every 50: removal/acquisition ratios, conflicts, strength per preference. Every 10 epochs: effective rank. Snapshots of epochs 30, 40, 50, 60, 80, 100, 120, 150, 175, 200 are measured after training with the logistic and MLP probes, held-out and test. The live probe reads lower than the logistic one; compare it only with itself.

## 6. Real data

- Adapter rate is already x1 (3e-4) with clipping at 1 in Exp31, 34, 39 and the STEER_EXP50 real-data trainers. Variant C of `train50mbc.py` therefore already has the C1 setting; no new code is needed.
- No abnormal growth in the saved models that could be measured: largest output 67. The weights of the STEER_EXP50 real-data runs are not local and were not measured.
- Not launched. The shared objective there is solved mostly from sequence length (`STEER_REALDATA_AUDIT_report_*.md`); the loader needs repair first.

## 7. Limits

- One seed. Success needs seeds 43 and 44.
- At epoch 30 the A1 adapters were small (adapter/base 0.33 at most per layer at the four vertices) and no steering was demonstrated. Weak steering in A1 itself is a real possibility; C1 would then fail the first rule for a reason unrelated to removal.
