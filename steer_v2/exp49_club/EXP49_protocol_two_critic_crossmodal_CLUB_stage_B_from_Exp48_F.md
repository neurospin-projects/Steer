# EXP49 protocol: cross-modal CLUB as stage B, from Exp48 F

Frozen 2026-12-23, before any Jean Zay run. Trifeature V2, seed 42, one pilot of 300 updates. No preference and no steering. Code: `train49.py`, `analyze49.py`; critics from `exp44_club_reliable/critic44.py`.

## Question

Can cross-modal CLUB remove shape from u1 and u2 while keeping deformation and texture? If so, does the removal happen in the heads, the encoders, or both?

## Start

Exp48 F (`exp48_red128_condmine_s42`): encoders 256-d, four heads 128-d, conditional negatives, mined U1. Held-out, linear / MLP:

| | wanted factor | shape | fresh-critic AUC |
|---|---|---|---|
| u1 | deformation 80.7 / 83.7 | 70.1 / 79.8 | 0.878 (with r2) |
| u2 | texture 55.0 / 65.8 | 84.8 / 94.7 | 0.880 (with r1) |

## Configurations

| | encoders and shared heads | unique heads | CLUB |
|---|---|---|---|
| A | frozen | trained | no |
| B | frozen | trained | yes |
| C | trained | trained | no |
| D | trained | trained | yes |

- **Loss:** L_R + [L_U1(F) + 0.5 CLUB(u1, sg r2)] + [L_U2(F) + 0.5 CLUB(u2, sg r1)]. L_R is constant in A and B.
- **Contrastive objectives of F, unchanged:** conditional weights at full strength, bandwidth recalibrated every 6 updates, mined partner weight 1.
- **Routing:** CLUB(u1, r2) reaches proj_u1 and, in D, encoder 1. CLUB(u2, r1) reaches proj_u2 and, in D, encoder 2. Checked by assertion every 10 updates. Frozen parts are checked for zero change every 10 updates.
- **Optimiser:** new AdamW, 3e-4 as in Exp44, after a linear warm-up over 20 updates, weight decay 1e-4, batch 128, identical in all four runs. F's optimiser state was not saved; without warm-up the first update raised L_R from 3.5 to 5.5 in a local test, with it the jump disappears. F also ended with a learning rate near 0, so C may drift. C is the control for this.
- **Matching:** the four runs share the start, batches, augmentations and number of updates. Critic work has its own random streams.

## CLUB and critics

- **Two critics per direction,** 256 -> 512 -> 512 -> 1, ReLU, independently initialised, Adam 1e-4. The penalty uses the mean of their two estimates, set to 0 when negative (Exp27 / Exp44 convention). Signed values are logged.
- **No gradient cap.** Exp44 limited the CLUB gradient to half of the contrastive one, which reduced the effective coefficient to 0.04-0.15. Here beta = 0.5 is applied as specified. The ratio of the two gradients is logged.
- **Fitting:** both augmented views of the 9,600 training pairs (19,200 rows), 1,280 pairs held out for validation. Early stopping on the held-out loss and best weights restored, for both critics.
- **Reliability (Exp44 thresholds, unchanged):** the two critics must agree with cosine >= 0.7 on d CLUB / d u (tangential) and on the head-parameter gradient, and norm ratios must lie in [0.5, 2].
- **Cycle:** 10 updates with frozen critics; recompute the representations (from cached images in C and D); refit both critics from their current weights; check.
- **From scratch:** every 50 updates both critics are replaced by newly initialised ones. A warm pair that disagrees is refitted from scratch immediately.
- **Stop:** B or D stops when a pair fitted from scratch disagrees. Thresholds are not relaxed.
- **Controls** fit scratch pairs every 50 updates as a diagnostic only.

Changes from Exp44, each answering a problem found there: two averaged critics instead of one; early stopping for every critic in use; scratch pairs instead of comparing against warm ones; no cap.

## Evaluation

`eval47b.py` before and after, for h1, h2 and all four heads: linear probe (primary), MLP probe, fresh evaluation critics (AUC), effective rank, mean cosine. Held-out 3,000 and test 200. If a CLUB run stops early, its control is also evaluated at the same update.

## Prespecified reading (per head, held-out)

| criterion | requirement |
|---|---|
| shape removed, linear | at least -15 points, against F **and** against the matched control |
| confirmed | MLP shape at least -10 points against both, and fresh-critic AUC at least -0.05 against F |
| wanted factor kept | linear loss at most 3 points against both |
| shared heads kept | linear shape in r1 and r2 at least 95 |
| no collapse | effective rank at least half of the control, mean cosine at most 0.9 |

- **SUCCESS** needs all five. Linear removal alone reads "hidden from the linear probe", not "removed".
- The -10 points and -0.05 for confirmation were chosen here, because the request asks for "meaningful suppression" without a number.
- **Location:** B can only change the heads. For D, shape in h1 and h2 against C shows whether the encoder changed.
- A longer run is justified only if at least one head passes linear removal and confirmation with reliable critics.

## Expectations written beforehand

- The main risk is evasion, as in Exp44: the heads lower the estimate of the critics in use while new critics and probes still find shape. The logged "stale - fresh" loss measures this directly.
- Encoder shape in D should stay high, because L_R needs it for r1 and r2.
- One seed: any result is a pilot result.
