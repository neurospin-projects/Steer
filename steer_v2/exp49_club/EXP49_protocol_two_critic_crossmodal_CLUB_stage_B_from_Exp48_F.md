# EXP49 protocol: cross-modal CLUB as stage B, from Exp48 F

Frozen 2026-12-23; the critic procedure was revised the same day, before any result was seen. Trifeature V2, seed 42, one pilot of 300 updates. No preference and no steering. Code: `train49.py`, `analyze49.py`; critics from `exp44_club_reliable/critic44.py`.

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
- **Fresh batches:** each critic batch is a new random draw of 128 rows; embeddings are recomputed with the updated model before every refresh.

### Continuous reliability (B and D)

1. Fit and check the critics, then freeze them.
2. `block` representation updates. The block starts at 1 and never exceeds 5.
3. Recompute the embeddings and refresh both critics from their current weights. The number of critic updates is adaptive: training continues until the held-out loss stops improving.
4. Check again. Representation updates resume only if the check passes.

| check | requirement (never relaxed) |
|---|---|
| convergence | early stopping reached within 30,000 updates per critic |
| agreement of the two critics | cosine >= 0.7 and norm ratio in [0.5, 2], on d CLUB / d u (tangential) and on the unique-head parameter gradient |
| held-out loss | the two critics within 0.1 nats |
| audit every 25 updates | an independent critic fitted from scratch must agree with each critic in use, by the same thresholds |

- **Block size:** +1 after 5 stable refreshes in a row. -1 when the critics in use had gone stale, meaning that refreshing them improves the held-out loss by more than 0.1 nats. Back to 1 after a recovery.
- **Recovery:** any failed check pauses the representation updates and refits both critics from scratch, at most 3 times. Failures and attempts are counted and reported.
- **Failure:** if no attempt passes, the last reliable model is restored and saved, and the run stops.
- **Exhausted dependence:** when u and r become independent, the CLUB gradient is only noise and critics cannot agree. If recovery fails but both new critics find nothing (held-out AUC <= 0.55 and loss >= -0.05 nats), the direction is reported as exhausted and its penalty is off until the next refresh. This is reported separately and is not counted as passing the agreement test.
- **Controls** fit scratch pairs every 50 updates, as a diagnostic only.
- **Checkpoints at 50, 100 and 200 updates** in all four runs, with linear and MLP probes and fresh evaluation critics. Probe results are written to TensorBoard after training and never influence it.

Changes from Exp44, each answering a problem found there: two averaged critics instead of one; early stopping for every critic in use; refresh after 1-5 updates instead of 10; independent audits; return to the last reliable model; no cap.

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

- The main risk is evasion, as in Exp44: the heads lower the estimate of the critics in use while new critics and probes still find shape. The stale loss and the audits measure this directly.
- Reliable critics are necessary but not sufficient: the critics can stay reliable while shape remains readable by the MLP. That outcome would count against CLUB itself, not against the critic training.
- Encoder shape in D should stay high, because L_R needs it for r1 and r2.
- One seed: any result is a pilot result.
