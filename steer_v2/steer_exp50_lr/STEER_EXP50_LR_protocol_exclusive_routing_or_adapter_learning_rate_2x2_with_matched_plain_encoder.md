# STEER_EXP50_LR: exclusive routing or the x10 adapter learning rate? 2x2 with a matched plain encoder

Trifeature V2, from scratch, acquisition only (no removal). Written before any result. Background: `STEER_EXP50_ACQ_protocol_*.md` (section 8), `STEER_EXP50_NR_protocol_*.md`.

## 1. Runs

| model | exclusive routing | adapter learning rate | equals |
|---|---|---|---|
| A10 | yes | x10 (3e-3) | steer_exp50 A |
| N10 | no | x10 | steer_exp50 AN |
| A1 | yes | x1 (3e-4) | new |
| N1 | no | x1 | new |
| P | plain encoders, no adapters, no preferences | - | new; same base and head weights as the others |

- **Same in all:** 256-d encoders, 128-d heads, acquisition losses, data order, augmentations, AdamW (3e-4, weight decay 1e-4), 200-epoch cosine schedule, conditional-negative and mining schedules. The four conditioned models share the 15 preferences per update. Both encoders and all four heads are trained together.
- P has one objective per update, (L_R + L_U1 + L_U2) / 3. This is the total weight each objective has in the conditioned models.
- **There is no gradient clipping in any run**, as in all earlier ones. None is added; gradient norms are reported.
- A10 and N10 are trained again: the old A kept no early weights or optimiser state, and AN does not save all that is needed. Running AN or CN jobs are not touched.

**Why P is needed.** Exp48 F and Exp50 differ at the start in the M2 encoder and in all four heads, although the seed is the same.

## 2. Stages

1. Seed 42, five models, to epoch 30. This is the last epoch before conditional negatives start. The schedule is not compressed. The whole state is kept (weights, optimiser, scheduler, random states).
2. Seeds 43 and 44, the same, to epoch 30.
3. Selected models, seed 42, from epoch 30 to 200.

## 3. Checks (all passed locally; repeated at the start of each job)

- Seeds 42, 43, 44: all 40 base and head tensors are equal in the five models, all 48 adapter tensors in the four conditioned ones. The outputs of P and of the conditioned encoders are identical at the start, at C, R, U1 and U2.
- Each objective updates exactly the intended parameters. In the first update, base and heads move identically in the four conditioned models, and adapters move 10 times less with x1. The gradient of P equals theirs (relative difference 1e-3).
- The logged update norms equal the real parameter changes.
- On the same machine, A10 gives the logged losses of the existing steer_exp50 trainer over the first 30 updates (within 1e-4). Between machines, losses differ by up to about 2 % from update 10 on.
- Stopping after epoch 1 and continuing gives the same weights, optimiser state and random state as not stopping (bitwise).

## 4. Measurements

**During training:** gradient norm, real AdamW update and relative update per layer and family (base, R adapters, U adapters, heads) at the first 20 updates and every 10; relative change of the effective weights (base + scaled adapters at C). Every 50 updates, on fixed augmented training pairs: the three standard losses at C, R, U1, U2 before and after the update. Quick probes on 200 validation pairs at epochs 1, 5, 10, 15, 20, 25, 30.

**On the snapshots of epochs 0, 1, 5, 10, 20, 30** (both encoders; C and the three vertices):
- per layer: activation norm and maximum, base weight, scaled adapter weight (with preference coefficients), ratio, combined weight; largest ratio over the 15 annealed preferences of that epoch; output norm before normalisation; finite values;
- effective rank, mean pairwise cosine, share of variance explained by each factor;
- losses, positive and negative similarities;
- shape shortcut: loss against the level reached by shape alone, and how often the positive beats every negative of the same shape;
- gradients over the 15 preferences: share kept after summing, lowest cosine, cosine of L_R with L_U;
- probes: shape and the modality's own factor in h1, h2, r1, r2, u1, u2.

Labels are used for evaluation only.

**Probe.** The previous 72.8 % and 59 % for Exp48 F come from the same weights and images: a logistic probe gives 72.9 and a ridge probe 59.0 (Exp50 A: 43.3 and 39.3). Here all reported accuracies use the logistic and MLP probes of eval50 (2,400 training pairs, chosen on 200 validation pairs, held-out 3,000 and test 200). Ridge is used only for the live display.

## 5. Reading at epoch 30

Effects on held-out accuracy: removing routing = mean of (N10 - A10) and (N1 - A1); lower rate = mean of (A1 - A10) and (N1 - N10); interaction = (N1 - A1) - (N10 - A10).

- **Texture recovers with a factor:** main effect on h2 texture at least +10 points at C and at U2, logistic and MLP. With seed 42 alone and no negative simple effect this is an *indication*. It is *established for early acquisition* only if the mean over three seeds is at least +10 and every seed is positive.
- **Interaction:** at least 10 points in the same direction in all four readings.
- **Growth prevented:** output norms before normalisation at most 10 times those of P, for both encoders at C and the vertices. First abnormal growth = first epoch and layer above 10 times P.
- **Speed:** epoch at which L_U2 on the fixed pairs is at least 0.5 below the shape-only level (2.84) in two consecutive measurements.
- **Starting weights:** P reproduces Exp48 F if its h2 texture is within 5 points of 52.0/49.9 (Exp48 F at epoch 30).
- **Conditioning:** own vertex minus C, and minus R, for deformation and texture. Reported, not judged at epoch 30.

**Continue to 200 epochs** if texture in h2 is at least 10 points above A10 at C and U2 (both probes), deformation in h1 at most 5 lower, shape in r1 and r2 at most 3 lower, and all values finite. P continues as reference. If no conditioned model qualifies, stop and review before spending more.

**Limits.**
- Epoch 30 measures speed as much as final quality. In Exp29, routed models left the shape shortcut around epochs 25-38 and unrouted ones around 13-25, so a slow model may still recover.
- The design can show that the *learning rate* matters. It cannot show that *output growth* is the cause: a lower rate also slows the adapters.
- P against the conditioned models changes adapters and multi-preference training together.
- A success at epoch 30 is not evidence of steering.

## 6. Next

The selected model will be tested with the existing continuous Gaussian-polynomial removal, target ratio 0.5. Progressive STEER is on hold.
