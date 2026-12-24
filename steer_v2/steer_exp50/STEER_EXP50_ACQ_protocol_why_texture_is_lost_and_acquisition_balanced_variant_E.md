# STEER_EXP50 ACQ: why texture is lost, and the acquisition-balanced variant E

Trifeature V2, seed 42 unless stated. Accuracies are held-out (3,000 pairs), linear/MLP, chance 10 % for texture and deformation. Written before any run of E. h = encoder, u = unique head, C = centroid preference.

**Status, 2026-12-24 (later): E is on hold, not launched (user decision). The next runs are AN and CN, see `STEER_EXP50_NR_protocol_*.md`. Correction: Exp50 A kept no snapshots, only final weights.**

## 1. Findings from existing results

**1.1 The loss is large and is already in the encoder.** Texture in h2 at the centroid: Exp48 F 72.8/69.9; Exp50 A (no removal) 42.2/40.5; Exp50 C 43.3/38.9 (own vertex 49.4/45.5). A has no removal, so removal is not the main cause.

**1.2 Time course** (live probes, 200 validation pairs, about 3 points of standard error; Exp50 C and the control of steer_exp50_heads):

| question | answer |
|---|---|
| starts poorly? | **Yes.** At epoch 30, h2 texture is 24/22 (heads control) against 52.0/49.9 in Exp48 (final evaluation of its stage A). |
| deteriorates when conditional negatives (epochs 30-40) or removal (from 40) start? | **No.** It keeps rising through both: C 28/33 at epoch 40, 34/36 at 52. |
| plateaus early? | **Yes**, from about epoch 100. |
| still improving at the end? | **Barely.** Mean of both probes, epochs 100-150 to 150-200: h2 +0.5 (C) and +1.3 (own vertex); u2 +0.5 and +1.6. |

Deformation shows no such loss in u1 (C 61/74 at the end) but h1 is lower for a linear probe (44/70; final evaluation 51.5/69.1, Exp48 F 74.0/82.9).

**1.3 The unique gradients are not too small.** Norms on the shared encoder, not weighted:

| model, moment | M1: L_R / L_U1 | eta_1 | M2: L_R / L_U2 | eta_2 | cosine M1, M2 |
|---|---|---|---|---|---|
| Exp48 F, epoch 30 (measured here) | 3.80 / 4.66 | 0.82 | 2.22 / 5.09 | 0.44 | +0.09, +0.08 |
| Exp48 F, epoch 200 (measured here) | 2.29 / 8.42 | 0.27 | 1.69 / 2.06 | 0.82 | +0.01, -0.01 |

- In Exp50 C the logs (base plus adapters, so not strictly the same quantity; from epoch 40 only) give the same order: near the own vertex L_U1 3.8-5.3 and L_U2 1.4-2.9, against 0.7-1.9 for L_R at its vertex.
- The preference weights sum to 1/3 for each objective in every update, so L_R, L_U1 and L_U2 have equal total weight, as in Exp48. AdamW removes the common scale, and there is no gradient clipping.
- Cosines between L_R and L_U on the base are between -0.02 and +0.15 in Exp50 C and D: **no conflict**.
- **Not available from the logs:** base-only norms at the centroid for Exp50 A and C, and anything before epoch 40. `acq50.py` measures these on snapshots (section 2).

**1.4 What does separate good from poor texture: exclusive routing.** Exp29 ablations (512/256, same data and number of updates, selected checkpoints, full-supervision linear probe at the centroid):

| model | h2 texture, seeds 42 / 43 / 44 | L_U2 validation, epoch 40, 200 |
|---|---|---|
| fixed encoder, no adapters, no routing | 70.9 / 68.4 / 71.8 | 0.47, 0.22 |
| conditioned, uniform weights, no routing | 72.6 / 59.8 / 71.4 | 1.11, 0.20 |
| conditioned, preference weights, no routing | 67.4 / 59.2 / 69.3 | 1.34, 0.36 |
| conditioned, uniform weights, routing | 62.1 / 55.1 / 56.3 | 2.17, 0.51 |
| conditioned, preference weights, routing (STEER V2 D) | 56.7 / 59.6 / 70.5 | 2.80, 1.76 |
| adapters with routing, **trained at the centroid only** | **14.3 / 17.4 / 13.9** | 3.07, 2.45 |

(The losses of conditioned models are averaged over preferences, including those where L_U2 has weight zero, so compare them with care.)

The last row has one preference and equal weights, so neither varying preferences nor weak weighting can explain its failure. Compared with the first row it adds the adapters and exclusive routing (the common scale of the loss also differs, which AdamW nearly cancels). With uniform weights, adding routing costs about 10 points (67.9 to 57.8); with preference weights about 3 (65.3 to 62.3), inside the seed spread.

**Proposed mechanism (hypothesis, not tested):** when L_R can use its own adapters, at ten times the learning rate, it fills h2 with shape early. L_U2 then solves its task from shape for a long time and learns texture late. This fits the slow start and the L_U2 plateau near 3 during the first 30 epochs.

**Limits.** Exp29 used CLUB and 512/256; Exp50 has neither. The remaining gap between D (56.7) and Exp50 A (42.2) at seed 42 is not explained. A smaller encoder alone does not explain it: the fixed 256/128 encoder reaches 72.1.

## 2. Is insufficient optimisation pressure the cause?

**Not according to this evidence.** The requested rule gives eta below 1 at both measured moments in both modalities. It would therefore *reduce* the weight of the unique objectives. In a 10-epoch technical test of E, eta_2 fell to its lower limit of 0.25.

**Check before launching E** (local GPU, no training): `acq50.py` on 8 snapshots of Exp50 C (epochs 10-200) and the final weights of A gives probes in h and u, base-only norms at the centroid, cosines, and the weighted gradients received over the 15 preferences.
- eta_2 of C at least 1.5 in at least 5 of 8 snapshots: insufficient pressure is supported; launch E.
- eta_2 of C below 1 in at least 5 of 8: E reduces texture pressure; launching it is not recommended.
- otherwise: undecided; E is a fair test.

## 3. Variant E = Exp50 C with one change

L = lambda_R L_R + lambda_U1 eta_1 L_U1 + lambda_U2 eta_2 L_U2, with each L complete (acquisition + removal).
- eta_i = median |grad L_R| / (median |grad L_Ui| + 1e-8), acquisition terms only, on the base of encoder i without adapters, at the centroid, from training batches, without labels. Detached; the same value at all preferences.
- Safeguards: eta = 1 for the first 20 updates; measured every 5 updates; median of the last 10 measurements; updated every 50 updates; at most a factor 2 per change; always within [1/4, 4].
- Everything else is C: conditioning, kernel, removal balancing, PaLoRA, exclusive routing, joint training, architecture, losses, data order, 3,600 updates.
- AdamW nearly cancels eta for parameters that only one objective trains (unique adapters and unique heads). E therefore acts mainly on the shared base of the encoders.
- Checked numerically: eta = 1 gives C exactly; the gradient equals the objective written by hand; removal / acquisition is unchanged in every head and at every preference; the measurement changes no gradient.

**Prediction:** eta stays below 1 and texture does not recover.

## 4. Comparison with C (same seed, evaluation and probes)

Success needs all of:
1. texture recovered: h2 at least +10 points at C and at U2, both probes; u2 above C, both probes, at both points;
2. deformation kept: h1 and u1 no more than 3 points lower at C and U1, both probes;
3. shape kept in r1 and r2: no more than 3 points lower at C and R, both probes;
4. encoder steering maintained: own-vertex gain at most 3 points lower and span at least 80 % of C, for both factors;
5. no head dirtier: strongest unwanted MLP reading less than 10 points above C.

Reported in all cases, held-out and test, linear and MLP: wanted and unwanted information in the four heads (including shape in u1 and u2, also in PCA coordinates), gains per preference, eta and gradient norms over training. One seed: a success would need seeds 43 and 44.

## 5. Longer training: not prepared

The condition was a substantial improvement at the end of training. Texture gains 0.5-1.6 points over the last 50 epochs against a gap of 25-30, so it is not met.

## 6. Alternative suggested by the diagnosis (not built; it changes a component that was to be preserved)

Exp50 C without exclusive routing, everything else equal. Known risk: routing was introduced to protect the shared representation and to obtain selective steering (Exp27, Exp29).
