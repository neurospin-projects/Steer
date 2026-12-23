# EXP49: CLUB removes most of the shape from u2 and keeps texture, but fails on u1; the run with trained encoders stopped after 3 updates

2026-12-23. Trifeature V2, seed 42, pilot, start = Exp48 F. [Protocol](EXP49_protocol_two_critic_crossmodal_CLUB_stage_B_from_Exp48_F.md), full numbers in `EXP49_tables.md`. Accuracy in %, held-out 3,000 [test 200]. **Linear probe = primary, MLP = secondary.** Chance: shape 6.7, deformation and texture 10.

## Verdict

- **u2, frozen encoders (B): SUCCESS on every prespecified criterion.** Shape falls from 84.8 / 94.7 to 35.5 / 40.4 on both probes, the fresh-critic AUC from 0.880 to 0.622, and texture is kept.
- **u1, frozen encoders (B): no removal.** Linear shape rises from 70.1 to 80.5; the MLP stays near 80. Deformation is kept.
- **Trained encoders (D): not tested.** The run stopped after 3 updates, because the u1 critics failed the agreement test by a very small margin (cosine 0.697 for 0.70).
- **The critic procedure held for 165 updates in B,** against 30 in Exp44, but needed frequent repair.

## 1. Runs

| | encoders, shared heads | CLUB | updates | outcome |
|---|---|---|---|---|
| A | frozen | no | 300 | completed |
| B | frozen | yes | 165 | u2 critics unreliable at 166 (cosine 0.696 / 0.629), not recovered in 3 attempts; model of 165 restored |
| C | trained | no | 300 | completed |
| D | trained | yes | 3 | u1 critics unreliable at 4 (cosine 0.697 / 0.744), not recovered in 3 attempts; model of 3 restored |

The thresholds were not relaxed.

## 2. Unique heads (linear / MLP)

| | F (before) | A at 165 (control) | B at 165 |
|---|---|---|---|
| shape in u1 (unwanted) | 70.1 / 79.8 [69.0 / 78.0] | 72.6 / 80.1 [68.5 / 81.0] | 80.5 / 81.8 [77.5 / 80.0] |
| deformation in u1 (wanted) | 80.7 / 83.7 [83.0 / 88.0] | 80.5 / 83.6 [83.0 / 88.5] | 79.7 / 83.4 [79.5 / 87.0] |
| shape in u2 (unwanted) | 84.8 / 94.7 [88.5 / 92.0] | 83.4 / 92.8 [86.5 / 93.0] | **35.5 / 40.4** [33.5 / 32.5] |
| texture in u2 (wanted) | 55.0 / 65.8 [56.0 / 66.0] | 60.8 / 65.8 [64.0 / 63.5] | **68.2 / 66.6** [67.5 / 68.0] |
| fresh-critic AUC, u1 and r2 | 0.878 | 0.879 | 0.812 |
| fresh-critic AUC, u2 and r1 | 0.880 | 0.886 | **0.622** |

- Texture becomes easier to read linearly (+7.4 over the control). The MLP does not change (+0.8), so u2 did not gain texture information; shape no longer hides it.
- Shape in u2 is **reduced, not eliminated**: 35-40 % is still well above chance.
- Shared heads and encoders are identical to F in A and B, as designed: shape in r1 98.1, in r2 100.
- No collapse by the rule. The effective rank of u2 falls from 103 to 81, and the mean cosine of u1 rises from 0.11 to 0.60.

**The removal in u2 is progressive and seen by independent measures:**

| B, update | 0 | 50 | 100 | 165 |
|---|---|---|---|---|
| shape in u2 | 84.8 / 94.7 | 64.4 / 83.5 | 64.2 / 68.9 | 35.5 / 40.4 |
| texture in u2 | 55.0 / 65.8 | 68.1 / 67.9 | 66.7 / 68.0 | 68.2 / 66.6 |
| AUC, u2 and r1 | 0.880 | 0.740 | 0.752 | 0.622 |
| shape in u1 | 70.1 / 79.8 | 75.9 / 82.1 | 82.2 / 84.7 | 80.5 / 81.8 |

## 3. Why u1 fails

Critics newly fitted from scratch during the run give the clearest picture:

| B, new critics on training views | start | middle | end |
|---|---|---|---|
| u2 and r1: CLUB, AUC | 5.40, 0.909 | 3.77, 0.789 (100) | 1.76, 0.651 (166) |
| u1 and r2: CLUB, AUC | 6.74, 0.852 | 7.00, 0.907 (100) | 7.51, 0.884 (150) |

- In u2 the dependence falls. In u1 it does not fall, even though the critics in use passed the checks. **Reliable critics were not sufficient.**
- The u1 critics in use went stale more often: 66 of 153 refreshes lost more than 0.1 nats, against 35 for u2. Together with the unchanged shape, this is the evasion pattern of Exp44.
- CLUB was not weaker on u1: its gradient was 1.5-2.1 times the contrastive one, about as for u2.
- The two gradients oppose each other in both heads. In u1 the conflict grows (cosine -0.31 to -0.43) and the contrastive loss rises.

**Possible cause, not tested:** the handcrafted U1 partners almost never share the anchor's shape, but the partner's shape is predictable from it (NMI 0.39). Bringing such pairs together may reward keeping shape structure in u1. u2 has no mining. Deformation also interacts more with shape in the encoder than texture does (Exp48 diagnostics: 0.27 against 0.05).

## 4. Critic reliability

| B | u1 critics | u2 critics |
|---|---|---|
| refreshes after a representation step | 153 | 153 |
| failed checks, all followed by a refit from scratch | 13 | 17 |
| audits passed by the critics in use | 1 of 6 | 2 of 6 |
| lowest audit cosine | 0.26 | 0.44 |

- The representation took one update between refreshes in 140 of 153 cases. Longer blocks were almost never stable.
- **The audits were necessary:** warm critics often agreed with each other and still disagreed with an independent one.
- In the controls every scratch pair passed (cosine 0.74-0.86). u1 critics therefore start close to the 0.70 limit, which explains how D could fail by 0.003.
- Recovery accepts the first of up to three new pairs that passes. This favours lucky pairs slightly; the counts are reported for this reason.
- Because one failing direction stops the whole run, D's u2 was stopped by u1. After 3 updates its shape was already lower (73.4 / 86.8), which is too early to interpret.

## 5. Answers

| question | answer |
|---|---|
| Can CLUB remove shape from a unique head without losing the unique factor? | **Yes for u2,** in one seed, partially (down to 35-40 %) |
| Does it work for u1? | No |
| Heads or encoders? | In B, only the heads can change, so removal in the head alone is possible. The encoder question is open, because D did not run |
| Were critics reliable throughout? | Yes at every update actually applied, by the prespecified tests, with 30 failed checks repaired |

## 6. Next (nothing built or launched)

The protocol allows a longer run when one head passes with reliable critics: u2 does.

1. **Handle the two directions separately,** so that a failure in one no longer stops the other. Then repeat B and D. This is what D needs to answer the encoder question.
2. **Find the cause in u1:** the same CLUB run with the mined-partner term switched off during stage B. If shape then falls, the partners are what holds it.
3. Seeds 43 and 44 before any claim. They need F checkpoints for these seeds.
4. Steering (Exp50) stays on hold: u1 is not ready.
