# EXP48 extension: mining with conditional negatives gives strong deformation and less shape in u1; 128-d heads mostly restore linear readability

2026-12-23. Trifeature V2, seed 42, both configurations complete, verification and Stage A gate passed. [Protocol](EXP48EXT_protocol_128d_heads_and_U1_mining_with_conditional_negatives.md), [Exp48 report](EXP48_report_conditional_negatives_hide_shape_from_linear_probes_texture_acquired_deformation_not.md). Accuracy in %, held-out 3,000 [test 200]. **Linear probe = primary, MLP = secondary diagnostic.** Chance: shape 6.7, deformation and texture 10.

## Verdict

- **E (128-d heads, no mining):** recovers deformation in u1 on both probes (+7.1 / +6.5). Texture in u2 rises only for the linear probe (+10.0 / +0.4). About 20 points of linear shape come back in both unique heads.
- **F (E + U1 mining):** deformation in u1 reaches 80.7 / 83.7, within 3 points of the best existing model. Its u1 also holds less shape than the mined reference models on **both** probes (70 / 80 against about 94 / 93).
- **Neither passes every prespecified rule.** F misses "ready for the CLUB test" on linear texture (55.0 against a required 59.1), and both miss a leakage cap.
- **F is the best starting point so far for a CLUB test on U1.** It relies on dataset-specific mining, so it supports a mechanism test, not a general claim.

## 1. Unique heads

D = 256/64, E = 256/128, F = E + mining.

| | probe | D | E | F | `exp29_off_unifull_C` (3 seeds) |
|---|---|---|---|---|---|
| **deformation in u1 (wanted)** | linear | 38.5 [35.0] | 45.6 [49.5] | **80.7 [83.0]** | 83.2 [84.3] |
| | MLP | 58.7 [62.0] | 65.2 [66.5] | **83.7 [88.0]** | 85.2 |
| **texture in u2 (wanted)** | linear | 47.7 [49.5] | 57.7 [59.5] | 55.0 [56.0] | 62.0 [61.3] |
| | MLP | 64.7 [66.0] | 65.1 [64.5] | 65.8 [66.0] | 61.4 |
| shape in u1 (unwanted) | linear | 44.2 [40.0] | 63.3 [65.0] | 70.1 [69.0] | 93.8 [93.2] |
| | MLP | 89.1 [87.0] | 90.3 [90.5] | **79.8 [78.0]** | 93.4 |
| shape in u2 (unwanted) | linear | 64.8 [62.0] | 85.4 [86.0] | 84.8 [88.5] | 99.8 [99.7] |
| | MLP | 92.5 [92.0] | 93.7 [94.0] | 94.7 [92.0] | 99.4 |

## 2. Shared heads

| | probe | D | E | F |
|---|---|---|---|---|
| shape in r1 (wanted) | linear | 98.2 [98.0] | 98.6 [97.5] | 98.1 [97.0] |
| | MLP | 98.0 [97.0] | 98.3 [97.0] | 97.7 [96.5] |
| shape in r2 (wanted) | linear | 100 [100] | 100 [100] | 100 [100] |
| | MLP | 99.9 [100] | 100 [100] | 100 [100] |
| deformation in r1 (unwanted) | linear | 39.9 [44.5] | 49.1 [50.5] | 67.8 [68.5] |
| | MLP | 52.9 [53.5] | 60.7 [61.0] | 78.0 [82.5] |
| texture in r2 (unwanted) | linear | 57.1 [51.5] | 63.2 [59.5] | 61.5 [56.0] |
| | MLP | 59.8 [54.0] | 60.9 [58.5] | 62.0 [61.5] |

The shared heads keep all of the shape, but they also carry a lot of unique information. In F, r1 gains deformation along with the encoder.

### Cross-modality check: does a shared head carry the *other* modality's unique factor?

Probes refitted on the finished checkpoints (`cross48.py`, no training). Held-out 3,000 [test 200], chance 10.

| | probe | A | B | C | D | E | F | `exp29_off_unifull_C` (seed 42) |
|---|---|---|---|---|---|---|---|---|
| texture in r1 (deformation modality) | linear | 11.2 [9.0] | 11.0 [8.5] | 10.2 [13.5] | 10.2 [12.5] | 9.6 [8.0] | 10.8 [12.0] | 10.6 [11.5] |
| | MLP | 10.5 [12.5] | 10.7 [10.0] | 10.7 [9.0] | 10.2 [10.5] | 10.0 [9.0] | 10.0 [10.5] | 10.0 [11.0] |
| deformation in r2 (texture modality) | linear | 11.0 [11.5] | 10.5 [10.0] | 10.6 [9.0] | 9.7 [13.0] | 10.5 [9.0] | 10.5 [6.0] | 10.4 [12.5] |
| | MLP | 11.0 [10.0] | 9.7 [9.0] | 10.5 [11.5] | 10.6 [11.5] | 9.6 [11.5] | 9.5 [10.5] | 10.4 [14.5] |

**All values are at chance, for both probes and both test sets.** The encoders h1 and h2 are at chance too (held-out 8.8-11.0). The same probe code reproduces the saved same-modality values exactly (24 of 24), so the null is not a probe failure.

This is expected by construction: modality 1 contains no texture, modality 2 no deformation, and the two factors are independent. It is a sanity check, not evidence of disentanglement. The leakage in r1 and r2 is entirely **within** a modality: r1 keeps deformation (F: 67.8 / 78.0) and r2 keeps texture (F: 61.5 / 62.0).

## 3. Encoders, and what is lost in the heads

| | probe | D | E | F |
|---|---|---|---|---|
| deformation in h1 | linear | 50.4 [52.0] | 51.9 [52.5] | 74.0 [76.5] |
| | MLP | 70.0 [73.0] | 67.5 [66.0] | 82.9 [86.5] |
| texture in h2 | linear | 72.8 [73.5] | 72.1 [69.0] | 72.8 [70.5] |
| | MLP | 69.7 [67.0] | 70.6 [68.0] | 69.9 [68.5] |
| shape in h1 | linear | 97.2 [98.0] | 97.5 [98.0] | 97.0 [97.0] |
| | MLP | 97.4 [97.5] | 96.6 [96.5] | 97.0 [97.0] |
| shape in h2 | linear | 100 [100] | 100 [100] | 100 [100] |
| | MLP | 100 [100] | 99.8 [99.5] | 99.9 [100] |
| **deformation, u1 minus h1** | linear / MLP | -11.9 / -11.3 | -6.3 / -2.3 | **+6.7 / +0.8** |
| **texture, u2 minus h2** | linear / MLP | -25.1 / -5.1 | -14.4 / -5.5 | -17.7 / -4.1 |

- **Deformation was missing in the encoder, and mining puts it there** (h1 +22.1 / +15.4). With mining, the head no longer loses any.
- **The texture gap is mainly one of linear readability.** The MLP gap stays near 5 points in all three models. Larger heads narrow the linear gap but do not close it.
- **Shape in the encoders does not change.** All shape reduction happens in the heads.

## 4. Prespecified rules

An effect needs both probes to agree in sign and reach 3 points on held-out.

| rule | E | F |
|---|---|---|
| deformation in u1 recovered (E - D; F - E) | yes: +7.1 / +6.5 | yes: +35.1 / +18.5 |
| texture in u2 recovered over D | no: +10.0 / +0.4 | no: +7.3 / +1.1 |
| shape in u1 at most 67.6 (linear) | yes: 63.3 | **no**: 70.1 |
| shape in u2 at most 82.2 (linear) | **no**: 85.4 | **no**: 84.8 |
| shape kept in r1 and r2; no collapse | yes | yes |
| deformation within 3 of the best (at least 80.4) | no: 45.6 | yes: 80.7 |
| texture within 3 of the best (at least 59.1) | no: 57.7 | **no**: 55.0 |

## 5. Was shape removed?

**In u2: no evidence of it.** The MLP reads 93-95 %, and D's low linear value was mostly reduced readability.

**In u1 of F: partly.** The MLP falls to 79.8, the lowest of all Exp48 models (E: 90.3) and about 13 points below the mined references. Two cautions:

- Against E, the linear value rises (+6.7) while the MLP falls (-10.5), so F - E is **not** an effect by the rule.
- The fresh critic barely moves between E and F (u1 with r2: AUC 0.882 and 0.878; D: 0.830). Clear dependence remains.

A plausible mechanism, not tested separately: a mined partner almost always has a different shape, so matching it discourages shape in u1, while conditional negatives reduce the reward for shape on the other side. In earlier runs mining alone left about 93 % shape in u1. That comparison is not controlled: those models also differ in encoder and head size, CLUB, and training schedule.

## 6. Training checks

- Effective negatives stayed at 122-130 of 254 (target 127) in the logged samples, and near 49 % over all candidates in F.
- Similarity between u1 and its mined partner rose from about 0 to 0.62, while the shared heads of the pair stayed dissimilar (about -0.05).
- F's encoder 1 receives a U1 gradient about four times that of E at the end (8.2 against 2.1). F - E therefore includes a stronger U1 objective and extra negatives, as stated in the protocol.

## 7. Consequences for the three-step programme

1. **Step 1, informative heads: met for shape and deformation, nearly for texture.** Texture in u2 beats the references for the MLP and is 4 points short of the threshold for the linear probe. Without mining (E), deformation is still far too low.
2. **Step 2, CLUB: F is the recommended start.** The targets would be the remaining shape in u1 (70 / 80) and u2 (85 / 95), judged on both refitted probes and a fresh critic.
3. **Step 3, steering in the encoder: nothing here addresses it.** Both encoders keep all their shape.
4. **Unique information in r1 and r2 is untouched** by a CLUB applied to the unique heads only.

One seed: all effects are pilot results. F should be repeated with seeds 43 and 44 before any claim. Exp49 and Exp50 are not built and await the review.
