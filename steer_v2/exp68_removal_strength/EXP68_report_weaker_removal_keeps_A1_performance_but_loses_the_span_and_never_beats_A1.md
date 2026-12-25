# EXP68: weaker removal keeps the performance of A1 but loses the span, and no strength beats A1

> **Added after EXP68B (results below unchanged):** these conclusions hold for the joined encoders. On the four heads 54E loses only 0.2 AP against A1 and keeps a wider span; the "loss of information" at U1 and U2 is partly a loss of linear accessibility. See `exp68b_representations`.

MM-IMDb, seeds 42, 43, 44, nine new trainings. Protocol frozen before training (`EXP68_PROTOCOL.md`). **Exploratory**: the Exp67 test results had already been seen. AP unless stated; preferences are chosen on two seeds and scored on the third.

## Answer to the final question

*Can a weaker preference-dependent removal penalty retain A1's competitive performance while providing Exp54E's preference-dependent diversity?*

**No.** The strength chosen on validation is 0.25. On test it keeps A1's performance within the tolerance (-0.5) but not the diversity: its span is 1.7 points with few labels (54E 4.6) and 0.7 with all labels (54E 2.0, A1 0.8). From 0.50 the span returns, together with the loss of performance.

**The formulation is the problem, not the strength.** The span grows because the bad preferences get worse, not because the good ones get better. No strength makes the best preferences better than those of A1.

## Results

**5 and 10 % of the labels (19 genres)**

| Removal strength | Centroid AP | Selected AP | Macro-F1 | Reproducible span | Stability | Gain over global preference | Gain over A1 |
|---|---|---|---|---|---|---|---|
| 0 (A1) | 55.6 | 56.2 | 54.2 | +1.1 (+1.2, +1.1, +1.0) | 0.61 | -0.04 (+0.04, -0.17, +0.02) | |
| 0.10 | 55.3 | 55.5 | 53.7 | +0.8 (+0.8, +1.0, +0.6) | 0.58 | -0.15 (-0.24, -0.09, -0.11) | -0.67 (-0.64, -0.61, -0.77) |
| **0.25 (chosen)** | 55.4 | 55.7 | 54.0 | +1.7 (+1.7, +1.8, +1.7) | 0.68 | -0.08 (-0.02, +0.12, -0.33) | -0.50 (-0.35, -0.42, -0.73) |
| 0.50 | 51.9 | 54.8 | 53.3 | +3.7 (+4.7, +3.1, +3.1) | 0.64 | -0.30 (-0.44, -0.30, -0.17) | -1.36 (-1.58, -1.12, -1.39) |
| 1 (54E) | 51.1 | 54.4 | 53.2 | +4.6 (+4.9, +4.5, +4.4) | 0.77 | +0.21 (+0.61, -0.20, +0.21) | -1.80 (-1.99, -1.76, -1.66) |

References (AP / macro-F1): P (plain, no steering) 55.4 / 53.6, SimCLR 55.2 / 53.8, CoMM 56.4 / 54.5, raw frozen CLIP 53.1 / 52.2.

**All labels (23 genres)**

| Removal strength | Centroid AP | Selected AP | Macro-F1 | Reproducible span | Stability | Gain over global preference | Gain over A1 |
|---|---|---|---|---|---|---|---|
| 0 (A1) | 61.4 | 61.7 | 59.1 | +0.8 (+0.8, +1.0, +0.7) | 0.61 | -0.13 (-0.02, -0.14, -0.23) | |
| 0.10 | 61.2 | 61.4 | 58.7 | +0.8 (+0.9, +0.8, +0.7) | 0.64 | -0.12 (-0.11, -0.06, -0.17) | -0.31 (-0.34, -0.31, -0.27) |
| **0.25 (chosen)** | 61.2 | 61.2 | 58.7 | +0.7 (+0.8, +0.7, +0.7) | 0.45 | -0.06 (-0.08, +0.03, -0.14) | -0.45 (-0.57, -0.35, -0.42) |
| 0.50 | 59.1 | 60.6 | 58.4 | +2.3 (+2.2, +1.9, +2.7) | 0.53 | -0.32 (-0.41, -0.19, -0.35) | -1.06 (-1.56, -0.80, -0.82) |
| 1 (54E) | 59.1 | 60.2 | 58.1 | +2.0 (+1.5, +2.3, +2.2) | 0.46 | -0.26 (-0.67, +0.20, -0.32) | -1.48 (-2.14, -1.08, -1.22) |

References: P 61.0 / 58.6, SimCLR 61.4 / 59.0, CoMM 61.7 / 59.2, raw frozen CLIP 59.9 / 58.1.

Budgets 5, 10 and 25 % separately, regional consensus: `tables/exp68.md`. The regional consensus is never better than V1.

**Released probe at the centroid** (weighted-F1 / macro-F1): 60.7 / 54.3 at 0, 60.7 / 53.8 at 0.10, 60.5 / 52.8 at 0.25, 57.7 / 48.7 at 0.50, 60.3 / 53.0 at 1.

## Choice of the strength (validation only)

| Strength | Centroid | Selected | Stability | Genre-specific effect | Candidate |
|---|---|---|---|---|---|
| 0 | 57.34 | 57.90 | 0.53 | 0.47 | yes |
| 0.10 | 57.03 | 57.54 | 0.54 | 0.58 | yes |
| **0.25** | 57.01 | 57.53 | 0.53 | 0.67 | yes |
| 0.50 | 54.15 | 56.78 | 0.57 | 1.12 | no, performance |
| 1 | 53.84 | 56.53 | 0.64 | 1.06 | no, performance |

The choice was committed before the test scores were read. A rule based on performance alone would have kept A1.

Frozen conditions on test for 0.25: performance passes at both budgets; span fails at both; one preference per genre against a common one fails at both.

## Where the span comes from (post hoc)

| Strength, 5-10 % | Best of the 16 preferences against A1's best | Worst against A1's worst | Preferences better than the same one of A1 | Genres above A1 in 3 seeds | Below in 3 seeds |
|---|---|---|---|---|---|
| 0.10 | -0.4 | -0.6 | 1 of 16 | 1 of 19 | 15 |
| 0.25 | -0.3 | -1.5 | 5 of 16 | 0 | 11 |
| 0.50 | -0.8 | -4.6 | 0 | 0 | 13 |
| 1 | -1.3 | -5.8 | 0 | 0 | 16 |

The best point is taken on test, so it is optimistic for every strength. AUROC says the same (-0.2 to -0.65 against A1).

## Does the penalty preserve the right information?

AP of one encoder alone, 5-10 % of the labels:

| Strength | Vision at R | Vision at U1 | Text at R | Text at U2 |
|---|---|---|---|---|
| 0 | 44.4 | 43.8 | 48.1 | 48.3 |
| 0.10 | 43.4 | 43.4 | 48.2 | 47.3 |
| 0.25 | 43.5 | 42.6 | 48.6 | 45.2 |
| 0.50 | 43.0 | 40.6 | 46.9 | 44.5 |
| 1 | 44.6 | 37.6 | 45.4 | 42.3 |

- **R:** the share of the variance explained by the other modality rises from 0.5 % to 13-15 %, as intended. The prediction of the genres does not improve.
- **U1 loses useful poster information**: -6.2 points at full strength.
- **U2 loses useful plot information**: -6.0 points, already -3.1 at 0.25.
- A likely reason: what predicts the genre in one modality is largely also visible in the other, so removing the shared part removes the genre. This was not tested directly.
- **Interior:** the centroid is stable up to 0.25, then falls by 3.7 to 4.5 points. It is never richer than A1.
- **Specialisation or loss?** Loss. No vertex becomes clearly better than in A1 for its own modality.

**Rank and variance.** At R the variance of the vision features falls from 0.92 to 0.11 at 0.10 and to below 0.01 from 0.25: the films are almost identical up to small deviations. Effective rank falls from 503 to 364, 265, 175 and 132, but the AP of vision at R moves by at most 1.4 points. The penalty mostly compresses; it does not make R more useful.

**Task alignment.** In A1 the test advantage of R over U2 follows the poster − plot advantage (rank correlation +0.74, few labels). At 0.10 and 0.25 this disappears on test (0.00 and -0.42) although it remains on the selection films (+0.39, +0.41). It returns at 0.50 (+0.69) and 1 (+0.67). A weak penalty therefore damages the alignment A1 already has.

## Limits

- **The strength is not a linear dose.** The penalty weight is recalibrated during training. At 0.50 the applied weight on vision ends at 6 to 13, as large as in 54E (7 to 9), and the gradient norm reaches 100 to 800. That is why 0.50 behaves like 54E and why the change is abrupt between 0.25 and 0.50. Values between them were not tested.
- Three seeds and one dataset. The gap between 0.25 and A1 with few labels (-0.50) is exactly at the tolerance.
- The variance decomposition of this report uses raw CLIP features as reference, the same for all models, not the learned reference of the penalty.

## Checks

- Strength 0 gives exactly A1 and strength 1 exactly 54E on a short run (weight difference 0).
- The nine runs are bit-identical to A1 at epoch 10, before the removal starts.
- No optimizer state had been kept in Exp67, so the runs were trained from scratch.
- 9 trainings (71-74 min), 9 evaluations (19-22 min), no failure.

## Consequence

- A1 is the best STEER variant on MM-IMDb: level with CoMM, above P, with a small but task-aligned preference effect.
- A confirmation with seeds 45-47 is not justified for 0.25: there is no gain to confirm.
- A stronger or weaker version of the same term is unlikely to help. A useful change would have to add information at the vertices rather than remove it.

![](figures/fig1_strength.png)
![](figures/fig2_landscapes.png)
