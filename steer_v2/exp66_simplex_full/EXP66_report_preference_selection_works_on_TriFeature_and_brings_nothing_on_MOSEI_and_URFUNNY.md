# EXP66: choosing a preference per task works on TriFeature and brings nothing on MOSEI and UR-FUNNY

2026-12-25, Stage 3, existing Exp56 and Exp58 models, seeds 42, 43, 44, no training. It completes EXP60 with the TriFeature control, all strategies, spans measured on a left-out seed, region stability and transfer between tasks. Same rules as EXP60; the V1 function `consensus_pick.py` is unchanged. New spans use the preference chosen on the other seeds, so nothing here is selected on test except the columns "raw" and "oracle". The Exp60 test scores were already known: this is a reanalysis.

## Four claims, one verdict each

| Claim | TriFeature | UR-FUNNY | MOSEI |
|---|---|---|---|
| 1. The preference changes performance reproducibly (54E, signed span on the left-out seed, all labels / 5-10 %) | **yes**: +26.2 / +33.2 | no: +0.5 / -0.1 | **yes, small**: +1.8 / +1.5 (positive in 3 seeds) |
| the same for A1 (no penalty) | +2.9 / +3.3 | -0.3 / +0.2 | +0.4 / +0.1 |
| 2. The best preference beats the centroid | **yes**: +2.3 / +5.7 | no: +0.3 / -0.2 | **no**: -0.2 / -0.2 |
| 3. Tasks want different preferences (own minus another task's) | **yes**: +5.1 (+2.9, +4.0, +8.3) | one task | **no**: +0.1 (-0.5, +0.5, +0.4) |
| 4. The choice is stable between seeds | **yes** (rank correlation +0.84 to +0.97) | no (+0.06) | only happiness (+0.59, U1); the others -0.19 to +0.36 |

Claim 2 uses the consensus of the two other seeds. On the 200-image TriFeature test split: span +24.6 / +32.6, gain +2.2 / +5.4, own minus other +4.4, so the same verdicts.

## Main table, 54E, all labels, balanced accuracy

| Task | R | U1 | U2 | Centroid | Selected preference | Selected, test | Reproducible span | Gain over centroid | Gain over P |
|---|---|---|---|---|---|---|---|---|---|
| TriFeature shape | 100.0 | 99.7 | 98.0 | 100.0 | (0.25, 0.25, 0.50) | 99.9 | +1.9 | -0.1 | -0.1 |
| TriFeature deformation | 46.1 | 80.1 | 55.2 | 77.9 | U1 | 80.1 | +32.9 | +2.2 | +0.0 |
| TriFeature texture | 29.0 | 58.3 | 73.2 | 68.8 | (0.00, 0.25, 0.75) | 73.7 | +43.9 | +4.9 | +4.4 |
| UR-FUNNY humor | 62.7 | 63.3 | 63.3 | 63.0 | (0.00, 0.25, 0.75) | 63.2 | +0.5 | +0.2 | +0.0 |
| MOSEI sentiment | 69.9 | 70.4 | 67.4 | 70.4 | centroid | 70.4 | +1.4 | +0.0 | -0.3 |
| MOSEI happy | 65.6 | 69.3 | 66.4 | 68.6 | U1 | 69.3 | +2.7 | +0.7 | +0.4 |
| MOSEI sad | 61.6 | 63.8 | 61.0 | 63.4 | U1 | 63.8 | +1.5 | +0.4 | -0.1 |
| MOSEI anger | 65.9 | 66.2 | 62.2 | 66.1 | centroid | 66.1 | +2.1 | +0.0 | +0.8 |
| MOSEI surprise | 62.7 | 63.4 | 62.0 | 63.7 | (0.25, 0.75, 0.00) | 63.2 | +0.3 | -0.5 | -0.5 |
| MOSEI disgust | 71.6 | 71.9 | 68.5 | 72.0 | (0.00, 0.75, 0.25) | 71.6 | +3.0 | -0.3 | -0.7 |
| MOSEI fear | 59.1 | 62.5 | 58.5 | 61.6 | (0.25, 0.25, 0.50) | 61.2 | +1.3 | -0.4 | +0.4 |

Selected preference and score: V1 consensus of the three seeds on validation. Reproducible span: left-out seed.

## Reading

- **The method and the selection rule work when the data contain what they need.** On TriFeature the same code finds the right region for each factor, on new seeds, and the gain is largest with few labels (texture +11.5, deformation +4.8 at 5-10 %).
- **On MOSEI the span is loss, not gain.** The left-out span of 1.8 points is made of 2.1 points lost at bad preferences and -0.4 at the best one. U2 is the bad corner on every task (figure 1).
- **Even the oracle is small:** choosing on test would give +0.7 on average over the centroid on MOSEI and +0.9 on UR-FUNNY. Better selection cannot turn this into a clear gain.
- **Happiness is the exception to watch.** U1 is chosen by the consensus in 54E and by the three seeds in A1; gain over the centroid +0.7 (54E) and +0.9 (A1, positive in the three seeds). It is also the task where vision adds most to text (EXP65).
- Intermediate preferences are chosen often, but they do not beat the vertices or the centroid on real data.

The earlier verdict of Exp54/56 on *selective* steering (0 of 4 vertices pass) concerns the information content of the encoder and is not changed by these downstream results.

Figures: `figures/fig1_simplex_own` (16 preferences), `fig2_span_own`, `fig3_transfer_own`, `fig4_gain_own`. Tables: `tables/`.
