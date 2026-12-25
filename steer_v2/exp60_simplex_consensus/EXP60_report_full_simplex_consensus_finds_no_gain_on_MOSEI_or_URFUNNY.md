# EXP60 report: the full simplex and the V1 consensus give no gain on MOSEI or UR-FUNNY

Existing Exp58 models, seeds 42, 43, 44, no training. 16 preferences, STEER V1 consensus rule unchanged. Balanced accuracy on the official test split. [Protocol](EXP60_PROTOCOL.md).

**Answer:** 54E is level with plain SSL, not better. It has a real span on MOSEI, but mostly downwards. Consensus preferences are rarely stable, a preference per task is not better than one for all, and intermediate preferences bring nothing over the vertices.

## The five criteria for 54E

100 % labels: preference chosen on the validation split. Strict: chosen inside the 5 and 10 % of labelled rows.

| criterion | UR-FUNNY | MOSEI, mean of 7 tasks |
|---|---|---|
| 1. performance, 100 %: 54E consensus, P, best baseline | 63.2, 63.2, 63.4 (FactorCL) | 66.5, 66.5, 67.0 (SimCLR) |
| 1. performance, strict | 60.4, 60.8, 61.1 (SimCLR) | 61.7, 62.0, 63.0 (SimCLR) |
| 2. reproducible span, both encoders joined | +0.8 | **+2.9** (+0.7 above the centroid, 2.1 below) |
| 3. consensus accepted by the three seeds | no (2 of 3) | 1 task of 7 |
| 3. same consensus when one seed is left out | no | 0 tasks of 7 |
| 4. task consensus - global preference | one task only | -0.3 (100 %), 0.0 (strict) |
| 4. own consensus - consensus of another task | one task only | -0.1 (100 %), +0.3 (strict) |
| 5. interpolation: 16 points - vertices | -0.1 (100 %), +0.4 (strict) | -0.3 (100 %), +0.1 (strict) |
| consensus - centroid | +0.2, -0.1 | 0.0, 0.0 |

No mean gain passes the rule (at least 1 point, interval above 0, positive in three seeds). At task level, 54E passes against P only on sadness, strict budget (+1.7), and it already has that gain at the centroid. It is 1.5 to 1.7 points below P on happiness and surprise.

## Details that matter

- **Happiness is the one task with a stable region.** The three seeds of A1 choose the U1 (vision) vertex and the consensus does not change without any seed: +0.9 over the centroid (+0.4 to +1.5). With 54E the three seeds choose U1 or a direct neighbour, +0.7 (-0.1 to +1.5). Both stay under 1 point.
- **The preferences depend a little on the task.** V1's permutation test on the best preferences: R2 0.49, p = 0.025 for A1; R2 0.47, p = 0.107 for 54E (about 0.30 expected by chance). It does not become a gain.
- **The only span made of a gain is in u1**, the vision-specific head: +2.2 above the centroid on MOSEI and +1.2 on UR-FUNNY. That head is weak, so it is never the representation selected.
- **Intermediate points are chosen often (51 of 70 in the strict budget), but 12 of the 16 points are intermediate,** so chance gives about 53 of 70.

## Limits
- Three seeds: V1 used five. With three, a consensus can rest on two.
- Vertex results of Exp58 were known before this protocol.
- MOSEI validation: 1,869 clips; several emotions are rare (surprise and fear below 10 % in test), so their curves are noisy.
- Near-collapse of 54E at R on MOSEI is documented in Exp58.

Tables 1 to 6: [UR-FUNNY](tables/simplex_humor.md), [MOSEI](tables/simplex_mosei_multitask.md). Figures: [test over the simplex](figures/fig1_simplex_test_54E.png), [validation per seed](figures/fig2_simplex_validation_per_seed_54E.png), [labels](figures/fig3_label_efficiency.png), [span](figures/fig4_span_gain_or_loss.png).
