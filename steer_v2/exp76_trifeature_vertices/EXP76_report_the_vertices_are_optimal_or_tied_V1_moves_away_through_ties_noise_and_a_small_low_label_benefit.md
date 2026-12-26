# EXP76: why does V1 not select the expected vertices on TriFeature?

2026-12-25. Existing checkpoints and cached scores, no training. The selection rule is unchanged. Diagnostic, exploratory. Main case: 54E, four heads, seeds 42, 43, 44.

## Answer
**The objectives are aligned with the factors; the selection rule is not precise enough to show it at 100 % of the labels.** With all labels, no expected vertex is worse than the best preference beyond the uncertainty.

| 54E, 100 % labels, 3,000 held-out images | R | U1 | U2 | Centroid | Best validation | V1 | Regional | Expected vertex regret | V1 minus vertex |
|---|---|---|---|---|---|---|---|---|---|
| Shape (expected R) | **100.0** | 98.5 | 94.6 | 100.0 | 25/50/25 | 25/50/25 | 50/25/25 | 0.0 | 0.0 |
| Deformation (expected U1) | 43.8 | **79.0** | 49.4 | 75.7 | U1 | 25/75/0 | 25/75/0 | 0.2 [-0.6, 0.9] | +0.1 [-0.6, +0.9] |
| Texture (expected U2) | 27.3 | 49.0 | **69.5** | 59.5 | 25/0/75 | 25/0/75 | 25/0/75 | 0.0 | **-2.4** [-3.4, -1.5] |

| Task | Is the vertex the best? | Cause of the V1 choice |
|---|---|---|
| Shape | tied | **saturation, then the order of the list** |
| Deformation | tied, within the uncertainty | **noise of the 200 validation images**; both are equal on 3,000 |
| Texture | **best**, and V1 is significantly worse than it | **noise of the validation images** |

![consensus](figures/EXP76_54E_consensus_all.png)

## The rule, step by step (100 %)
Tolerance = mean over the preferences of the standard deviation between seeds. A preference is accepted by a seed if it is within the tolerance of its best. Then smallest worst rank, then smallest mean rank.

| Task | Tolerance | Accepted per seed | Vertex accepted | Ranks of the vertex | Ranks of the V1 choice | Reason of rejection |
|---|---|---|---|---|---|---|
| Shape | 0.26 | 9, 10, 10 | three seeds | 8, 9, 9 | 1, 2, 2 | all these preferences are at exactly 100.0 |
| Deformation | 2.56 | 3, 3, 4 | three seeds | 2, 1, 3 | 1, 2, 2 | worst rank 3 against 2 |
| Texture | 2.89 | 2, 2, 4 | three seeds | 2, 1, 4 | 1, 2, 2 | worst rank 4 against 2 |

- **Shape: an artefact.** Equal scores get different ranks from their position in the list, where U2 comes first and R last of the grid. R has the maximum in every seed and still receives rank 8 or 9. When the list is shuffled, the choice spreads over the tied preferences (each about 12-14 %). V1 has no information there.
- **Deformation and texture: one seed decides.** In seed 44, U1 is 1 image behind 25/75/0 (73.5 against 74.0) and U2 is 3 images behind 25/0/75 (63.5 against 65.0). With 200 images the standard error of one score is about 3 points. The same rule applied to the 3,000 held-out images (diagnostic only) selects **U2** for texture and stays at 25/75/0 for deformation, a difference of 0.1.
- The 200 test images cannot settle it: V1 minus vertex is +4.5, -1.5, +2.5 for deformation and 0.0, 0.0, -3.5 for texture.

## By number of labels
| Labels | Shape: V1, status of R | Deformation: V1, regret of U1 | Texture: V1, regret of U2 |
|---|---|---|---|
| 5 % | **R**, best | 25/75/0, 0.6 [0.2, 1.1], one seed prefers U1 | 25/0/75, **2.2 [1.6, 2.8]**, three seeds |
| 10 % | 50/50/0, best (tie) | 25/75/0, 0.2 [-0.3, 0.7] | 25/0/75, 0.3 [-0.3, 0.9] |
| 25 % | 50/50/0, tied | **U1**, 0.0 | **U2**, best |
| 100 % | 25/50/25, tied | 25/75/0, 0.2 [-0.6, 0.9] | 25/0/75, U2 is best |

**The only significant case is texture with 5 % of the labels.** There 25 % of weight on R really helps (+1.6, +4.7, +0.3). The best preference is chosen on the same images, so the regrets are slightly overestimated.

## Shape ceiling
Preferences at exactly 100 % for shape in the three seeds, on held-out images: 0 at 5 %, 1 (R) at 10 %, 2 at 25 %, **6 at 100 %**; 8 are at 99.9 % or more. On the 200 validation images 9 or 10 are at 100 %. Accuracy at 100 % of the labels cannot rank them. **With 5 % of the labels R is the best and V1 selects it**: 100.0 against 98.3 at the centroid, 92.9 at U1, 85.6 at U2.

**Margins separate what accuracy cannot.** One regularisation for all preferences and seeds, temperature fitted on validation, 3,000 held-out images. Margin = true class minus best other class, in standard deviations of the scores:

| Shape, 54E | R | U1 | U2 | Centroid | Largest margin | Cross-entropy at R, centroid |
|---|---|---|---|---|---|---|
| 5 % | **2.40** | 1.44 | 1.14 | 1.84 | R | 0.0000, 0.0330 |
| 10 % | **2.46** | 1.55 | 1.24 | 1.92 | R | 0.0000, 0.0354 |
| 25 % | **2.53** | 1.65 | 1.33 | 1.98 | R | 0.0000, 0.0052 |
| 100 % | **2.62** | 1.71 | 1.39 | 2.07 | R | 0.0000, 0.0000 (saturated too) |

**R has the largest shape margin at every budget**, for 54E and for A1. The expected order exists; accuracy hides it.

For the other two factors, cross-entropy at 100 % is slightly lower at the V1 choice than at the vertex in the three seeds: deformation 0.618 against 0.650 (vertex worse by 0.015, 0.063, 0.018), texture 0.791 against 0.807 (0.020, 0.023, 0.004). Accuracy says equal for deformation and the opposite for texture (-2.4). A small amount of R may therefore improve confidence, not accuracy. All budgets: [table 6](tables/EXP76_table_6_cross_entropy_and_margins.md).

## Does more weight help the matching factor?
Each step moves 0.25 of weight from one other objective, the third fixed: 20 steps per task. Points of held-out accuracy, 54E:

| Task, labels | Steps that improve | 0 to 0.25 | 0.25 to 0.5 | 0.5 to 0.75 | 0.75 to 1 |
|---|---|---|---|---|---|
| Shape, 5 % | 100 % | +7.9 | +2.9 | +0.6 | +0.2 |
| Shape, 100 % | 75 % | +3.0 | +0.3 | 0.0 | 0.0 |
| Deformation, 5 % | 95 % | +23.8 | +10.6 | +2.3 | 0.0 |
| Deformation, 100 % | 95 % | +26.1 | +6.8 | +1.6 | +0.2 |
| Texture, 5 % | 90 % | +13.1 | +3.0 | +8.7 | +0.8 |
| Texture, 100 % | 100 % | +22.5 | +8.7 | +4.2 | +1.7 |

**Yes, whichever objective gives the weight away, and with a plateau near the vertex.** The last quarter changes 0 to 2 points: this is why neighbours of the vertex compete with it. 10 % and 25 % are the same: [table 5](tables/EXP76_table_5_effect_of_the_weight.md).

## By representation (54E, 100 %)
| Representation | Shape, regret of R | Deformation, regret of U1 | Texture, regret of U2 |
|---|---|---|---|
| Four heads | 0.0 | 0.2 | 0.0 |
| Both encoders | 0.0 | 0.4 | **1.9** (5 %: 3.0, and 4.6 for deformation) |
| Shared heads [r1, r2] | 0.0 | 0.0 | 0.0 |
| u1 alone | – | 1.0 (best 0/75/25; at 5 % U1 is best) | – |
| u2 alone | – | – | 0.0 (**8.1 at 5 %**) |

- **Complementary benefit is real with few labels, in the encoders and in u2.** At 5 % u2 reads texture at 39 at U2 and 47 at 25/0/75.
- **Heads leak, but this is not what moves V1.** r1 reads deformation at 70 at U1, r2 reads texture at 69 at U2: the "shared" heads carry the unique factors. Shape in u1 at C, R, U1, U2: 78, 98, 57, 78; in u2: 97, 100, 92, 46 (chance 6.7, 15 shapes; 100 % of the labels). Shape stays readable at 95-99 at the unique vertices, which creates the ceiling. The shared heads alone still have their optimum at the expected vertices.
- **One classifier fitted at the centroid** and applied elsewhere prefers the centroid (texture 59.5 there, 38.4 at U2). This is by construction: the coordinates move with the preference. It says nothing about alignment. [Table 4](tables/EXP76_table_4_fixed_classifier.md).

## Models
| 100 % labels | Shape | Deformation: U1, best | Texture: U2, best | Aligned? |
|---|---|---|---|---|
| 54E | tied | 79.0, 79.1 | 69.5, 69.5 | yes |
| 54B (one seed) | R best | 80.5, U1 is best | 69.0, 69.7 | yes at 100 %; at 5 % U2 loses 12 points |
| A1 (no penalty) | 16 of 16 at 100 % | 76.8, 77.0 | 64.5, 65.2 (U1 gives 64.9) | **weak** |

**A1 is the real alignment failure.** U1 and U2 give the same texture (64.9 and 64.5) and nearly the same deformation (76.8 and 76.1): it separates shared from unique, not U1 from U2. The penalty creates the separation, mostly by lowering the other factors (Exp74).

## The five hypotheses
| Hypothesis | Verdict |
|---|---|
| Classification saturation | **Yes for shape**, from 10 % of the labels |
| Consensus tie-breaking | **Yes for shape** (order of the list). For deformation and texture the rank rule amplifies 1 to 3 validation images |
| Complementary benefits | **Small and real with few labels**: texture at 5 %. At 100 % no gain in accuracy, a small one in cross-entropy |
| Leakage between heads | Present, and it feeds the shape ceiling; not a direct cause of the choices |
| Failure of semantic alignment | **No for 54E**; partly yes for A1 |

## Consequence
**No architectural change is justified by this result.** Two things can be discussed, without changing past results: report for TriFeature the regret of the expected vertex with its interval beside V1; and, for new experiments only, equal ranks for equal scores and more validation images. The V1 rule itself stays as it is.

Limits: three seeds; the best preference is read on the images that measure the regret; 54B has one seed. Full data: [all scores](tables/EXP76_table_1_all_scores.md), [vertices](tables/EXP76_table_2_vertices.md), [every consensus step](tables/EXP76_table_3_consensus_steps.md).
