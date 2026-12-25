# EXP68B: on the four heads, full removal costs almost nothing and widens the span; it still does not beat A1

**Complementary, exploratory analysis of Exp67/68.** Same checkpoints (five strengths, seeds 42, 43, 44), same probe, same films. No training. The primary results on the joined encoders are unchanged. Rules frozen in `EXP68B_PROTOCOL.md` before the missing representations were evaluated. Test AP; preferences chosen on two seeds, scored on the third; brackets [ ] = 95 % interval over genres, not corrected for the number of comparisons.

## Answer

The Exp68 conclusion "the removal formulation costs performance" **depends on the representation**.

| 54E minus A1 | Joined encoders | Four heads |
|---|---|---|
| Centroid, 5-10 % labels | -4.5 | **+0.3** (+0.1, +0.7, +0.2) |
| Selected, 5-10 % | -1.8 | **-0.2** (-0.2, -0.2, -0.3) [-0.6, +0.1] |
| Centroid, all labels | -2.3 | **+0.4** (+0.5, +0.4, +0.4) |
| Selected, all labels | -1.5 | **-0.2** (-0.3, -0.2, -0.2) [-0.6, +0.1] |
| Span, 5-10 % | 4.6 against 1.1 | 3.6 against 2.1 |
| Span, all labels | 2.0 against 0.8 | 2.7 against 1.6 |

What does **not** change:
- No strength beats A1 on the four heads.
- One preference per genre is no better than one common preference.
- The best absolute result is still the joined encoders of A1 (56.2 and 61.7; its four heads 55.4 and 59.9).

**Correction to Exp68.** That report says that U1 and U2 "lose useful information". This is too strong. The heads are computed from the same encoder outputs and recover most of the performance, so a large part of the loss is information that a linear probe can no longer reach in h, not information that has disappeared.

## Main table, 5-10 % of the labels (19 genres)

| Strength | Representation | Centroid AP | Selected AP | Macro-F1 | Reproducible span | Seed stability | Gain over global preference |
|---|---|---|---|---|---|---|---|
| 0 | [h1, h2] | 55.6 | **56.2** | 54.2 | +1.1 | 0.61 | -0.04 |
| 0 | [r1, r2] | 51.4 | 53.7 | 52.2 | +3.0 | 0.77 | -0.21 |
| 0 | [u1, u2] | 45.8 | 46.5 | 46.9 | +1.7 | 0.50 | -0.09 |
| 0 | four heads | 54.2 | 55.4 | 53.8 | +2.1 | 0.81 | +0.03 |
| 0.25 | [h1, h2] | 55.4 | 55.7 | 54.0 | +1.7 | 0.68 | -0.08 |
| 0.25 | four heads | 54.0 | 54.6 | 53.3 | +1.3 | 0.61 | +0.13 |
| 0.50 | [h1, h2] | 51.9 | 54.8 | 53.3 | +3.7 | 0.64 | -0.30 |
| 0.50 | four heads | 53.6 | 54.3 | 53.0 | +1.8 | 0.47 | +0.05 |
| 1 | [h1, h2] | 51.1 | 54.4 | 53.2 | +4.6 | 0.77 | +0.21 |
| 1 | [r1, r2] | 51.6 | 52.9 | 51.7 | +3.8 | 0.68 | -0.07 |
| 1 | [u1, u2] | 49.1 | 51.7 | 50.9 | +6.6 | 0.80 | +0.30 |
| 1 | four heads | 54.5 | 55.1 | 53.6 | +3.6 | 0.66 | +0.02 |

P (plain, no steering), same representations: 55.4 [h1, h2], 53.9 four heads. All 12 representations, five strengths, five budgets and the seed values: `tables/exp68b_all.md`. Per genre for the four heads: `tables/exp68b_heads_per_genre.md`.

## The seven questions

**1. Do the four heads improve absolute performance?** Only for 54E with few labels: +0.8 at the selected preference (+1.0, +1.0, +0.4), +3.4 at the centroid. For A1 they are worse: -0.8 with few labels, -1.8 with all. With all labels they are below the encoders at every strength at the selected preference (unclear for 54E, -0.55). The projection drops genre information.

**2. Do they preserve the span?** Yes, and it is more even.
- A1: larger than in the encoders (2.1 against 1.1; 1.6 against 0.8).
- 54E: smaller with few labels (3.6 against 4.6), larger with all (2.7 against 2.0).
- 54E against A1 on the heads: +1.5 [+0.7, +2.4] and +1.1 [+0.5, +1.8].
- This extra span still comes from the worst preferences: for each genre the best one does not move (0.0) and the worst one falls by 2.2 and 1.6 points.

**3. Do they improve task-specific selection?** No. Per genre minus common preference: +0.03 to +0.13 with few labels, never clearly positive; -0.33 to -0.01 with all labels. The genre-specific effect is no larger than in the encoders. But the heads keep the task alignment: the order R against U2 follows the poster − plot advantage at every strength with few labels (rank correlation +0.57 to +0.77), including 0.10 and 0.25 where the encoders lose it.

**4. Do they improve seed agreement?** For A1 with few labels, yes: rank correlation 0.81 against 0.61, regional consensus 18 of 19 genres against 11. In 54E with few labels it is lower (0.66 against 0.77). With all labels there is no systematic change.

**5. Does the best strength change?** Yes.
- Four heads: the frozen rule chooses **0 (A1)** instead of 0.25. This is a near tie: 54E misses the performance limit by 0.02 points on the selection scores (56.96 for a limit of 56.98) and would otherwise have been chosen. With one global scale it passes and is chosen. The threshold was not changed.
- The intermediate strengths 0.25 and 0.50 are the worst choice on the heads.
- [u1, u2]: 0.50. u2 alone: 1. Shared heads: 0.

**6. Is information redistributed across heads?** Yes, clearly.
- While the encoders lose 1.8 points, [u1, u2] gains **+5.2** at the selected preference with few labels (+5.7, +4.8, +5.1) and +1.4 with all. u1 gains +5.3, u2 +4.0.
- The gain is at **R**, not at the unique vertices: u1 +5.7 at R but -1.2 at U1; u2 +5.0 at R but -1.1 at U2.
- So the unique heads do not become better at their own vertex. At R the penalty pushes the encoder toward what both modalities share, and a likely reading is that the unique heads then carry this shared, genre-relevant content. This was not tested.
- The shared heads do not gain (-0.7 and 0.0).

**7. Are the Exp68 conclusions robust?**

| Exp68 conclusion | Joined encoders | Four heads | Other representations |
|---|---|---|---|
| No strength beats A1 | holds | **holds** | fails for u1, u2 and [u1, u2]; r1 and [r1, u1] +0.4 and +0.3 with all labels |
| The span only comes with a loss above 0.5 | holds | **fails**: 54E keeps the span at -0.2 | fails for every single head except r2, for [u1, u2], [r1, u1]; at one budget only for h1, h2, [r1, r2], [r2, u2] |
| Per genre is not better than common | holds | **holds** | small exceptions with few labels only (h2, r1, r2, u2, [u1, u2], [r1, u1]) |
| No strength meets all frozen conditions | holds | **holds**, only because of the line above | met with few labels by 54E on r1 and [u1, u2], 0.25 on h2; never with all labels |

## Is preference information more accessible in the heads?

- **A1: yes for the span** by the frozen rule, at both budgets: larger than in the encoders and than in the encoders reduced to 512 dimensions. It is a general effect of the preference, the same for most genres. A random projection of the encoders gives a similar span (1.8 with few labels, 2.0 with all), so part of it comes from a smaller representation rather than from the trained heads.
- **54E: no** by the rule.
- **Genre-specific information: no**, at any strength.

## Controls

| Selected AP | A1, 5-10 % | 54E, 5-10 % | A1, 100 % | 54E, 100 % |
|---|---|---|---|---|
| Four heads (512) | 55.4 | 55.1 | 59.9 | 59.6 |
| [h1, h2] (1536) | 56.2 | 54.4 | 61.7 | 60.2 |
| [h1, h2], PCA 512 | 51.0 | 49.5 | 61.5 | 60.3 |
| [h1, h2], random projection 512 | 53.3 | 50.2 | 59.5 | 57.3 |
| [h1, h2], one global scale | 55.9 | 51.9 | 61.6 | 59.9 |
| Four heads, one global scale | 55.3 | 55.1 | 60.0 | 59.8 |

- **Dimension** does not explain the heads' robustness: every reduced version of the encoders still loses 1.2 to 3.1 points from A1 to 54E.
- The PCA control is unfair with few labels: standardising principal components amplifies the smallest ones. With all labels it is reliable and equals the full encoders.
- **Normalisation** does not change the four heads (L2 step or not, one scale or one per dimension).
- It does change the encoders. With one global scale the span grows to 5-10 points for strengths of 0.25 and above, because the variance of h1 almost vanishes at R and the probe then nearly ignores the poster. The encoder span is therefore partly a matter of scale.

## What this changes

- On the heads, 54E is a legitimate model: performance of A1 within 0.2 points, a wider span, alignment with the tasks kept. It is above P with the same representation (55.1 against 53.9; 59.6 against 59.0).
- It does not give the claim we want: choosing a preference per task still brings nothing over one common preference, and the best points are not better than those of A1.
- "The formulation is the problem" should be read as: the penalty degrades how the encoder output can be used linearly, and does not create better preferences. It does not destroy most of the information.
- The representation should be fixed before the next experiment. Reporting whichever is better after seeing the results would be a selection on test. My recommendation: keep joined encoders as primary for performance, report the four heads as a second prespecified endpoint.

## Limits

- Three seeds, one dataset, test split already seen.
- Many cells are compared: isolated successes (r1, h2, [u1, u2] at one budget) should not be read as confirmations.
- Best and worst points are read on test and are optimistic.

## Checks

- 48 evaluations, no failure. Joined encoders recomputed with the new script: identical to the stored values (largest difference 0.0).
- Stored scores were reused for the encoders and for the concatenated heads at 5, 10 and 100 %.

## Figures

- `fig1_landscapes_*`: the four concatenations over the simplex, same color scale.
- `fig2_seeds_*`: individual seeds with V1 and regional consensus, per strength and budget.
- `fig3_strength_concatenations`, `fig4_strength_every_representation`: strength curves.

![](figures/fig1_landscapes_few_labels.png)
![](figures/fig3_strength_concatenations.png)
