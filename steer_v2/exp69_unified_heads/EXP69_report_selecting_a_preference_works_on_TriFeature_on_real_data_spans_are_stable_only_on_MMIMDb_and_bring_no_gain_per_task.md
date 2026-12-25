# EXP69: choosing a preference works on TriFeature; on real data the span is stable only on MM-IMDb, and one preference per task brings no gain over a common one

2026-12-25. Four concatenated heads [r1, u1, r2, u2], 7 datasets, 15 dataset-pipeline combinations, seeds 42-44, 16 preferences, no new SSL training. Rules frozen before the missing scores were computed: [EXP69_PROTOCOL.md](EXP69_PROTOCOL.md). The representation was chosen by the project lead **after** the exploratory results of Exp68B.

## Short answer
- **TriFeature: the four properties hold for 54E.** Selecting a preference per task gives 70.0 against 62.8 at the centroid, 61.6 for P and 55.7 for the best baseline (5-10 % of the labels); span 31.5 points; the three seeds agree.
- **Real data: no dataset passes the four.** MM-IMDb passes two for 54E (span, stability). MOSEI, UR-FUNNY, MOSI and MUsTARD are close to flat, or the seeds disagree.
- **On real data the span is mostly downward:** bad preferences lose more than good ones gain (MM-IMDb 54E, few labels: -3.0 against +0.6).
- **A control added afterwards limits the TriFeature claim:** P allowed to choose one of its heads or encoders per task reaches 71.5, as good as 54E's selected preference on four heads (70.0). 54E free to choose both reaches 76.2.
- **Unexpected positive:** on MM-IMDb one common preference close to U2 improves A1 over its centroid by 1.2 AP (few labels) and 1.0 (all), in every seed.

![Summary](figures/fig9_summary.png)

## Verdicts
Few labels (5-10 %) / all labels. Pipelines are never pooled. "Best baseline" = best of SimCLR, CoMM, FactorCL (own output), per budget.

| Dataset | Model | Competitive performance | Reproducible span | Stable preferences | Task-specific benefit | Head specialization |
|---|---|---|---|---|---|---|
| TriFeature | 54E | yes: +14.2 / +9.9 vs best baseline, +8.3 / +3.6 vs P | yes: +31.5 / +28.7, useful | yes: ρ 0.96 / 0.95, flat 0 / 0 % | yes: +7.2 / +3.9 vs centroid, +6.2 / +1.7 vs common preference | {HS[m]} |
| TriFeature | A1 | yes: +8.0 / +8.1 vs best baseline, +2.1 / +1.8 vs P | yes: +3.6 / +3.0, downward | partly (few labels): ρ 0.86 / 0.61, flat 33 / 67 % | yes (few labels): +1.0 / +0.8 vs centroid, +0.1 / -0.0 vs common preference | {HS[m]} |
| MM-IMDb | 54E | no: -1.2 / -2.1 vs best baseline, +1.3 / +0.6 vs P | yes: +3.6 / +2.7, downward | yes: ρ 0.66 / 0.53, flat 0 / 0 % | no: +0.6 / +0.1 vs centroid, +0.0 / -0.3 vs common preference | not identifiable |
| MM-IMDb | A1 | no: -1.0 / -1.8 vs best baseline, +1.5 / +0.9 vs P | yes: +2.1 / +1.6, useful (few labels) | yes: ρ 0.81 / 0.54, flat 5 / 4 % | partial (few labels): +1.2 / +0.7 vs centroid, +0.0 / -0.3 vs common preference | not identifiable |
| MOSEI multitask, own pipeline | 54E | no: -2.2 / -1.0 vs best baseline, -0.0 / +0.4 vs P | partly (all labels): -0.2 / +2.4, downward | no: ρ 0.20 / 0.28, flat 0 / 0 % | no: -0.4 / +0.4 vs centroid, +0.0 / -0.4 vs common preference | not identifiable |
| MOSEI multitask, own pipeline | A1 | no: -1.9 / -1.0 vs best baseline, +0.3 / +0.4 vs P | no: +0.2 / +0.5 | no: ρ 0.27 / 0.15, flat 14 / 29 % | no: +0.1 / +0.3 vs centroid, +0.0 / +0.2 vs common preference | not identifiable |
| MOSEI multitask, FactorCL pipeline | 54E | no: -1.4 / -0.9 vs best baseline, +0.7 / -0.5 vs P | partly (few labels): +1.3 / +0.4, useful (few labels) | no: ρ 0.47 / 0.14, flat 0 / 0 % | yes (few labels): +1.0 / -0.2 vs centroid, +0.3 / -0.3 vs common preference | not identifiable |
| MOSEI multitask, FactorCL pipeline | A1 | partly (all labels): -1.9 / +0.0 vs best baseline, +0.2 / +0.4 vs P | no: +0.5 / +0.8 | no: ρ 0.09 / 0.33, flat 14 / 29 % | partial (few labels): +0.3 / +0.0 vs centroid, +0.2 / -0.0 vs common preference | not identifiable |
| MOSEI multitask, CoMM pipeline | 54E | partly (all labels): -1.3 / -0.0 vs best baseline, +1.4 / +0.6 vs P | yes: +2.6 / +1.2, downward | partly (few labels): ρ 0.53 / 0.33, flat 0 / 0 % | partial (few labels): +0.7 / -0.2 vs centroid, +0.4 / -0.1 vs common preference | not identifiable |
| MOSEI multitask, CoMM pipeline | A1 | partly (all labels): -2.3 / -0.0 vs best baseline, +0.4 / +0.6 vs P | no: +0.1 / +0.7 | no: ρ 0.20 / 0.19, flat 0 / 0 % | no: -0.2 / -0.1 vs centroid, -0.1 / -0.1 vs common preference | not identifiable |
| MOSEI sentiment, own pipeline | 54E | no: -3.2 / -1.4 vs best baseline, -1.1 / -0.0 vs P | partly (all labels): -0.9 / +2.9, downward | no: ρ 0.41 / 0.38, flat 0 / 0 % | no: -1.9 / +0.1 vs centroid | not identifiable |
| MOSEI sentiment, own pipeline | A1 | no: -1.6 / -1.6 vs best baseline, +0.5 / -0.2 vs P | no: +0.8 / +0.2 | no: ρ 0.28 / 0.20, flat 0 / 0 % | no: +0.6 / -0.0 vs centroid | not identifiable |
| MOSEI sentiment, FactorCL pipeline | 54E | no: -2.0 / -0.9 vs best baseline, -1.2 / -1.6 vs P | no: +0.3 / -0.1 | no: ρ 0.36 / 0.05, flat 0 / 0 % | no: +0.5 / +0.2 vs centroid | not identifiable |
| MOSEI sentiment, FactorCL pipeline | A1 | partly (all labels): -1.5 / +0.2 vs best baseline, -0.6 / -0.5 vs P | no: -0.2 / +0.4 | no: ρ -0.29 / 0.48, flat 100 / 100 % | no: +0.2 / -0.3 vs centroid | not identifiable |
| MOSEI sentiment, CoMM pipeline | 54E | partly (all labels): -0.9 / +0.2 vs best baseline, +2.0 / +2.0 vs P | yes: +4.6 / +2.2, downward | partly (few labels): ρ 0.68 / 0.44, flat 0 / 0 % | no: +0.6 / +0.1 vs centroid | not identifiable |
| MOSEI sentiment, CoMM pipeline | A1 | partly (all labels): -2.2 / +0.0 vs best baseline, +0.7 / +1.8 vs P | partly (all labels): +0.9 / +1.8, downward | yes: ρ 0.76 / 0.51, flat 0 / 0 % | no: +0.0 / +0.2 vs centroid | not identifiable |
| UR-FUNNY, own pipeline | 54E | yes: +0.1 / +0.8 vs best baseline, +0.3 / +0.9 vs P | no: -0.4 / -0.2 | no: ρ 0.19 / -0.14, flat 0 / 0 % | no: +0.1 / +1.1 vs centroid | not identifiable |
| UR-FUNNY, own pipeline | A1 | yes: -0.2 / +0.7 vs best baseline, -0.0 / +0.8 vs P | no: +0.1 / +0.6 | no: ρ 0.06 / -0.01, flat 100 / 0 % | no: -0.2 / +0.5 vs centroid | not identifiable |
| UR-FUNNY, FactorCL pipeline | 54E | no: -0.5 / -0.8 vs best baseline, +1.4 / -0.3 vs P | no: +0.9 / +0.0 | no: ρ 0.18 / 0.17, flat 0 / 0 % | yes (few labels): +1.4 / -0.4 vs centroid | not identifiable |
| UR-FUNNY, FactorCL pipeline | A1 | no: -1.6 / -1.1 vs best baseline, +0.4 / -0.6 vs P | no: -0.5 / +0.3 | no: ρ -0.03 / -0.07, flat 100 / 0 % | no: -0.3 / +0.2 vs centroid | not identifiable |
| UR-FUNNY, CoMM pipeline | 54E | no: -1.6 / -1.0 vs best baseline, -0.8 / +0.5 vs P | partly (all labels): +0.5 / +1.6, downward | partly (all labels): ρ 0.26 / 0.54, flat 0 / 0 % | no: -0.3 / -0.1 vs centroid | not identifiable |
| UR-FUNNY, CoMM pipeline | A1 | no: -0.5 / -0.6 vs best baseline, +0.3 / +0.8 vs P | no: -0.8 / -0.0 | no: ρ -0.08 / -0.21, flat 0 / 0 % | no: +0.1 / +0.1 vs centroid | not identifiable |
| MOSI, FactorCL pipeline | 54E | no: -2.1 / -10.2 vs best baseline, +1.4 / +0.9 vs P | no: -1.2 / -0.8 | partly (few labels): ρ 0.62 / 0.15, flat 0 / 0 % | no: +0.3 / -0.9 vs centroid | not identifiable |
| MOSI, FactorCL pipeline | A1 | no: -2.0 / -8.9 vs best baseline, +1.5 / +2.1 vs P | no: +0.4 / -0.5 | partly (few labels): ρ 0.54 / -0.06, flat 0 / 0 % | no: +0.2 / -0.1 vs centroid | not identifiable |
| MOSI, CoMM pipeline | 54E | no: -2.8 / -4.5 vs best baseline, +0.2 / +2.4 vs P | partly (all labels): +1.6 / +5.6, downward | no: ρ 0.01 / 0.24, flat 0 / 0 % | no: -0.1 / +0.2 vs centroid | not identifiable |
| MOSI, CoMM pipeline | A1 | no: -2.7 / -2.7 vs best baseline, +0.3 / +4.2 vs P | partly (all labels): +0.5 / +2.6, downward | no: ρ 0.02 / 0.43, flat 0 / 0 % | no: +0.2 / -0.1 vs centroid | not identifiable |
| MUsTARD, FactorCL pipeline | 54E | no: -2.1 / -6.6 vs best baseline, +2.2 / +0.3 vs P | no: +1.1 / -0.1 | no: ρ 0.48 / -0.20, flat 0 / 0 % | no: +0.6 / -0.2 vs centroid | not identifiable |
| MUsTARD, FactorCL pipeline | A1 | no: -4.1 / -4.5 vs best baseline, +0.1 / +2.3 vs P | no: +0.9 / +1.0 | no: ρ 0.05 / -0.10, flat 100 / 0 % | no: -0.1 / +3.9 vs centroid | not identifiable |
| MUsTARD, CoMM pipeline | 54E | no: -0.5 / -6.7 vs best baseline, +0.5 / +0.3 vs P | no: +0.9 / +2.8 | no: ρ -0.05 / 0.09, flat 0 / 0 % | no: +1.3 / -1.0 vs centroid | not identifiable |
| MUsTARD, CoMM pipeline | A1 | no: -2.0 / -5.6 vs best baseline, -1.0 / +1.3 vs P | partly (all labels): -0.0 / +5.4, useful (all labels) | no: ρ 0.05 / -0.15, flat 0 / 0 % | yes (all labels): +0.6 / +4.2 vs centroid | not identifiable |

## Q1. Is it competitive?
- TriFeature: yes, for P, A1 and 54E.
- MM-IMDb: no. CoMM 56.4 / 61.7, A1 selected 55.4 / 59.9, 54E selected 55.1 / 59.6, P 53.9 / 59.0. SimCLR alone gives 55.2 / 61.4.
- MOSEI: 1 to 2 points below the best baseline with few labels; level with all labels in the CoMM pipeline. UR-FUNNY: level in our pipeline only. MOSI and MUsTARD: up to 10 points below, small test sets.
- **54E against A1.** On four heads the cost of 54E nearly disappears: MM-IMDb -0.2 / -0.2. It is higher in the CoMM pipeline of MOSEI with few labels (+1.0, three seeds) and lower in the FactorCL pipeline with all labels (-0.9).
- **Consequence of the choice of representation.** On real data the four heads are usually below [h1, h2] for P and A1: with few labels P -1.5 (MM-IMDb) and -2.2 to -2.3 (MOSEI). They remove 54E's disadvantage partly by lowering the others ([table](tables/exp69_heads_vs_encoders.md)). The paper must show both. On TriFeature the four heads are better (+2.2 for P with few labels).
- Official protocols ([table](tables/exp69_official.md)): MOSEI, ordinary accuracy 79.2-79.3 in our pipeline (FactorCL-SSL: 74.5 published, 72.8 here; predicting the majority: 71.0). UR-FUNNY 63.4 against CoMM 63.1-63.4. MM-IMDb, released probe: 54E 61.4 weighted F1, A1 61.2, CoMM 60.8, SimCLR 61.7. MOSI and MUsTARD in the CoMM pipeline: below CoMM.

## Q2. How large is the span?
![Performance and span](figures/fig4_performance_and_span.png)

| Dataset, 54E | Labels | Raw span | Reproducible span | Reproducible best - centroid | Centroid - reproducible worst |
|---|---|---|---|---|---|
| TriFeature | 5-10 % | 31.5 | +31.5 | +7.2 | +24.3 |
| TriFeature | 100 % | 30.2 | +28.7 | +3.6 | +25.1 |
| MM-IMDb | 5-10 % | 4.6 | +3.6 | +0.6 | +3.0 |
| MM-IMDb | 100 % | 3.9 | +2.7 | +0.1 | +2.6 |

Other datasets: [span table](tables/exp69_span.md). A1 has a smaller span everywhere, but on MM-IMDb with few labels its upward part is larger than that of 54E (+1.2 against +0.6). **The removal term widens the span by making unsuitable preferences worse, not by making suitable ones better.** TriFeature is the exception for texture and deformation.

A classifier fitted at the centroid and applied elsewhere loses up to 21 points on 54E's encoders (MM-IMDb, at U2). The preference moves the representation a lot; most of this movement is not useful information.

## Q3. Which region suits which task?
54E, 5-10 % of the labels, test scores. The preference shown is the V1 consensus of the three seeds; the selected score and the gain are those of the left-out seeds (choice on two seeds, score on the third). A1, 25 % and all labels: [regions](tables/exp69_regions.md).

| Dataset | Task | R | U1 | U2 | Centroid | Selected preference (R/U1/U2) | Selected score | Gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TriFeature | shape | 100.0 | 94.0 | 87.1 | 98.9 | R | 100.0 | +1.1 |
| TriFeature | deformation | 27.8 | 62.1 | 28.9 | 57.0 | 25/75/0 | 62.5 | +5.5 |
| TriFeature | texture | 17.0 | 29.2 | 46.1 | 32.4 | 25/0/75 | 47.3 | +14.9 |
| MM-IMDb | action | 64.5 | 61.5 | 64.2 | 64.2 | 50/0/50 | 64.5 | +0.3 |
| MM-IMDb | adventure | 51.3 | 48.9 | 49.5 | 51.8 | 25/25/50 | 51.6 | -0.1 |
| MM-IMDb | animation | 74.2 | 66.7 | 74.9 | 74.0 | 75/0/25 | 73.9 | -0.1 |
| MM-IMDb | biography | 20.2 | 19.5 | 23.6 | 21.8 | 25/0/75 | 23.6 | +1.9 |
| MM-IMDb | comedy | 75.1 | 71.7 | 75.9 | 75.6 | 50/0/50 | 76.3 | +0.8 |
| MM-IMDb | crime | 55.6 | 53.8 | 57.0 | 57.6 | 0/25/75 | 58.0 | +0.4 |
| MM-IMDb | documentary | 64.8 | 64.1 | 68.8 | 68.0 | 50/0/50 | 70.0 | +1.9 |
| MM-IMDb | drama | 79.4 | 78.1 | 79.4 | 79.7 | 50/0/50 | 80.0 | +0.3 |
| MM-IMDb | family | 65.3 | 60.9 | 64.8 | 66.0 | 75/0/25 | 65.8 | -0.2 |
| MM-IMDb | fantasy | 40.9 | 40.3 | 41.7 | 41.5 | 25/25/50 | 42.4 | +0.9 |
| MM-IMDb | history | 27.4 | 26.9 | 29.3 | 28.9 | 25/0/75 | 28.7 | -0.2 |
| MM-IMDb | horror | 75.9 | 71.8 | 75.0 | 75.7 | 25/25/50 | 76.4 | +0.7 |
| MM-IMDb | music | 29.7 | 32.9 | 36.3 | 35.7 | 0/25/75 | 37.7 | +2.0 |
| MM-IMDb | musical | 25.0 | 23.9 | 26.2 | 25.6 | 75/0/25 | 25.5 | -0.2 |
| MM-IMDb | mystery | 26.5 | 24.9 | 27.8 | 28.8 | 50/0/50 | 29.3 | +0.5 |
| MM-IMDb | romance | 53.7 | 50.9 | 53.7 | 53.6 | 25/0/75 | 55.1 | +1.5 |
| MM-IMDb | sci-fi | 63.1 | 63.6 | 63.9 | 66.4 | 0/25/75 | 66.4 | -0.1 |
| MM-IMDb | thriller | 60.7 | 58.4 | 62.0 | 61.9 | 25/25/50 | 61.8 | -0.1 |
| MM-IMDb | war | 55.4 | 54.2 | 58.4 | 58.6 | 0/25/75 | 60.4 | +1.8 |
| MOSEI multitask, own pipeline | sentiment | 65.9 | 68.0 | 64.5 | 67.6 | 25/0/75 | 65.7 | -1.9 |
| MOSEI multitask, own pipeline | happy | 61.5 | 64.6 | 61.8 | 63.7 | 25/25/50 | 63.5 | -0.2 |
| MOSEI multitask, own pipeline | sad | 57.1 | 59.1 | 57.3 | 58.9 | 75/0/25 | 57.8 | -1.1 |
| MOSEI multitask, own pipeline | anger | 57.4 | 57.7 | 56.4 | 56.9 | 75/0/25 | 57.3 | +0.5 |
| MOSEI multitask, own pipeline | surprise | 55.9 | 56.3 | 55.8 | 56.3 | 0/25/75 | 56.9 | +0.6 |
| MOSEI multitask, own pipeline | disgust | 66.1 | 67.7 | 63.8 | 66.9 | 75/0/25 | 66.4 | -0.5 |
| MOSEI multitask, own pipeline | fear | 53.9 | 54.1 | 53.2 | 53.9 | 0/25/75 | 53.4 | -0.5 |
| MOSEI multitask, FactorCL pipeline | sentiment | 62.9 | 62.7 | 62.2 | 62.2 | 75/25/0 | 62.7 | +0.5 |
| MOSEI multitask, FactorCL pipeline | happy | 60.8 | 62.2 | 61.7 | 61.9 | 25/25/50 | 61.9 | +0.0 |
| MOSEI multitask, FactorCL pipeline | sad | 56.6 | 56.6 | 56.8 | 56.9 | R | 57.1 | +0.3 |
| MOSEI multitask, FactorCL pipeline | anger | 56.7 | 56.0 | 55.6 | 55.9 | R | 56.7 | +0.8 |
| MOSEI multitask, FactorCL pipeline | surprise | 54.8 | 55.5 | 55.3 | 54.9 | 0/25/75 | 55.4 | +0.5 |
| MOSEI multitask, FactorCL pipeline | disgust | 65.8 | 64.8 | 64.7 | 63.7 | R | 65.8 | +2.1 |
| MOSEI multitask, FactorCL pipeline | fear | 58.7 | 54.8 | 55.2 | 55.6 | R | 58.7 | +3.1 |
| MOSEI multitask, CoMM pipeline | sentiment | 63.3 | 66.4 | 67.2 | 66.8 | 25/25/50 | 67.4 | +0.6 |
| MOSEI multitask, CoMM pipeline | happy | 60.5 | 63.0 | 63.6 | 63.0 | 25/25/50 | 63.4 | +0.4 |
| MOSEI multitask, CoMM pipeline | sad | 58.1 | 58.6 | 58.4 | 58.1 | 75/0/25 | 58.8 | +0.6 |
| MOSEI multitask, CoMM pipeline | anger | 56.5 | 57.4 | 58.4 | 57.8 | U2 | 57.9 | +0.0 |
| MOSEI multitask, CoMM pipeline | surprise | 54.1 | 56.1 | 56.5 | 55.5 | 0/25/75 | 55.9 | +0.5 |
| MOSEI multitask, CoMM pipeline | disgust | 65.2 | 67.0 | 67.8 | 66.9 | U2 | 67.8 | +0.9 |
| MOSEI multitask, CoMM pipeline | fear | 58.0 | 55.5 | 56.8 | 56.5 | R | 58.0 | +1.5 |
| MOSEI sentiment, own pipeline | sentiment | 65.9 | 68.0 | 64.5 | 67.6 | 25/0/75 | 65.7 | -1.9 |
| MOSEI sentiment, FactorCL pipeline | sentiment | 62.9 | 62.7 | 62.2 | 62.2 | 75/25/0 | 62.7 | +0.5 |
| MOSEI sentiment, CoMM pipeline | sentiment | 63.3 | 66.4 | 67.2 | 66.8 | 25/25/50 | 67.4 | +0.6 |
| UR-FUNNY, own pipeline | humor | 60.1 | 60.8 | 61.1 | 61.0 | 0/75/25 | 61.1 | +0.1 |
| UR-FUNNY, FactorCL pipeline | humor | 57.5 | 56.6 | 56.8 | 57.1 | 75/0/25 | 58.5 | +1.4 |
| UR-FUNNY, CoMM pipeline | humor | 58.9 | 59.6 | 60.1 | 60.4 | 0/25/75 | 60.1 | -0.3 |
| MOSI, FactorCL pipeline | sentiment | 51.5 | 51.6 | 52.2 | 51.9 | 75/25/0 | 52.2 | +0.3 |
| MOSI, CoMM pipeline | sentiment | 51.0 | 54.9 | 55.0 | 53.9 | 50/25/25 | 53.8 | -0.1 |
| MUsTARD, FactorCL pipeline | sarcasm | 55.4 | 52.6 | 52.1 | 54.6 | 50/0/50 | 55.2 | +0.6 |
| MUsTARD, CoMM pipeline | sarcasm | 57.4 | 56.1 | 55.4 | 55.5 | 50/50/0 | 56.7 | +1.3 |

- TriFeature: shape R, deformation between R and U1, texture between R and U2: the intended regions. Not exactly the vertices for the two unique factors.
- MM-IMDb: nearly everything lies along R-U2. Poster genres (animation, family) go toward R, never U1.
- MOSEI: only fear chooses the same place (R) in the two official pipelines; it does not in ours. The other tasks change with the pipeline.

## Q4. Do the seeds agree?
![Stability](figures/fig3_stability.png)

54E, 5-10 % of the labels, choice of each seed before the consensus. All models and budgets, with distance, regret and held-out acceptance: [seeds](tables/exp69_seeds.md).

| Dataset | Task | Seed 42 preference | Seed 43 preference | Seed 44 preference | V1 consensus | Regional consensus | Agreement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TriFeature | shape | R | R | R | R | R | exact |
| TriFeature | deformation | 25/75/0 | 25/75/0 | U1 | 25/75/0 | 25/75/0 | neighbours |
| TriFeature | texture | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | exact |
| MM-IMDb | action | 75/0/25 | 75/0/25 | 25/25/50 | 50/0/50 | 50/0/50 | two seeds accept |
| MM-IMDb | adventure | 75/0/25 | 25/25/50 | 25/25/50 | 25/25/50 | 25/25/50 | three seeds accept |
| MM-IMDb | animation | R | U2 | 50/0/50 | 75/0/25 | 75/0/25 | two seeds accept |
| MM-IMDb | biography | 50/0/50 | U2 | 50/0/50 | 25/0/75 | 25/0/75 | two seeds accept |
| MM-IMDb | comedy | 25/0/75 | 25/25/50 | 50/0/50 | 50/0/50 | 50/0/50 | neighbours |
| MM-IMDb | crime | 75/0/25 | 25/25/50 | 0/25/75 | 0/25/75 | 0/25/75 | three seeds accept |
| MM-IMDb | documentary | 50/0/50 | 50/0/50 | 25/0/75 | 50/0/50 | 50/0/50 | neighbours |
| MM-IMDb | drama | 25/0/75 | R | 25/25/50 | 50/0/50 | 50/0/50 | two seeds accept |
| MM-IMDb | family | 25/0/75 | 25/0/75 | 75/0/25 | 75/0/25 | 50/0/50 | two seeds accept |
| MM-IMDb | fantasy | 0/50/50 | 25/25/50 | 0/50/50 | 25/25/50 | 25/25/50 | neighbours |
| MM-IMDb | history | centroid | 0/25/75 | 0/25/75 | 25/0/75 | 25/25/50 | two seeds accept |
| MM-IMDb | horror | 25/0/75 | 25/25/50 | 50/0/50 | 25/25/50 | 50/0/50 | neighbours |
| MM-IMDb | music | 0/25/75 | U2 | U2 | 0/25/75 | 25/25/50 | neighbours |
| MM-IMDb | musical | 75/0/25 | 50/0/50 | 0/50/50 | 75/0/25 | 75/0/25 | three seeds accept |
| MM-IMDb | mystery | 0/50/50 | centroid | 25/0/75 | 50/0/50 | 25/25/50 | three seeds accept |
| MM-IMDb | romance | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | exact |
| MM-IMDb | sci-fi | 25/25/50 | 0/25/75 | 0/25/75 | 0/25/75 | 0/25/75 | neighbours |
| MM-IMDb | thriller | 75/0/25 | 75/0/25 | 25/25/50 | 25/25/50 | 25/25/50 | two seeds accept |
| MM-IMDb | war | U2 | 0/25/75 | 50/0/50 | 0/25/75 | 0/25/75 | three seeds accept |
| MOSEI multitask, own pipeline | sentiment | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours |
| MOSEI multitask, own pipeline | happy | 0/25/75 | U2 | 25/50/25 | 25/25/50 | 25/25/50 | two seeds accept |
| MOSEI multitask, own pipeline | sad | 75/0/25 | 75/25/0 | 75/25/0 | 75/0/25 | 75/0/25 | neighbours |
| MOSEI multitask, own pipeline | anger | 50/0/50 | 50/0/50 | 75/0/25 | 75/0/25 | 75/0/25 | neighbours |
| MOSEI multitask, own pipeline | surprise | 0/50/50 | 75/25/0 | 25/0/75 | 0/25/75 | 0/25/75 | three seeds accept |
| MOSEI multitask, own pipeline | disgust | R | 75/0/25 | 50/0/50 | 75/0/25 | 50/0/50 | three seeds accept |
| MOSEI multitask, own pipeline | fear | U1 | 50/25/25 | 0/25/75 | 0/25/75 | 25/25/50 | three seeds accept |
| MOSEI multitask, FactorCL pipeline | sentiment | 75/25/0 | 75/0/25 | R | 75/25/0 | 75/25/0 | neighbours |
| MOSEI multitask, FactorCL pipeline | happy | 75/25/0 | 25/25/50 | 75/25/0 | 25/25/50 | 50/0/50 | two seeds accept |
| MOSEI multitask, FactorCL pipeline | sad | 25/0/75 | 50/0/50 | 75/25/0 | R | 75/0/25 | three seeds accept |
| MOSEI multitask, FactorCL pipeline | anger | 75/25/0 | R | 75/0/25 | R | 75/0/25 | neighbours |
| MOSEI multitask, FactorCL pipeline | surprise | 0/25/75 | 25/50/25 | 0/25/75 | 0/25/75 | 0/25/75 | three seeds accept |
| MOSEI multitask, FactorCL pipeline | disgust | 75/25/0 | R | R | R | R | neighbours |
| MOSEI multitask, FactorCL pipeline | fear | R | R | R | R | R | exact |
| MOSEI multitask, CoMM pipeline | sentiment | 50/0/50 | 25/0/75 | 50/25/25 | 25/25/50 | 50/0/50 | two seeds accept |
| MOSEI multitask, CoMM pipeline | happy | 25/50/25 | 75/0/25 | centroid | 25/25/50 | none (disagreement) | two seeds accept |
| MOSEI multitask, CoMM pipeline | sad | R | 75/0/25 | 75/0/25 | 75/0/25 | none (disagreement) | neighbours |
| MOSEI multitask, CoMM pipeline | anger | centroid | U2 | 50/25/25 | U2 | U2 | three seeds accept |
| MOSEI multitask, CoMM pipeline | surprise | 0/75/25 | 25/25/50 | 75/0/25 | 0/25/75 | 0/25/75 | two seeds accept |
| MOSEI multitask, CoMM pipeline | disgust | U2 | U2 | U2 | U2 | U2 | exact |
| MOSEI multitask, CoMM pipeline | fear | R | R | R | R | R | exact |
| MOSEI sentiment, own pipeline | sentiment | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | neighbours |
| MOSEI sentiment, FactorCL pipeline | sentiment | 75/25/0 | 75/0/25 | R | 75/25/0 | 75/25/0 | neighbours |
| MOSEI sentiment, CoMM pipeline | sentiment | 50/0/50 | 25/0/75 | 50/25/25 | 25/25/50 | 50/0/50 | two seeds accept |
| UR-FUNNY, own pipeline | humor | R | 25/0/75 | R | 0/75/25 | R | two seeds accept |
| UR-FUNNY, FactorCL pipeline | humor | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | exact |
| UR-FUNNY, CoMM pipeline | humor | 0/25/75 | 75/0/25 | U2 | 0/25/75 | 0/25/75 | three seeds accept |
| MOSI, FactorCL pipeline | sentiment | 75/0/25 | 75/25/0 | 75/25/0 | 75/25/0 | 75/25/0 | neighbours |
| MOSI, CoMM pipeline | sentiment | U2 | 50/0/50 | 0/50/50 | 50/25/25 | 75/0/25 | two seeds accept |
| MUsTARD, FactorCL pipeline | sarcasm | 50/0/50 | 50/50/0 | R | 50/0/50 | 50/25/25 | two seeds accept |
| MUsTARD, CoMM pipeline | sarcasm | R | 75/25/0 | 25/75/0 | 50/50/0 | 75/25/0 | two seeds accept |

- **TriFeature: yes.** 2 of 3 tasks identical, the third one step apart; rank correlation 0.96 (chance 0.02).
- **MM-IMDb: on regions, not on points.** 54E: 1 of 19 genres identical, 7 within one step, a region for 19 of 19; rank correlation 0.66 (chance 0.11). A1 is more stable: 5 identical, 14 within one step, 0.81. With all labels 0.53-0.54.
- **MOSEI multitask:** 0.20 / 0.47 / 0.53 with few labels, 0.28 / 0.14 / 0.33 with all (own / FactorCL / CoMM pipeline). The regional procedure still returns a region for most tasks: **a declared region is not evidence of agreement** when the rank correlation is this low.
- **UR-FUNNY, MOSI, MUsTARD:** a single task and rank correlations from -0.2 to 0.6. Nothing reliable. The identical picks on UR-FUNNY (FactorCL pipeline) have a rank correlation of 0.18.
- No landscape of 54E is flat by our rule (its bad preferences are clearly worse). Those of A1 often are: 2 of 3 tasks on TriFeature with all labels, 1 to 2 of 7 on MOSEI in two pipelines.

## Q5. Does adapting the preference help?
![Selected, centroid, common](figures/fig6_selected_centroid_global.png)

| | Labels | Centroid | One common preference | Per task, V1 | Per task, regional | Preference of another task | Random | Vertices only |
|---|---|---|---|---|---|---|---|---|
| TriFeature, A1 | 5-10 % | 62.7 | 63.6 | 63.7 | 63.3 | 62.2 | 62.6 | 63.7 |
| TriFeature, 54E | 5-10 % | 62.8 | 63.7 | **70.0** | 69.7 | 44.2 | 57.9 | 69.4 |
| TriFeature, 54E | 100 % | 78.4 | 80.6 | **82.3** | 82.0 | 68.3 | 72.2 | 82.8 |
| MM-IMDb, A1 | 5-10 % | 54.2 | 55.3 | 55.4 | 55.4 | 55.2 | 54.2 | 55.3 |
| MM-IMDb, 54E | 5-10 % | 54.5 | 55.1 | 55.1 | 55.1 | 54.9 | 53.8 | 54.2 |
| MM-IMDb, 54E | 100 % | 59.6 | 60.0 | 59.6 | 59.6 | 59.7 | 58.8 | 59.1 |

- On TriFeature the right preference matters: another task's preference costs 26 points.
- On MM-IMDb another genre's preference costs 0.2. The gain over the centroid is that of one common preference; with all labels the choice per genre is slightly worse (-0.3).
- MOSEI: per task minus common is +0.4 (CoMM) and +0.3 (FactorCL) with few labels, negative with all labels.
- The interior of the simplex helps on MM-IMDb (54E: +1.0 against vertices only). On TriFeature it adds nothing reliable (+0.6 / -0.5).

### Control added after the results: free choice of a head, without steering
Not in the protocol. P chooses per task one of ten representations on the selection scores of two seeds; same scoring.

| Dataset | Labels | P, four heads | P, best representation per task | 54E, centroid | 54E, four heads, selected | 54E, preference and representation free | 54E selected - P heads | 54E selected - P with free representation | 54E both free - P free |
|---|---|---|---|---|---|---|---|---|---|
| TriFeature | 5-10 % | 61.6 | 71.5 | 62.8 | 70.0 | 76.2 | +8.3 (+8.6, +9.2, +7.2) | -1.5 (-1.6, -0.9, -2.2) | +4.7 (+5.0, +4.4, +4.6) |
| MM-IMDb | 5-10 % | 53.9 | 55.3 | 54.5 | 55.1 | 55.4 | +1.3 (+1.2, +1.3, +1.3) | -0.2 (-0.3, -0.3, +0.1) | +0.1 (-0.3, +0.1, +0.5) |
| MOSEI multitask, own pipeline | 5-10 % | 60.2 | 62.6 | 60.6 | 60.1 | 62.4 | -0.0 (-0.2, +0.2, -0.0) | -2.5 (-2.5, -2.6, -2.3) | -0.2 (-0.4, -0.2, -0.1) |
| MOSEI multitask, FactorCL pipeline | 5-10 % | 59.0 | 61.7 | 58.7 | 59.8 | 61.3 | +0.7 (+0.7, +0.4, +1.1) | -2.0 (-2.1, -2.0, -1.8) | -0.5 (-0.2, -0.6, -0.6) |
| MOSEI multitask, CoMM pipeline | 5-10 % | 59.9 | 61.8 | 60.7 | 61.3 | 62.8 | +1.4 (+1.2, +1.5, +1.4) | -0.5 (-0.3, -0.7, -0.6) | +0.9 (+1.1, +0.8, +0.9) |
| MOSEI sentiment, own pipeline | 5-10 % | 66.8 | 69.2 | 67.6 | 65.7 | 68.7 | -1.1 (-2.0, -0.3, -1.0) | -3.5 (-4.5, -3.0, -3.2) | -0.5 (-1.0, -0.1, -0.3) |
| MOSEI sentiment, FactorCL pipeline | 5-10 % | 63.9 | 65.6 | 62.2 | 62.7 | 63.6 | -1.2 (-1.4, -1.0, -1.1) | -2.9 (-2.9, -2.8, -3.0) | -2.0 (-1.6, -1.9, -2.5) |
| MOSEI sentiment, CoMM pipeline | 5-10 % | 65.4 | 68.3 | 66.8 | 67.4 | 68.6 | +2.0 (+1.7, +2.3, +1.9) | -0.9 (-1.2, -0.1, -1.3) | +0.3 (+0.5, +0.4, -0.1) |
| UR-FUNNY, own pipeline | 5-10 % | 60.8 | 61.2 | 61.0 | 61.1 | 60.5 | +0.3 (+0.3, -0.0, +0.5) | -0.1 (-0.2, -0.5, +0.4) | -0.7 (-0.6, -1.2, -0.3) |
| UR-FUNNY, FactorCL pipeline | 5-10 % | 57.0 | 57.5 | 57.1 | 58.5 | 58.4 | +1.4 (+2.2, +0.7, +1.5) | +0.9 (+1.0, +0.0, +1.8) | +0.8 (+1.2, -1.2, +2.5) |
| UR-FUNNY, CoMM pipeline | 5-10 % | 60.9 | 61.1 | 60.4 | 60.1 | 59.7 | -0.8 (+0.6, -1.4, -1.5) | -1.0 (-0.2, -1.7, -1.1) | -1.4 (-0.5, -2.0, -1.7) |
| MOSI, FactorCL pipeline | 5-10 % | 50.8 | 51.2 | 51.9 | 52.2 | 50.6 | +1.4 (+0.4, +1.2, +2.6) | +0.9 (+0.5, +0.8, +1.4) | -0.6 (-0.3, -0.4, -1.1) |
| MOSI, CoMM pipeline | 5-10 % | 53.6 | 53.4 | 53.9 | 53.8 | 58.0 | +0.2 (-2.2, +3.9, -1.1) | +0.4 (-2.1, +4.8, -1.5) | +4.6 (+4.3, +6.8, +2.9) |
| MUsTARD, FactorCL pipeline | 5-10 % | 53.0 | 55.5 | 54.6 | 55.2 | 55.7 | +2.2 (+0.9, +2.3, +3.3) | -0.3 (+0.1, -0.3, -0.6) | +0.3 (+0.7, -1.9, +2.0) |
| MUsTARD, CoMM pipeline | 5-10 % | 56.3 | 54.5 | 55.5 | 56.7 | 57.2 | +0.5 (+0.9, +0.2, +0.3) | +2.2 (-0.0, +0.5, +6.2) | +2.7 (+3.6, +0.9, +3.6) |
| TriFeature | 100 % | 78.7 | 82.5 | 78.4 | 82.3 | 83.9 | +3.6 (+2.7, +3.4, +4.7) | -0.2 (-0.9, -0.6, +1.0) | +1.5 (+0.7, +1.7, +2.0) |
| MM-IMDb | 100 % | 59.0 | 60.6 | 59.6 | 59.6 | 60.0 | +0.6 (+0.7, +0.9, +0.2) | -0.9 (-0.8, -0.8, -1.2) | -0.6 (-0.7, -0.4, -0.7) |
| MOSEI multitask, own pipeline | 100 % | 65.6 | 66.5 | 65.6 | 66.0 | 66.1 | +0.4 (+0.2, +0.7, +0.4) | -0.6 (-0.4, -0.6, -0.7) | -0.4 (-0.2, -0.4, -0.7) |
| MOSEI multitask, FactorCL pipeline | 100 % | 64.3 | 64.2 | 63.9 | 63.7 | 63.7 | -0.5 (-0.6, -0.7, -0.3) | -0.5 (-0.8, -0.7, +0.1) | -0.5 (-0.5, -0.8, -0.1) |
| MOSEI multitask, CoMM pipeline | 100 % | 64.9 | 65.7 | 65.8 | 65.6 | 65.5 | +0.6 (+0.1, +1.0, +0.9) | -0.1 (-0.3, +0.0, -0.1) | -0.2 (-0.4, -0.4, +0.1) |
| MOSEI sentiment, own pipeline | 100 % | 69.8 | 70.6 | 69.6 | 69.7 | 69.8 | -0.0 (-0.5, +0.5, -0.1) | -0.8 (-1.6, -0.1, -0.9) | -0.8 (-1.4, -0.1, -0.9) |
| MOSEI sentiment, FactorCL pipeline | 100 % | 66.9 | 67.1 | 65.2 | 65.4 | 65.7 | -1.6 (-1.7, -1.1, -2.0) | -1.8 (-1.5, -0.9, -2.9) | -1.5 (-1.0, -1.2, -2.2) |
| MOSEI sentiment, CoMM pipeline | 100 % | 67.8 | 68.9 | 69.7 | 69.8 | 69.7 | +2.0 (+1.6, +2.3, +2.2) | +0.9 (+0.6, +1.6, +0.6) | +0.8 (+0.7, +0.7, +0.9) |
| UR-FUNNY, own pipeline | 100 % | 63.1 | 62.5 | 62.9 | 64.0 | 62.9 | +0.9 (+1.3, +0.6, +0.8) | +1.5 (+1.3, +2.0, +1.2) | +0.4 (-1.5, +1.3, +1.4) |
| UR-FUNNY, FactorCL pipeline | 100 % | 60.7 | 60.1 | 60.9 | 60.5 | 59.2 | -0.3 (+1.5, +0.6, -2.9) | +0.3 (+0.8, +0.3, -0.1) | -1.0 (-0.1, -2.6, -0.2) |
| UR-FUNNY, CoMM pipeline | 100 % | 62.5 | 61.0 | 63.0 | 63.0 | 62.0 | +0.5 (+1.6, +0.7, -0.9) | +2.0 (+2.7, +1.8, +1.4) | +1.0 (+2.3, -0.3, +1.0) |
| MOSI, FactorCL pipeline | 100 % | 55.3 | 54.8 | 57.0 | 56.2 | 56.9 | +0.9 (+3.9, -0.8, -0.6) | +1.3 (+4.3, -0.8, +0.4) | +2.1 (+2.2, +1.7, +2.3) |
| MOSI, CoMM pipeline | 100 % | 58.7 | 58.9 | 60.9 | 61.1 | 62.1 | +2.4 (-1.2, +9.7, -1.2) | +2.2 (-2.5, +8.6, +0.5) | +3.3 (-2.6, +8.0, +4.4) |
| MUsTARD, FactorCL pipeline | 100 % | 51.9 | 56.3 | 52.4 | 52.2 | 53.5 | +0.3 (-0.7, +0.6, +0.8) | -4.2 (-0.7, -7.0, -4.9) | -2.8 (-4.9, -0.6, -2.9) |
| MUsTARD, CoMM pipeline | 100 % | 56.0 | 60.3 | 57.4 | 56.3 | 55.8 | +0.3 (+7.5, +1.3, -7.8) | -4.0 (-6.5, +3.2, -8.7) | -4.6 (-4.0, +4.2, -14.0) |

- TriFeature: P with a free head choice equals 54E on four heads. **The concatenation hides from P what its separate heads already contain.** With both free, 54E keeps +4.7 / +1.5 (three seeds each).
- Real data: 54E, both free, does not beat P reliably, except in the CoMM pipeline: MOSEI with few labels (+0.9, three seeds) and sentiment with all labels (+0.8). MOSI and MUsTARD also show positive cases in three seeds (up to +4.6), at scores near chance and with preferences that change with the seed.
- The paper needs this comparison: a reader will ask why not simply choose a head.

## Q6. Is there a task-specific effect once the common one is removed?
Diagnostic only. Figures 7, [table](tables/exp69_interaction.md).
- TriFeature 54E: yes, large (9.9 points, 82 % of the reproducible effect).
- MM-IMDb 54E: yes, small: 0.71 AP, correlation between seeds +0.48, p = 0.001. The common effect is larger (1.02).
- MOSEI 54E: about 0.5-0.65 points in the two official pipelines with few labels.
- So tasks do differ, reproducibly. The effect is too small to survive the noise of choosing a preference per task.

## Q7. What do the heads contain?
![Heads](figures/fig8_heads_few_labels.png)

**TriFeature** (true factors known; linear probes; [table](tables/exp69_heads.md)):

| Model | Labels | Test set | Centroid (P: only point) | Selected | Selected - centroid | Selected - P | Selected: shape; deformation; texture |
|---|---|---|---|---|---|---|---|
| P | 5-10 % | 3,000 held-out | 61.6 | – | – | – | 100.0; 55.8; 29.2 |
| P | 5-10 % | 200 test | 62.2 | – | – | – | 100.0; 58.0; 28.5 |
| A1 | 5-10 % | 3,000 held-out | 62.7 | 63.7 | +1.0 (+1.3, +1.3, +0.5) | +2.1 (+2.5, +1.9, +1.8) | 100.0; 57.8; 33.3 |
| A1 | 5-10 % | 200 test | 63.4 | 64.5 | +1.1 (+1.2, +1.5, +0.5) | +2.4 (+2.2, +2.6, +2.3) | 100.0; 60.3; 33.2 |
| 54E | 5-10 % | 3,000 held-out | 62.8 | 70.0 | +7.2 (+7.3, +7.9, +6.3) | +8.3 (+8.6, +9.2, +7.2) | 100.0; 62.5; 47.3 |
| 54E | 5-10 % | 200 test | 63.6 | 69.7 | +6.1 (+6.0, +6.1, +6.1) | +7.5 (+7.6, +8.3, +6.6) | 100.0; 62.8; 46.2 |
| P | 100 % | 3,000 held-out | 78.7 | – | – | – | 100.0; 76.6; 59.4 |
| P | 100 % | 200 test | 79.2 | – | – | – | 100.0; 78.2; 59.3 |
| A1 | 100 % | 3,000 held-out | 79.6 | 80.4 | +0.8 (+0.3, +1.8, +0.5) | +1.8 (+0.4, +1.8, +3.0) | 100.0; 76.0; 65.4 |
| A1 | 100 % | 200 test | 78.6 | 79.5 | +0.9 (-0.7, +1.0, +2.3) | +0.3 (+1.3, -1.3, +1.0) | 100.0; 74.5; 64.0 |
| 54E | 100 % | 3,000 held-out | 78.4 | 82.3 | +3.9 (+3.0, +3.8, +4.8) | +3.6 (+2.7, +3.4, +4.7) | 100.0; 79.1; 67.8 |
| 54E | 100 % | 200 test | 78.9 | 82.4 | +3.5 (+3.7, +1.8, +5.0) | +3.2 (+5.2, +1.2, +3.3) | 99.8; 78.8; 68.5 |

## Shape in the unique heads (linear probe, 3,000 held-out / 200 test; chance 10 %)

Nonlinear probes of the same models: Exp54 report.

| Model | Labels | Head | Centroid | R | U1 | U2 |
|---|---|---|---|---|---|---|
| P | 5-10 % | u1 | 35.8 / 37.9 | – | – | – |
| P | 5-10 % | u2 | 32.6 / 32.6 | – | – | – |
| A1 | 5-10 % | u1 | 37.2 / 38.6 | 49.3 / 50.1 | 34.7 / 36.0 | 34.9 / 37.1 |
| A1 | 5-10 % | u2 | 31.5 / 30.8 | 39.6 / 39.7 | 30.5 / 29.9 | 27.1 / 27.0 |
| 54E | 5-10 % | u1 | 41.7 / 43.4 | 91.9 / 92.3 | 28.7 / 29.7 | 54.0 / 55.6 |
| 54E | 5-10 % | u2 | 54.7 / 54.3 | 100.0 / 100.0 | 67.2 / 67.2 | 14.8 / 14.8 |
| P | 100 % | u1 | 72.5 / 73.8 | – | – | – |
| P | 100 % | u2 | 85.5 / 86.3 | – | – | – |
| A1 | 100 % | u1 | 72.7 / 76.3 | 85.6 / 86.8 | 68.4 / 70.8 | 69.1 / 69.5 |
| A1 | 100 % | u2 | 84.4 / 82.7 | 91.8 / 91.3 | 81.2 / 79.0 | 76.4 / 75.2 |
| 54E | 100 % | u1 | 78.1 / 79.7 | 97.5 / 98.0 | 57.2 / 59.5 | 78.1 / 77.3 |
| 54E | 100 % | u2 | 96.6 / 95.8 | 100.0 / 100.0 | 91.8 / 91.5 | 45.8 / 46.0 |


- 54E passes the head rule for the four heads: the preference changes intended minus unintended accuracy by +17 to +42 points. Mostly by removing the unwanted factor: the intended one gains 0 to 4 points with few labels.
- **Specialised is not disentangled.** At the centroid shape is read from u1 at 42 and from u2 at 55 with few labels (78 and 97 with all). Only u2 at U2 comes near chance with few labels (15), and it is back at 46 with all labels. No removal claim is possible.
- At U2 texture is read better from r2 (50) than from u2 (43): r2 also changes role with the preference.
- C1 and 54B (seed 42 only) have cleaner u2 at the centroid (14 and 41) but also shape at R (86 and 100).

**Real data:** contents are not identifiable. Indirect evidence: u1 - u2 follows raw vision - raw text over the tasks (54E: rank correlation 0.86-1.00 on MM-IMDb and MOSEI), and so does r1 - r2 (0.71-0.98). Heads carry their own modality; this says nothing about unique or shared. On MM-IMDb u1 loses 3.3 and u2 loses 3.7 when moving to their *own* vertex. Label tables of this kind are not a partial information decomposition.

## The five questions
1. **Is 54E sufficient?** No. It demonstrates the mechanism on TriFeature. On real data it gives a stable span on MM-IMDb, without useful gain per task.
2. **Strongest real evidence?** MM-IMDb (stable regions, small reproducible genre-specific effect), then MOSEI in the CoMM pipeline with few labels. UR-FUNNY, MOSI and MUsTARD should not carry the claim.
3. **A1 or 54E on four heads?** TriFeature: 54E (+6.3 / +1.8). Real data: equal performance; 54E has the wider span, A1 the more stable choices on MM-IMDb and the better upward part. 54E is not better, only no longer worse.
4. **What limits us?** In this order:
   - *Encoder steering.* The dependence exists but goes in the wrong direction: movement without gain, and own vertices that lose information.
   - *Collateral damage.* The penalty cancels at the centroid, yet at the centroid 54E's encoders are below A1: MM-IMDb -4.5 / -2.3, TriFeature -1.9 / -1.5, MOSEI -0.5 to -1.5 (three seeds). The damage comes from what the other preferences do to shared parameters.
   - *Task demand.* Even the best preference on test is 1.1 AP above the centroid on MM-IMDb. Better selection cannot find what is not there.
   - *Accessibility* explains the difference between heads and encoders. *Selection* is not the bottleneck. *Disentanglement* is incomplete on TriFeature and unknown on real data.
5. **What must change next?** Remove information only through parameters that depend on the preference, so that the centroid and suitable preferences are not degraded (Exp70), and judge it by the *upward* part of the span. Exp71 has a weaker case: gradients restricted to the heads cannot steer the encoder. Design and costs: `steer_v2/exp70_adapter_removal/EXP70_71_design_removal_through_the_adapters_only_or_through_the_heads_only.md`. Neither has been launched.

## Limits and deviations
- The representation was chosen after seeing MM-IMDb scores; comparisons between representations are exploratory.
- The best baseline is chosen on test per budget: strict for us. FactorCL-SUP uses labels and is not counted.
- Intervals cover genres or test samples, not seeds; three seeds only. Many comparisons: isolated successes (UR-FUNNY FactorCL few labels, MUsTARD A1 all labels) coincide with unstable preferences and are not confirmations.
- MOSEI runs before Exp53 excluded (length leak). Our SimCLR has no shared heads: six evaluations do not exist. 54B and C1: seed 42 only. MOSEI vision adds little to text (Exp65), so a weak test of steering.
- Reused scores were recomputed on a sample of cells: 0 difference.

Figures: 1 seeds and consensus, 2 A1 and 54E landscapes, 3 stability, 4 performance and span, 5 label efficiency, 6 selection policies, 7 task-preference effect, 8 heads, 9 summary (`figures/`, PNG and PDF).
