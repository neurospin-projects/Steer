# EXP67 report: on MM-IMDb the spans of 54E are reproducible but common to all genres, and the penalty costs accuracy

Seeds 42, 43, 44; 27 trainings and 28 evaluations, none failed. Rules frozen in [EXP67_PROTOCOL.md](EXP67_PROTOCOL.md) before any trained model was scored. P = plain, no steering. A1 = conditioning with adapters. 54E = A1 + variance penalty. Modality 1 = poster, modality 2 = plot.

## Answer
**Can one 54E model serve different genres with different preference regions, chosen reliably from few labels? Not at a useful size on this dataset.**
- The regions can be chosen reliably with few labels, and 54E responds to the preference more than A1.
- But almost the same region suits every genre: one common preference does as well as one per genre.
- 54E at its selected preference stays below CoMM and about 1 point below P with the same representation. The penalty costs more than the preference gives back.
- A1, without the penalty, is level with CoMM.

## Prespecified criteria for 54E

| Criterion | All labels | 5 and 10 % of the labels |
|---|---|---|
| 1. Competitive: AP at most 1 below CoMM, and macro-F1 at most 1 below | **Fails**: AP −1.2 (−1.8, −1.3, −0.4); macro-F1 passes (53.5 against 53.7) | **Fails**: AP −1.6 (−1.5, −2.1, −1.2) |
| 2. Reproducible span ≥ 1, positive in 3 seeds, above A1, ≥ 1 above the centroid | **Passes**: +2.0 (A1 +0.8), of which +1.1 above the centroid | **Passes**: +4.6 (A1 +1.1), of which +3.4 above |
| 3. A genre's own preference beats those of the other genres by ≥ 1 | **Fails**: +0.2 (+0.1, +0.2, +0.3) | **Fails**: +0.3 (+0.2, +0.2, +0.5) |
| 4. Stable: rank correlation > 0.5 and regional consensus for half of the genres | **Fails narrowly**: 0.46; 20 of 23 genres | **Passes**: 0.77; 19 of 19 genres |

Criterion 2 needs care: the gain over the centroid is large because the centroid of 54E is poor (1.9 points below P with all labels, 4.3 with few), not because the selected point is good.

## Official benchmark (released CoMM probe, all labels)

| Method | Weighted-F1 | Macro-F1 |
|---|---|---|
| CoMM, published | 61.48 | 54.63 |
| CoMM, our run, best epoch on test (released rule) | 60.95 ± 0.07 | 53.80 ± 0.33 |
| CoMM, our run, best epoch on validation (strict) | 60.84 ± 0.17 | 53.70 ± 0.27 |
| Raw CLIP features, poster + plot joined (no training) | 60.80 | 53.99 |
| SimCLR | **61.89 ± 0.08** | **55.52 ± 0.20** |
| FactorCL (our extension) | 61.01 ± 0.22 | 53.11 ± 0.12 |
| P | 60.39 ± 0.19 | 53.62 ± 0.09 |
| A1, centroid | 60.69 ± 0.25 | 54.26 ± 0.23 |
| A1, one preference per genre (V1) | 60.98 ± 0.09 | 54.51 ± 0.28 |
| 54E, centroid | 60.30 ± 0.53 | 53.01 ± 1.09 |
| 54E, one preference per genre (V1) | 60.38 ± 0.11 | 53.53 ± 0.22 |

- Our CoMM runs are 0.5 (weighted) and 0.8 (macro) below the published values. Choosing the epoch on test changes little (0.1).
- **Joined frozen CLIP features equal our CoMM runs.** This benchmark separates methods poorly.
- SimCLR, trained separately on each modality, is the best method here. No cross-modal objective beats it on this probe.

## Same representation for every method (not prespecified)
In the prespecified tables the baselines choose their representation on validation, per genre. This choice costs P 0.7 points, so it flatters A1. With joined encoders for all (CoMM: fused + single modalities), mean AP:

| Method | 5 % | 10 % | 25 % | 100 % |
|---|---|---|---|---|
| Raw CLIP | 51.5 | 53.9 | 56.2 | 59.9 |
| SimCLR | 53.7 | 56.2 | 58.1 | 61.4 |
| CoMM | 55.1 | 57.1 | 58.9 | 61.7 |
| P | 54.1 | 56.1 | 57.8 | 61.0 |
| A1, centroid | 54.2 | 56.5 | 58.2 | 61.4 |
| A1, one preference per genre | 54.7 | 56.9 | 58.7 | 61.7 |
| 54E, centroid | 49.0 | 52.7 | 55.4 | 59.1 |
| 54E, one preference per genre | 52.7 | 55.3 | 57.2 | 60.2 |
| 54E, one common preference | 52.5 | 54.9 | 57.3 | 60.5 |

- Conditioning (A1 − P): +0.4 (+0.3, +0.2, +0.6) with all labels, +0.2 with few. The +1.1 of the prespecified table is mostly the representation choice of P.
- Penalty (54E − A1, centroid): **−2.3** (−3.5, −1.4, −2.1) with all labels, **−4.5** (−5.6, −3.5, −4.4) with few.

## Do genres want different regions?
The dataset does offer the contrast: raw poster beats raw plot by 37 points for animation, and loses by 26 for music ([figure 3](figures/fig3_complementarity.png)).

- **The response is mostly common.** For 54E with few labels, the reproducible effect of the preference is 1.5 points (SD) common to all genres and 0.95 specific to a genre. The transfer matrix has no diagonal ([figure 5](figures/fig5_transfer.png)).
- **A small specific part is real (found after seeing the results).** With few labels, genres line up along the R–U2 edge by the modality they need. The contrast is AP at (R .75, U2 .25) minus AP at (R .25, U2 .75), correlated with the poster advantage: A1 +0.74, +0.78, +0.76 in the three seeds; 54E +0.51, +0.37, +0.56. For A1, plot genres gain 1.5 points toward U2 and poster genres are indifferent; for 54E, poster genres gain 1.1 toward R and plot genres 0.8 toward U2. With all labels it is not significant.
- **U1 does not serve the poster genres.** The poster encoder of 54E is best at R, not at U1 (AP of h1 with 5 % of the labels, 23 genres: R 40.9, centroid 35.5, U1 32.8). Hypothesis, not tested: the genre content of the poster is largely what the plot also tells, and the penalty at U1 removes that shared part.

## Preference selection
- Left-out-seed AP of 54E, all labels: centroid 59.1, V1 60.2, regional 60.2, smallest mean regret 60.2, smallest worst regret 60.2, own validation 60.3, common preference 60.5, chosen on test 61.4 (upper bound).
- The regional consensus is not better than V1. It describes agreement: with few labels 3 genres exact, 10 neighbourhood, 6 region, none in disagreement; with all labels 1, 7, 12, 1 flat and 2 in disagreement.
- Statistical tolerance (secondary, bootstrap over validation films): 1.8 points for 54E, against 1.55 for V1; same conclusions (+1.2 over the centroid).
- One preference per genre needs 7 to 10 encoder passes per film.

## Shared reference
Valid here, unlike on UR-FUNNY and MUsTARD: the R specialist finds the right plot among 32 in 32 % of cases (chance 3 %), with no part due to sequence length (seed 42, held-out films). Weak shared learning does not explain the result.

## Limits
- Joined encoders were fixed in advance for the steering analysis. At the centroid, the four heads of 54E do better on the official probe (61.19 / 54.06) than its encoders (60.30 / 53.01).
- Genres with fewer than 20 labelled positives in a subset are excluded at that budget: film-noir, short, sport and western at 5 %, film-noir at 10 %.
- Frozen CLIP features already carry most of the genre information. A result with trained backbones could differ.
- Sections marked "not prespecified" or "after seeing the results" are exploratory.

## Files
Tables A–E: [tables/exp67.md](tables/exp67.md). Same representation: [tables/fixedrep.md](tables/fixedrep.md). Later checks: [tables/posthoc.md](tables/posthoc.md). Tolerance: [tables/tolerance.md](tables/tolerance.md). Screening: [tables/screening.md](tables/screening.md). Figures: [simplex, all labels](figures/fig1_simplex_all_labels.png), [simplex, few labels](figures/fig1_simplex_few_labels.png), [validation landscapes](figures/fig2_validation_landscapes.png), [complementarity](figures/fig3_complementarity.png), [specific against common](figures/fig4_specific_vs_common.png), [transfer](figures/fig5_transfer.png), [label efficiency](figures/fig6_label_efficiency.png), [stability](figures/fig7_stability.png).
