# Exp85: five preferences per update keep the steering of 54E at half the training time

A1 and 54E were retrained with 5 random preferences per update instead of all 15. Everything else is unchanged. Protocol: `EXP85_PROTOCOL.md`, committed before the runs.

## Answer

- **54E: no loss of steering.** At 100 % of the labels, both steering and reproducibility are established on 26 of 61 task rows with 15 preferences and on 26 of 61 with 5. Mean span 3.4 and 3.2 points; mean rank correlation between seeds 0.42 and 0.41.
- **54E: same score at the selected preference.** 55 of 61 rows level, 3 better, 3 worse, mean difference −0.0.
- **54E: a cost at the centroid on TriFeature.** Texture −5.2 [−6.3, −4.1] and deformation −1.8 [−2.7, −1.0], in all three seeds.
- **A1: steering, already weak, gets weaker.** Both criteria hold on 13 rows instead of 19; mean span 0.7 instead of 1.3. Scores are level on 53 of 61 rows at the selected preference (4 better, 4 worse).
- **Time:** 46 GPU-hours instead of 93.
- **It changes no conclusion of Exp78.** 54E still does not beat P on its best representation (3 better, 37 level, 21 worse; with 15: 4, 36, 21).

"Level" means that no difference was established. It is not a proof of equality: no equivalence margin was fixed in advance. The 61 rows are not independent (23 MM-IMDb genres and their summaries, the MOSEI tasks in three pipelines), and the word better or worse is not corrected for the number of comparisons.

![5 against 15](figures/fig1_five_against_fifteen.png)

Each point is one task, 100 % of the labels. On the diagonal, 5 and 15 preferences are equal.

## By dataset, 54E, 100 % of the labels

| Dataset | Rows | Centroid, 5 − 15 | Selected, 5 − 15 | Span, 15 → 5 | Rank corr., 15 → 5 | Both criteria, 15 → 5 |
|---|---|---|---|---|---|---|
| TriFeature | 3 | −2.4 | −0.9 | 28.7 → 30.0 | 0.95 → 0.95 | 3 → 3 |
| MM-IMDb | 26 | +0.1 | +0.1 | 2.7 → 2.1 | 0.57 → 0.53 | 18 → 14 |
| AV-MNIST | 1 | −0.0 | +0.1 | 2.0 → 1.6 | 0.67 → 0.72 | 1 → 1 |
| MOSEI, 7 tasks, three pipelines | 21 | −0.4 | −0.1 | 1.4 → 1.6 | 0.25 → 0.29 | 3 → 6 |
| MOSEI non-neutral, three pipelines | 3 | −0.2 | −0.1 | 3.1 → 3.3 | 0.42 → 0.39 | 1 → 1 |
| UR-FUNNY, three pipelines | 3 | −0.1 | −0.7 | 0.5 → 0.9 | 0.19 → 0.23 | 0 → 1 |
| MOSI, two pipelines | 2 | −1.6 | −0.7 | 2.4 → 0.3 | 0.19 → −0.07 | 0 → 0 |
| MUsTARD, two pipelines | 2 | +2.3 | +2.5 | 1.3 → 2.0 | −0.05 → −0.04 | 0 → 0 |

The equal total (26 and 26) hides a small move: MM-IMDb loses 4 rows, MOSEI and UR-FUNNY gain 4. These rows have spans of a few points, near the limit of the criteria, so single rows should not be read. MOSI and MUsTARD are too small to separate anything.

With 5–10 % of the labels the picture is the same: both criteria on 28 of 55 rows with 15 and with 5, mean span 3.8 and 3.8. At the selected preference 5 rows are better, 41 level and 9 worse, mean −0.1; the clearest loss is TriFeature deformation, −2.2 [−2.7, −1.8].

## TriFeature, both test sets

Four heads, linear probe, 100 % of the labels, mean of three seeds: centroid / selected / span.

| Factor | Test set | 54E, 15 | 54E, 5 | A1, 15 | A1, 5 |
|---|---|---|---|---|---|
| shape | held-out 3,000 | 100.0 / 100.0 / 5.3 | 99.9 / 99.8 / 7.0 | 100.0 / 100.0 / 0.0 | 100.0 / 100.0 / 0.0 |
| shape | test 200 | 100.0 / 99.8 / 5.5 | 100.0 / 100.0 / 6.7 | 100.0 / 100.0 / 0.0 | 100.0 / 100.0 / 0.0 |
| deformation | held-out 3,000 | 75.7 / 79.1 / 41.9 | 73.8 / 78.0 / 37.8 | 76.8 / 76.0 / 1.6 | 75.4 / 75.9 / 5.3 |
| deformation | test 200 | 76.5 / 78.8 / 38.8 | 75.0 / 77.3 / 37.3 | 76.0 / 74.5 / −0.5 | 77.5 / 77.0 / 6.3 |
| texture | held-out 3,000 | 59.5 / 67.8 / 39.0 | 54.2 / 66.5 / 45.2 | 62.0 / 65.4 / 7.5 | 60.3 / 62.2 / 8.7 |
| texture | test 200 | 60.2 / 68.5 / 38.3 | 51.8 / 65.7 / 41.7 | 59.8 / 64.0 / 9.5 | 57.7 / 60.5 / 8.2 |

![TriFeature by preference](figures/fig2_trifeature_by_preference.png)

Mean and range of three seeds. The order of the preferences is the same for each factor. The V1 choice for 54E moves by one grid step or less: 25/75/0 → U1 for deformation, 25/0/75 → U2 for texture, so with 5 preferences it lands on the expected vertex for both.

**Shape in the unique heads** (54E, linear, held-out / test 200; chance 6.7):

| Head | Preferences per update | C | R | U1 | U2 |
|---|---|---|---|---|---|
| u1 | 15 | 78 / 80 | 98 / 98 | 57 / 60 | 78 / 77 |
| u1 | 5 | 80 / 81 | 96 / 97 | 59 / 57 | 77 / 78 |
| u2 | 15 | 97 / 96 | 100 / 100 | 92 / 92 | 46 / 46 |
| u2 | 5 | 96 / 97 | 100 / 100 | 95 / 94 | 50 / 50 |

Shape stays in the unique heads exactly as before: 5 preferences neither solve nor worsen this.

## The announced risk

In Exp27h, 5 random preferences lost 9 points on deformation and 10 on texture, with one unique factor failing in each seed. This does not happen here: no seed fails. At the selected preference the losses are 1.1 and 1.3 points on the held-out images. The part that remains is the centroid, where texture loses 3.8 to 7.1 points depending on the seed. Two explanations are possible and this experiment cannot separate them: each run sees a third of the preference evaluations, or the random draw itself adds noise to the update.

## AV-MNIST training check

The three 54E runs fail the same check as with 15 preferences: the unique loss of the first modality, on new recordings, ends higher than at the first validation (0.37 → 0.61, 0.37 → 0.60, 0.39 → 0.46). The runs are kept, as before. 5 preferences do not correct this.

## Against the baselines, 100 % of the labels

Rows better / level / worse, selected preference on the four heads against each baseline on its own best representation.

| Against | A1, 15 | A1, 5 | 54E, 15 | 54E, 5 |
|---|---|---|---|---|
| P (plain, no steering), best representation | 6 / 43 / 12 | 3 / 41 / 17 | 4 / 36 / 21 | 3 / 37 / 21 |
| P, four heads | 23 / 38 / 0 | 21 / 40 / 0 | 14 / 44 / 3 | 17 / 40 / 4 |
| SimCLR | 4 / 41 / 16 | 4 / 39 / 18 | 4 / 36 / 21 | 3 / 37 / 21 |
| FactorCL | 10 / 33 / 7 | 8 / 37 / 5 | 7 / 31 / 12 | 7 / 33 / 10 |
| CoMM | 14 / 33 / 3 | 14 / 33 / 3 | 13 / 34 / 3 | 8 / 38 / 4 |
| CLIP-style | 26 / 29 / 6 | 28 / 28 / 5 | 27 / 25 / 9 | 26 / 27 / 8 |
| GMC | 30 / 31 / 0 | 27 / 32 / 2 | 28 / 29 / 4 | 25 / 32 / 4 |

54E is better than CoMM on 8 rows instead of 13; the rows that move had small differences (0.4 to 3.3 points). FactorCL has no score in the CoMM pipeline and CoMM none in the FactorCL pipeline, so each has 50 rows instead of 61.

## Recommendation

- Use 5 preferences for new 54E experiments: same steering, half the time.
- Keep the 15-preference runs as the main results of the paper. They are complete, they have the better centroid on TriFeature, and changing now would mean choosing the setting after seeing the scores. Report 5 preferences as a robustness and cost result.
- For A1, keep 15.

## Notes

- 78 trainings on 13 dataset and pipeline pairs. The protocol says 72 and 12: a counting error, the list of runs is the same.
- The 15-preference scores used here were checked against the Exp78 files: 66 of 66 tables identical.
- Not analysed: effective rank, encoder-only results (they are in `tables/json`), losses at the 16 preferences.

Tables: 1 level, 2 steering, 3 baselines, 4 TriFeature heads, 5 training time, 6 both test sets.
