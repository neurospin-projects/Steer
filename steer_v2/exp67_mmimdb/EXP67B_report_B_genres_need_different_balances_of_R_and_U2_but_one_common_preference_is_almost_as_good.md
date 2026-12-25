# EXP67B, part B: genres do prefer different balances of R and U2, but one common preference is almost as good

Complement to EXP67 (results and verdicts unchanged). Existing models A1 and 54E, seeds 42, 43, 44, no training. Rules and groups frozen in `EXP67B_PROTOCOL.md` before the comparisons, after the Exp67 results were known: **exploratory**. All tables: `tables/taskdep.md`.

## Answer

| Question | Answer |
|---|---|
| General preference effect? | Yes, and it is the largest one: 1.54 points for 54E with few labels |
| Task-dependent effect? | Yes, real and reproducible on new films and a new seed: 0.95 points for 54E, 0.44 for A1 |
| Semantic alignment? | Partly. Plot-dominant genres move toward U2, poster-dominant genres toward **R, not U1** |
| Practical gain over one common preference? | Small for 54E with few labels (+0.4 per group), none for A1, none with all labels |
| Competitive? | No for 54E: P stays above it at every budget, whatever the selection |

The earlier observation stands: choosing with another genre's preference costs only about 0.3 points.

## 1. What the genres need (raw frozen CLIP features, validation split)

- Poster-dominant (advantage of at least 5 points): animation, film-noir, family, horror, comedy, action, musical, thriller.
- Balanced: adventure, drama, romance, fantasy, history, mystery, crime.
- Plot-dominant: short, sport, sci-fi, western, war, biography, music, documentary.
- With few labels film-noir, short, sport and western have too few positives, which leaves 7, 7 and 5 genres.

These are predictive diagnostics, not amounts of unique or shared information.

## 2. The preference follows the requirement, along R-U2

Rank correlation over genres with the poster − plot advantage (seeds 42, 43, 44; p from permuted genres, not corrected for the number of tests):

| | 54E, 5-10 % | 54E, 100 % | A1, 5-10 % | A1, 100 % |
|---|---|---|---|---|
| Selected λ_R | +0.48 (+0.39, +0.21, +0.83), p 0.005 | +0.25, p 0.08 | +0.43 (+0.44, +0.63, +0.23), p 0.02 | +0.28, p 0.05 |
| Selected λ_U1 | +0.05, p 0.75 | -0.03, p 0.83 | +0.15, p 0.41 | -0.14, p 0.39 |
| Selected λ_U2 | -0.50 (-0.47, -0.27, -0.75), p 0.003 | -0.22, p 0.09 | -0.52 (-0.51, -0.59, -0.47), p 0.004 | -0.12, p 0.49 |
| Test AP, slope from U2 to R over the 16 points | +0.67, p < 0.001 | +0.55, p 0.002 | +0.74, p < 0.001 | +0.43, p 0.02 |
| Test AP, slope from U2 to U1 | +0.17, p 0.40 | +0.37, p 0.03 | +0.64, p < 0.001 | +0.40, p 0.03 |

- The correlation of 0.74 to 0.78 reported for A1 in EXP67 used test AP at 75/0/25 minus 25/0/75 and the raw test advantage. With the validation advantage it stays: +0.76 on test films, +0.60 on the selection films.
- Poster-dominant genres do not move toward U1 (one exception: musical, A1 with all labels). In A1 the U1 side does help them relative to U2; in 54E with few labels it does not, which fits the low quality of the 54E vision encoder at U1.

## 3. The genre-specific effect is real (double centering)

| | 54E, 5-10 % | 54E, 100 % | A1, 5-10 % | A1, 100 % |
|---|---|---|---|---|
| Common preference effect, reproducible SD (points) | 1.54 | 0.79 | 0.42 | 0.38 |
| Genre-by-preference effect, reproducible SD | 0.95 | 0.59 | 0.44 | 0.33 |
| Correlation between one seed on selection films and another seed on test films | +0.33 | +0.23 | +0.58 | +0.23 |
| Same, genres matched at random | -0.00 | +0.01 | +0.04 | +0.01 |
| Gain from this effect alone on the left-out seed | +0.92 (+0.71, +0.92, +1.12) | +0.54 (+0.39, +0.61, +0.63) | +0.45 (+0.52, +0.43, +0.41) | +0.18 (+0.23, +0.25, +0.07) |
| Main axis of the effect against the poster − plot advantage | +0.85 | +0.66 | +0.84 | +0.61 |

All correlations and gains beat chance (p ≤ 0.02). The main axis opposes R to U2: it is the requirement of the genres.
In A1 the genre-specific part is as large as the common one; the penalty of 54E doubles it, but raises the common part almost four times.

## 4. Preferences moved between groups (54E, few labels, AP against the centroid)

Preference chosen without the evaluated genre and seed.

| Evaluated group | Poster-selected | Balanced-selected | Plot-selected | Common |
|---|---|---|---|---|
| Poster-dominant | **+4.0** | +4.0 | +2.8 | +3.3 |
| Balanced | +2.6 | **+3.0** | +2.6 | +2.7 |
| Plot-dominant | +2.2 | +2.9 | **+3.1** | +2.9 |

- Own group against the opposite group: +1.1 (+1.1, +0.6, +1.6), random groups 0.0, p = 0.005. A1: +0.3, p = 0.015.
- With all labels the advantage disappears (54E +0.1, p = 0.38; A1 -0.1).

## 5. Practical comparison (left-out seed, AP; difference with one common preference, 95 % interval over genres)

| | 54E, 5-10 % | 54E, 100 % | A1, 5-10 % | A1, 100 % |
|---|---|---|---|---|
| Common preference | 54.15 | 60.46 | 56.20 | 61.81 |
| Centroid | -3.06 (-3.59, -2.50) | -1.37 (-1.82, -0.94) | -0.63 (-0.93, -0.34) | -0.39 (-0.55, -0.24) |
| R | -0.94 (-1.69, -0.20) | -1.43 (-2.11, -0.78) | -1.07 (-1.67, -0.53) | -0.99 (-1.36, -0.65) |
| One per requirement group | **+0.37 (+0.12, +0.63)** | -0.21 (-0.47, +0.02) | +0.01 (-0.07, +0.11) | -0.05 (-0.10, -0.01) |
| One per genre, V1 | +0.21 (-0.06, +0.49) | -0.26 (-0.63, +0.06) | -0.04 (-0.20, +0.10) | -0.13 (-0.24, -0.02) |
| One per genre, regional | +0.25 (-0.06, +0.54) | -0.30 (-0.79, +0.12) | -0.10 (-0.31, +0.05) | -0.14 (-0.27, -0.01) |
| P (plain, no steering) | +1.20 (+0.39, +2.07) | +0.57 (+0.13, +1.04) | -0.85 (-1.37, -0.37) | -0.77 (-1.10, -0.46) |

- The group gain of 54E comes mainly from seed 42 (+0.96, +0.00, +0.16). AUROC (+0.14) and F1 (+0.42) agree with it.
- A real effect of 0.9 points brings only 0.2 to 0.4 in practice. The likely reason is selection noise: the choice per genre rests on few films, the common one on all genres.

## What can and cannot be claimed

- **Can:** one pretrained model contains reproducible, task-dependent preferences, and their order follows what each genre needs from the poster and the plot, on new films and a new seed.
- **Cannot:** that the vision-unique vertex serves poster genres; that each genre needs its own preference in practice; that 54E is competitive.
- A1 already shows this alignment without the variance penalty, and stays above P. This is what Exp68 tests with weaker penalties.

## Figures

`fig10` heatmaps, `fig11` group landscapes and picks, `fig12` transfer matrix, `fig13` requirement against preference, `fig14` reproducibility of the genre-specific effect.

![](figures/fig11_groups_few_labels.png)
![](figures/fig12_transfer.png)
![](figures/fig13_requirement_against_preference.png)
