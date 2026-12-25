# EXP67B, part A: the seeds agree on regions of preferences, above chance, but rarely on the exact point

Complement to EXP67 (its results and verdicts are unchanged). Existing models A1 and 54E, seeds 42, 43, 44, MM-IMDb, no training. Rules: `EXP67B_PROTOCOL.md`, written after the Exp67 results were known, so **exploratory**. All tables (four budgets, two models): `tables/stability.md`. Preferences are R/U1/U2 in %.

## Answer

- One pretrained 54E model does offer a family of representations from which genres select reproducibly **with few labels**: picks, regions and rankings agree between independently trained seeds more than under each chance model.
- With all labels the agreement of 54E is weaker: rankings and regions still beat chance, the number of genres accepted by three seeds does not.
- Exact agreement is rare: 3 of 19 genres (54E, few labels), 1 of 23 (all labels).
- Most of the gain over the centroid is common to all genres and comes from a weak centroid, not from genre-specific choices (part B).

## The seven questions

| | 54E, 5-10 % (19 genres) | 54E, 100 % (23) | A1, 5-10 % (19) | A1, 100 % (23) |
|---|---|---|---|---|
| 1. Same pick in 3 seeds | 3: family, action, thriller | 1: music | 1: war | 2: comedy, sport |
| 2. V1 consensus accepted by 3 seeds | 14 | 12 | 19 (6 on flat landscapes) | 22 (3 flat) |
| 3. Regional consensus | 19 | 20 | 11 | 17 |
| No meaningful agreement | 0 | 2: sport, western | 0 | 0 |
| Flat landscape | 0 | 0 | 6 | 3 |
| Accepted by the left-out seed | 70 % of cases | 49 % | 95 % | 87 % |
| 4. Above the centroid in the 3 left-out seeds | 18 (all by at least 1 point) | 13 (11) | 14 (5) | 13 (3) |
| 5. Rank correlation, observed / turned simplex | 0.77 / 0.05 | 0.46 / 0.08 | 0.61 / 0.01 | 0.61 / 0.03 |
| 7. Rank correlation without the common effect, observed / chance | 0.55 / 0.01 | 0.35 / 0.01 | 0.61 / 0.06 | 0.32 / 0.01 |

1. **Exact agreement** is rare, but more frequent than chance for 54E with few labels (0.1 genre expected under random order).
2. **Three-seed acceptance**, 54E with few labels: the three exact genres plus adventure, animation, comedy, crime, documentary, drama, fantasy, horror, mystery, sci-fi and war. A1 accepts more, partly because its landscapes are flat: acceptance alone is not evidence.
3. **Regional agreement**: every genre for 54E with few labels. A shared dominant component exists in 15 of 19 genres: R for action, adventure, comedy, crime, family, horror, musical, mystery, romance, thriller; U2 for biography, documentary, music, sci-fi, war. No genre shares U1.
4. **Improvement over the centroid** on the left-out seed (preference chosen by the two others, V1): 54E +3.3 (+4.2, +2.3, +3.4) with few labels, +1.1 (+1.7, +0.6, +1.0) with all; A1 +0.6 and +0.3. Averaging the 16 preferences, without any choice, already gives +1.0 for 54E with few labels: its centroid is a weak reference.
5. **Chance**: with few labels every agreement measure beats the random order, except the single exact pick of A1 (p = 0.08). The stricter test turns or mirrors each seed's simplex and keeps its smoothness and neighbours. The true orientation is the best of the 36 for rank correlation, overlap and distance in both models (p = 0.028, the smallest possible). Exceptions: three-seed acceptance of 54E (few labels p = 0.056, all labels 0.17) and its exact picks with all labels (0.19); for A1 with all labels, overlap (0.11), three-seed acceptance (0.08) and exact picks (0.056).
6. **Generalisation to a new seed**: yes for the gain, partly for the exact region. A left-out 54E seed accepts the preference of the two others in 70 % of the cases with few labels, 49 % with all.
7. **After removing the common effect**: the agreement stays far above chance in both models at every budget (p ≤ 0.001 for the rank correlation).

## Which genres drive the 0.77

Every genre contributes: from 0.56 (documentary) to 0.95 (action). Highest: action 0.95, family 0.92, romance 0.89, biography 0.85, thriller 0.83. Lowest: documentary 0.56, adventure 0.60, comedy 0.65, history 0.67, mystery 0.68.

## Selection strategies on the left-out seed (AP against its centroid)

| | Independent (own selection scores) | V1 | Regional | Mean of the 16 preferences |
|---|---|---|---|---|
| 54E, 5-10 % | +3.5 | +3.3 | +3.3 | +1.0 |
| 54E, 100 % | +1.2 | +1.1 | +1.1 | +0.3 |
| A1, 5-10 % | +0.5 | +0.6 | +0.5 | -0.0 |
| A1, 100 % | +0.3 | +0.3 | +0.2 | -0.1 |

The three strategies are equivalent. The regional consensus brings no accuracy.

## Limits

- Three seeds: the strict chance test cannot give p below 0.028.
- The seeds share their labelled films. Part B repeats the test with disjoint films: the genre-specific effect still reproduces.
- The regional procedure uses a tolerance 1.22 times that of V1 (sample instead of population SD). It was frozen that way and is unchanged; the acceptance counts above use the V1 tolerance.

## Figures

- `fig8_picks_*`: picks of the three seeds, acceptable regions, V1 and regional consensus, per genre.
- `fig9_agreement_against_chance`: observed agreement and chance.
- `fig10_heatmaps_*`: genre by preference, raw and without the common effect.

![](figures/fig8_picks_54E_few_labels.png)
![](figures/fig9_agreement_against_chance.png)
