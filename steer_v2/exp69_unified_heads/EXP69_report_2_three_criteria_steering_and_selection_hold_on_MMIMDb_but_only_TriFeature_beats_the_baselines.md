# EXP69, second report: the three criteria on every dataset

2026-12-25. Rules: `EXP69_PROTOCOL_2_three_criteria.md`, frozen before the MOSEI scores without neutral samples, the general MM-IMDb benchmark and the verdicts were computed. No network was trained. Seeds 42, 43, 44; 16 preferences; four heads [r1, u1, r2, u2]. The first Exp69 report stays valid.

**What is new and what is a re-reading.** The test scores of TriFeature, MM-IMDb (per genre), MOSEI with neutral samples, UR-FUNNY, MOSI and MUsTARD were known before the rules were written. For them this report is a re-reading. The four heads were chosen as main representation after the exploratory Exp68B. The highlighted genres and emotions were also chosen after exploratory results; all tasks are in the tables.

## Answers
1. **Can we steer performance?** Yes on TriFeature (spans of 5 to 46 points) and on MM-IMDb (18 of 19 genres with few labels, 19 of 23 with all, about 3 to 7 points). Partly on MOSEI, depending on the pipeline. Not shown on UR-FUNNY and MUsTARD.
2. **Can we choose the preference on validation data, reproducibly?** Yes on TriFeature and MM-IMDb (15 of 19 and 15 of 23 genres; rank correlation 0.92 for the general benchmark). On MOSEI only in the CoMM pipeline.
3. **Is it better than the baselines?** Only on TriFeature, and there P with a free choice of head per task is as good. On MM-IMDb it is better than P, CoMM, FactorCL, CLIP-style and the input features on weighted F1, but SimCLR is better by 0.5 points. On MOSEI the frozen input features are better than every trained model.
4. **Which real dataset shows all three?** None, with 54E and the four heads.

## Main results
Selected = preference chosen on two seeds, scored on the third.

| Benchmark | Labels | P best | SimCLR | CLIP-style | FactorCL | CoMM | Input features | 54E centroid | 54E selected | Against the strongest | Rank corr. | Span |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature, mean of 3 factors | 5-10 % | 61.6 | 50.2 | 43.4 | 55.7 | 51.8 | – | 62.8 | **70.0** | **+8.3** [+8.0, +8.6] | 0.96 | 31.5 |
| TriFeature, mean of 3 factors | 100 % | 78.7 | 72.0 | 51.1 | 72.0 | 72.3 | – | 78.4 | **82.3** | **+3.6** [+3.1, +4.1] | 0.95 | 28.7 |
| MM-IMDb, weighted F1 | 100 % | 60.4 | **61.9** | 60.3 | 61.0 | 60.8 | 60.8 | 61.2 | 61.4 | -0.5 [-0.8, -0.1] | 0.92 | 2.6 |
| MM-IMDb, macro F1 | 100 % | 53.4 | **55.5** | 54.0 | 53.1 | 53.3 | 54.0 | 54.1 | 54.3 | -1.2 [-1.7, -0.7] | 0.85 | 2.9 |
| MM-IMDb, macro F1, our probe | 5-10 % | 53.6 | 53.8 | 53.7 | 53.3 | **54.5** | 52.5 | 52.9 | 53.5 | -1.0 [-1.6, -0.4] | 0.98 | 3.2 |
| MOSEI without neutral, own pipeline | 100 % | 77.4 | 78.5 | – | 76.1 | 72.7 | **79.0** | 76.7 | 77.1 | -1.8 [-3.1, -0.6] | 0.37 | 5.6 |
| MOSEI without neutral, FactorCL pipeline | 100 % | 72.7 | 73.2 | – | 69.4 | – | **79.1** | 70.4 | 70.0 | -9.1 [-11.1, -7.3] | 0.20 | -0.1 |
| MOSEI without neutral, CoMM pipeline | 100 % | 76.1 | 76.3 | – | – | 75.4 | **79.1** | 76.2 | 76.2 | -2.9 [-4.1, -1.6] | 0.70 | 3.8 |

The TriFeature rows are means of the three factors, each with its own preference. Per factor, only deformation is better than the strongest baseline in all seeds (62.5 against 55.8, and 79.1 against 76.6). Shape is at 100 % for several models. Texture is level with SimCLR: +1.4 with few labels, -2.7 with all.

**MM-IMDb genres, few labels (AP)**

| Genre | P best | Strongest baseline | 54E R | 54E U1 | 54E U2 | Centroid | Selected | Seeds chose |
|---|---|---|---|---|---|---|---|---|
| Animation | 77.3 | P 77.3 | 74.2 | 66.7 | 74.9 | 74.0 | 73.9 | R, U2, 50/0/50 |
| Documentary | 70.3 | SimCLR 73.5 | 64.8 | 64.1 | 68.8 | 68.0 | 70.0 | 50/0/50, 50/0/50, 25/0/75 |
| Music | 38.7 | CLIP-style 40.4 | 29.7 | 32.9 | 36.3 | 35.7 | 37.7 | 0/25/75, U2, U2 |

The span is reproducible but comes mostly from preferences that are worse than the centroid. For Documentary and Music the choice also gives about +2 over the centroid. No genre is better than its strongest baseline in all seeds, and Animation is clearly worse.

**MOSEI emotions, CoMM pipeline, few labels (balanced accuracy).** Happiness 63.0 → 63.4, sadness 58.1 → 58.8, disgust 66.9 → 67.8. The spans of 2 to 3 points are real. Disgust is chosen at U2 by the three seeds. P is at 65.1, 60.4 and 67.9.

**A control that limits the TriFeature claim.** The baselines above use one representation for all tasks, while 54E chooses a preference per task. If P may also choose its best head per task on validation scores, it reaches 71.5 with few labels and 82.5 with all, the same as 54E (70.0 and 82.3). So the gain of 54E is the gain of a task-adapted choice. It is not shown that steering is a better way to adapt than choosing a head. 54E choosing both preference and head reaches 76.2 with few labels.

## Why the third criterion fails on real data
**The baselines are stronger on their encoder outputs than on their heads.** P itself gains 1 to 2 points on MM-IMDb when it is read there. So 54E has to recover this loss before it can win. Its own encoder outputs do not help, because the removal penalty costs accuracy there.

| Mean over tasks: centroid → selected | Labels | P, heads | 54E, heads | P, encoders | A1, encoders | 54E, encoders | Strongest baseline |
|---|---|---|---|---|---|---|---|
| TriFeature | 5-10 % | 61.6 | 62.8 → **70.0** | 59.5 | 60.2 → 62.0 | 58.2 → 68.2 | 61.6 |
| MM-IMDb, AP | 5-10 % | 53.9 | 54.5 → 55.1 | 55.4 | 55.6 → **56.2** | 51.1 → 54.4 | 55.6 |
| MM-IMDb, AP | 100 % | 59.0 | 59.6 → 59.6 | 61.0 | 61.4 → **61.7** | 59.1 → 60.2 | 61.4 |
| MOSEI multitask, CoMM pipeline | 5-10 % | 59.9 | 60.7 → 61.3 | 62.2 | 62.7 → 62.9 | 62.2 → 62.7 | 62.6 |

**A lead, not a result.** A1 (same steering, no removal penalty) on its encoder outputs, with one preference for all genres:
- The three seeds choose the same point: 25/0/75 with few labels, 0/25/75 with all. Rank correlation 0.98 and 0.95.
- Mean AP over P, all labels: +0.63, +0.67, +1.01, interval [+0.46, +1.08]. Over SimCLR: +0.09, +0.47, +0.71, interval [+0.01, +0.87]. Over the centroid: interval [+0.23, +0.55].
- Against that: the span is only about 1 point, the released F1 benchmark does not confirm it (61.1 against 61.9 for SimCLR), and this representation was picked after seeing test scores. On MOSEI without neutral samples it does not beat the input features.

The same question was written into the AV-MNIST protocol before any trained model was scored there, so AV-MNIST tests it.

## Assessment
| Dataset | 1 Steering | 2 Reproducible preference | 3 Better than baselines | Place in the paper |
|---|---|---|---|---|
| TriFeature | yes | yes | **yes on the mean**, clear for deformation only; level with P choosing its head | main, mechanism |
| MM-IMDb | yes | yes | no: better than most baselines on F1, SimCLR better | main |
| MOSEI without neutral samples | CoMM pipeline yes; own pipeline yes; FactorCL pipeline few labels only | CoMM pipeline yes; own pipeline few labels only; FactorCL pipeline no | no, input features better | main, with its limits |
| AV-MNIST | running | running | running | main if the runs are healthy, whatever the result |
| Neuroimaging | not tested | not tested | first version: no | plan in Exp73 |
| UR-FUNNY | no or inconclusive | mostly no | inconclusive, level with the baselines | appendix |
| MOSI | unstable | no | no | appendix |
| MUsTARD | unstable | no | inconclusive or no | appendix |

## Do we need another architecture?
**Not now.** Criteria 1 and 2 are already met on TriFeature and MM-IMDb. Only criterion 3 fails on real data, and the cause is the representation and the cost of the penalty, not missing steering. Exp70 and Exp71 change where the removal acts. They do not address that cause, so I recommend not launching them.

The smallest change to test is no change in training: **A1 on its encoder outputs**. If AV-MNIST supports it, the confirmation would be new seeds on MM-IMDb.

## Limits
Intervals contain the variation of test units (films, videos, images) or genres, not of seeds; the seed values are in the tables. Three seeds. With 23 genres and several budgets, isolated successes are expected by chance. CLIP-style was trained only on TriFeature and MM-IMDb. In four rows (UR-FUNNY, MOSI twice, MUsTARD) the representation [u1, u2] of P or SimCLR had a slightly higher selection score, but its predictions were not stored, so the next best one is used. Its test score is below the strongest baseline in all four rows, so no verdict changes.

Tables: `tables/criteria_T1` to `T6`. Figures: `figures/paper_F1` to `F7`, all tasks in `figures/paper_A_*`.
