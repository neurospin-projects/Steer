# EXP69, third report: how much of the paper's claim do the existing results support?

2026-12-25. No new training. Main benchmark: 100 % of the labels. **This emphasis was chosen after seeing that 54E looks better there than with few labels**, so it is exploratory; the 5-10 % results are kept beside it. Rules of the second protocol, unchanged.

Full tables, one row per task with every requested column: [100 %](tables/unified_all.md), [5-10 %](tables/unified_few.md), [CSV](tables/unified.csv).

## Answer
With all labels, 60 rows (tasks x pipelines, two of them summaries of MM-IMDb by F1, one by AP):

| | 54E | A1 (no penalty) |
|---|---|---|
| Steering shown | 37 | 31 |
| Preference reproducible | 27 | 22 |
| Both | 25 | 19 |
| Both, and better than FactorCL and CoMM | **5** | 2 |
| Both, and better than every baseline | **1** | 0 |

"Better" = 95 % interval above 0 and the three seeds positive.

## Tasks with the three properties (54E, 100 %)
| Task | Selected | Preference: seeds 42, 43, 44 | V1 | Span | Rank corr. | FactorCL | CoMM | Not beaten |
|---|---|---|---|---|---|---|---|---|
| TriFeature: shape | 100.0 | 25/50/25, 25/25/50, 25/25/50 | 25/50/25 | 5.3 | 0.99 | +0.3 [+0.1, +0.4] | +0.4 [+0.3, +0.6] | P (-0.0, level), CLIP-style (-0.0, level) |
| TriFeature: deformation | 79.1 | 25/75/0, U1, 25/50/25 | 25/75/0 | 41.9 | 0.91 | +26.3 [+24.9, +27.7] | +26.9 [+25.6, +28.1] | none: better than all |
| MM-IMDb, released multilabel probe: weighted F1, 23 genres | 61.4 | 50/0/50, 25/0/75, 50/0/50 | 50/0/50 | 2.6 | 0.92 | +0.4 [+0.0, +0.7] | +0.6 [+0.2, +0.9] | SimCLR (-0.5, worse) |
| MM-IMDb, released multilabel probe: macro F1, 23 genres | 54.3 | 25/0/75, 25/0/75, 0/25/75 | 25/0/75 | 2.9 | 0.85 | +1.2 [+0.6, +1.8] | +1.1 [+0.5, +1.7] | SimCLR (-1.2, worse), CLIP-style (+0.3, level), input features (+0.3, level) |
| MOSEI multitask, own pipeline: happy | 69.1 | U1, 25/25/50, 25/75/0 | 25/75/0 | 2.5 | 0.60 | +1.3 [+0.1, +2.5] | +2.8 [+1.5, +4.2] | P (-0.7, level), SimCLR (-1.6, worse), input features (-0.3, level) |

What these five rows are worth:
- **TriFeature deformation** is the only task better than every baseline. P with a free choice of head per task remains as good on the mean of the factors (second report).
- **TriFeature shape** is at 100 % for P, CLIP-style and 54E. It is a ceiling, not a gain.
- **The two MM-IMDb rows are the same predictions** read with two averages. It is one result: small (+0.4 to +1.2), stable, and SimCLR stays better.
- **MOSEI happiness** holds in our own pipeline. In the FactorCL pipeline 54E is +1.0 over FactorCL and in the CoMM pipeline +0.6 over CoMM, both inconclusive, so it is not confirmed there. SimCLR is better than 54E.

So the independent evidence on real data is **one MM-IMDb benchmark and one MOSEI emotion in one pipeline**.

## Close, but not established
| Task | What is missing |
|---|---|
| TriFeature texture | better than FactorCL (+4.3); +2.5 over CoMM is inconclusive; level with SimCLR |
| MOSEI disgust, own pipeline | better than CoMM (+2.1); +1.0 over FactorCL is inconclusive |
| MOSEI fear, own pipeline | better than FactorCL (+2.2) and CoMM (+3.3), but the seeds do not agree on the preference (rank correlation -0.09) |
| MOSEI sadness, CoMM pipeline | better than CoMM (+1.6); preference not reproducible (0.36). Own pipeline: +0.8 and +1.8, landscape flat |
| MOSEI anger, own pipeline | preference reproducible (0.56, seeds at or next to U1); steering and the gain are inconclusive |
| MOSEI without neutral samples | own pipeline: +1.0 over FactorCL (inconclusive), +4.4 over CoMM, preference not reproducible (0.37). CoMM pipeline: steering and preference yes, +0.8 over CoMM inconclusive. Frozen features better everywhere |
| UR-FUNNY | highest mean in our own pipeline (+1.1 and +1.0, inconclusive), but no steering: span -0.2, rank correlation -0.14 |

For fear and UR-FUNNY the model may be good, but the preference explains nothing.

## Negative results
- **MM-IMDb per genre (AP): 15 of 23 genres have steering and a reproducible preference, none of the 23 is better than FactorCL and CoMM.** The mean AP is 1.0 below FactorCL and level with CoMM. F1 from the released probe and AP from our probe disagree, so the MM-IMDb claim depends on the metric.
- MOSI and MUsTARD: no reproducible preference, below the baselines.
- FactorCL pipeline: no task with both steering and a reproducible preference.
- Over all rows, 54E is better / level / worse: FactorCL 7 / 30 / 12, CoMM 12 / 34 / 3, P 4 / 35 / 21, SimCLR 3 / 36 / 21, frozen features 7 / 34 / 16.
- **With 5-10 % of the labels** only TriFeature shape and deformation have the three properties. FactorCL: 5 / 25 / 14. CoMM: 5 / 28 / 11. The real-data advantage appears only with all labels.

## Are the comparisons compatible?
Checked in the stored files:
| Point | Result |
|---|---|
| Test rows, labels, test units, labelled subsets, regularisation grid, tasks | identical for all models inside each pipeline (13 MOSEI, UR-FUNNY, MOSI, MUsTARD sources; MM-IMDb 7,799 test films) |
| Selection | regularisation and preference from validation scores only |
| Metrics | the same inside a table; never compared across tables |

Not equal, to be said in the paper:
- **Representation.** Baselines use their best representation (often the encoder outputs), 54E the four heads. Sizes differ.
- **Freedom of choice.** 54E chooses one of 16 preferences per task; a baseline has one representation for all tasks of a dataset. This favours 54E.
- **Pipelines.** FactorCL and CoMM are both present only in our own pipeline. In the published pipelines only the owner is present, so "better than FactorCL and CoMM" means one of them there.
- **Our own pipeline** gives CoMM lower scores than its published pipeline (MOSEI without neutral samples 72.7 against 75.4). Differences to CoMM in our pipeline are therefore optimistic.
- Intervals do not contain seed variation. 60 rows are read; some isolated successes are expected by chance.

## Is the steering only suppression?
Measured on held-out contrastive losses in [Exp74](../exp74_heldout_losses/EXP74_report_each_vertex_specializes_a_little_and_damages_the_other_objectives_a_lot.md): no, but the exchange is unfavourable. In 31 of 36 cases (12 sources, 3 vertices) the vertex of 54E improves its own objective in the three seeds. The gain is small (median 0.17 nats) and the other two objectives lose more (median 0.47; on TriFeature 1.4 to 3.0).

## What can be written in the paper today
1. One pretrained model gives a family of representations whose order is reproducible across seeds: TriFeature, MM-IMDb, part of MOSEI. **Supported.**
2. The preference can be chosen on validation data. **Supported on TriFeature and MM-IMDb.**
3. At that preference the model is better than FactorCL and CoMM. **Supported on TriFeature deformation and on the MM-IMDb F1 benchmark; on MOSEI happiness in one pipeline.**
4. It is better than all baselines on real data. **Not supported.** SimCLR, or the frozen features on MOSEI, stay ahead.

Figures: `figures/paper_F8_*` (landscapes at 100 % and 5-10 % for the tasks above, each seed, its choice, both consensus points), `figures/paper_A_*` (all tasks).
