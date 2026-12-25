# EXP69, second protocol: the three criteria of the paper

Frozen on 2026-12-25 before the new scores (MOSEI without neutral samples; general MM-IMDb benchmark; per-task verdicts) were computed. The first protocol (`EXP69_PROTOCOL.md`) and its verdicts are unchanged.

**Already known when this was written:** all four-head test scores of the first Exp69 report. For those datasets the verdicts below are a re-reading, not a test. Never computed before: MOSEI sentiment without neutral samples on any Exp58/64 model.

## Unchanged
Models, seeds 42-44, 16 preferences, four heads, probes, labelled subsets, budgets (few = mean of 5 and 10 %; 25 %; all), V1 and regional consensus, choice on two seeds and score on the third. Preferences are written R/U1/U2.

## New evaluations
- **MOSEI without neutral samples.** Samples with raw sentiment 0 are removed from training, validation and test of the probe; label = sentiment > 0. The networks are not retrained. Main metric balanced accuracy; also accuracy and weighted F1. Three pipelines (own, FactorCL, CoMM), never pooled. Models P, A1, 54E, SimCLR, CoMM, FactorCL, raw features. Labelled subsets are drawn again among non-neutral samples by the same rule. The evaluation with neutral samples stays a separate row.
- **MM-IMDb general benchmark.** The released multilabel probe, all labels, one preference for all genres chosen on its validation score. Weighted F1 main, macro F1 second. Few labels: macro F1 and AP averaged over genres with our probe.

## Decision rules
Taken from the first protocol (reproducible span, rank correlation 0.5, flat landscape 75 %) and from the intervals. No minimum size in points is imposed; sizes are always shown.

| Criterion | Yes | No | Otherwise |
|---|---|---|---|
| 1 Steering exists | reproducible span above 0 in the three seeds and 95 % interval above 0 | mean not above 0 | inconclusive |
| 2 Reproducible preference | rank correlation between seeds at least 0.5 and landscape not flat | rank correlation below 0.5 and exact and regional picks not within one grid step | inconclusive |
| 3 Better than baselines | selected - strongest baseline: interval above 0 and three seeds positive ("outperforming") | interval below 0 and three seeds negative ("underperforming") | inconclusive |

- **Strongest baseline** = highest mean test score among P, SimCLR, CoMM, FactorCL, CLIP-style and frozen input features in the same pipeline. Taking the maximum on the test set works against STEER. Every baseline is also reported alone.
- **A1** is our own model without the penalty: an ablation. Its difference to 54E has its own column and is not hidden, and the three criteria are also given for A1.
- 54E is the method under test. If A1 is better, this is said.
- Intervals: resampling of test units (videos, clips, films, images), or of genres for means over genres. They do not contain seed variation; the seed values are printed.
- Consensus is computed from the seeds, so it cannot show reproducibility by itself. Evidence of reproducibility: separate picks, rank correlation, leave-one-seed-out score.
- Budgets few and all are both reported. The overall verdict names the budget.
- Direction of the span: best - centroid and centroid - worst, both reproducible versions.
- Many rows are read. Isolated successes among many tasks are not confirmations.

## Figures
Dots are the 16 evaluated points with their scores. Any interpolated colour between them is labelled as interpolation. One colour scale per task across seeds, with the range written. The selected preference is marked from validation scores only.
