# EXP60 protocol: full simplex and STEER V1 consensus on the existing Exp58 models

Written on 2026-12-25 before computing the tables. No training. The Exp58 test results at the vertices, and the spans, were already known, so this is a reanalysis, not a blind test.

**Models:** P, A1, 54E, SimCLR, CoMM, FactorCL; seeds 42, 43, 44; UR-FUNNY and MOSEI (seven tasks). **Preferences:** 15-point grid (step 0.25) + centroid = 16. **Score:** balanced accuracy of a linear probe refitted at each preference.

**Consensus:** the function `consensus()` of `pareto_ssl/multibench/consensus_pick.py`, imported unchanged. eps = mean over preferences of the SD between seeds of the validation score; a seed accepts a preference if its regret is at most eps; the preference accepted by most seeds wins; ties: best worst rank, then best mean rank. V1 used 15 points; here 16.

| regime | probe fitted on | preference chosen on | labels used |
|---|---|---|---|
| full data (closest to V1) | 100 % of the training labels | official validation split | train + validation |
| strict 1, 5, 10, 25 % | the labelled training rows | 5-fold cross-validation inside the same rows, one consensus per labelled subset | the labelled rows only |

Difference from V1: V1 fitted the probe on the validation split and used AUC for MOSEI multitask, with a read-out whose block widths followed the preference. Here the width is constant.

**Representation:** one per task and model, the best of all available ones by mean selection score over seeds (and preferences). Same rule for every method. Encoders joined (`enc`) and heads joined (`heads`) are also shown alone.

**Policies compared at test:** centroid; one global preference (consensus on the mean curve over tasks); preference of the other tasks (same amount of supervision as the task's own); per-seed best; consensus; best vertex by consensus; consensus of two seeds applied to the third.

**Interpolation control:** the 16 points give more choice than 3 vertices, so the vertices are also compared with random triples of non-vertex points.

**A gain is present** if it is at least 1 point, its 95 % interval (videos resampled) excludes 0, and it is positive in the three seeds.

**Span:** raw = max - min on test. Reproducible = best and worst preference chosen on the validation scores of two seeds, difference on the test of the third.
