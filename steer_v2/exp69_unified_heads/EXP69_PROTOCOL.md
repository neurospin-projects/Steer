# EXP69: one evaluation of all datasets on the four concatenated heads

Frozen on 2026-12-25 before any missing score was computed. No SSL training. **What was already known:** the Exp55/56/58/64/67/68/68B results, including four-head test scores on MM-IMDb and best-representation results elsewhere. This is therefore a reanalysis with a fixed representation, not a blind test.

## Decision
**Primary representation: [r1, u1, r2, u2]**, by decision of the project lead on 2026-12-25. The decision follows the exploratory results of Exp68B (test scores seen). [h1, h2] is an ablation and is reported beside it. Because the choice was made after seeing MM-IMDb, the MM-IMDb comparison between representations is not confirmatory.

## Material
Modality 1 = vision (M1 in TriFeature, poster in MM-IMDb), modality 2 = text (M2, plot). Preferences are written R/U1/U2. 16 preferences: grid of step 0.25 and the centroid. Seeds 42, 43, 44.

| Dataset | Pipelines (never pooled) | Tasks | Main metric | Other metrics |
|---|---|---|---|---|
| TriFeature | own | shape (R), deformation (U1), texture (U2) | accuracy on the 3,000 held-out images | accuracy on the 200 test images |
| MM-IMDb | own | 23 genres | AP | macro-F1, AUROC; released multilabel probe (macro and weighted F1) |
| MOSEI multitask | own, FactorCL (F), CoMM (C) | sentiment + 6 emotions | balanced accuracy | accuracy, F1, AUROC |
| MOSEI sentiment | same models, sentiment only | 1 | balanced accuracy | official accuracy (label sentiment >= 0) |
| UR-FUNNY | own, F, C | humor | balanced accuracy | official accuracy |
| MOSI | F, C | sentiment | balanced accuracy | official accuracy |
| MUsTARD | F, C | sarcasm | balanced accuracy | official accuracy |

- Models: P, A1, 54E everywhere; 54B and C1 on TriFeature, seed 42 only (no statement about seeds); baselines SimCLR, CoMM, FactorCL, CLIP where they exist; specialists; raw and untrained features.
- A baseline has no four heads. It is evaluated on its own output, the representation with the best mean selection score, chosen without test data. FactorCL-SUP uses the labels in pretraining: shown, never counted as a baseline to beat.
- MOSEI runs older than Exp53 are excluded: their loader leaks the sequence length.

## Probes
- Unchanged from the earlier experiments: each block L2-normalised, joined, standardised on the labelled rows, logistic regression, one probe per preference, network frozen, same labelled subsets for every model.
- 5, 10, 25 %: C and preference from 5-fold cross-validation inside the labelled rows. 100 %: from the validation split.
- The selection score of a preference is averaged over the labelled subsets of a budget before the choice (as in Exp67). Sensitivity: the choice made separately in every subset.
- Budgets: few labels = mean of 5 and 10 %; 25 %; 100 %. Few and all are the two primary ones.
- Fixed classifier (secondary): fitted at the centroid only, applied unchanged at the 16 preferences.
- Official protocols (secondary): FactorCL (C = 1, train only, accuracy), CoMM (C on validation, refit on train + validation, balanced accuracy), at the 16 preferences. The preference still comes from the selection scores above.

## Choice of a preference
V1 consensus (`consensus_pick.py`) and regional consensus (`regional67.py`), both unchanged. For performance the choice always uses two seeds and is scored on the third. The table of consensus preferences uses three seeds.

## Quantities
- Raw span, best - centroid, centroid - worst: mean test landscape over seeds (optimistic).
- Reproducible span: best and worst chosen on the selection scores of two seeds, difference on the test of the third. Same for reproducible best - centroid and centroid - worst.
- Agreement of seeds: exact (three equal picks), neighbourhood (every pair within one grid step), distance (half L1; 0 to 1), rank correlation of the 16 preferences, seeds accepting the consensus (V1 tolerance), regret on the selection scores, overlap of the acceptable regions, held-out acceptance.
- A landscape is **flat** if at least 75 % of the grid is acceptable in two of the three seeds. Agreement on a flat landscape is not counted as a stable preference. Chance level: each seed's simplex turned or mirrored (36 combinations).
- Task-specific part: double centering per seed; reproducible size = square root of the mean cross-seed product; null: tasks matched at random between seeds. Diagnostic only. With 3 tasks (TriFeature) or 7 (MOSEI) the null is coarse.
- Intervals: 95 %, bootstrap over genres (MM-IMDb) or over test images / videos / clips (other datasets). They do not include the variation between seeds, which is shown by the three seed values.

## Verdicts (thresholds of Exp60 and Exp68, applied to 54E and A1, few and all labels separately)
1. **Competitive:** selected score at most 0.5 below the best label-free trained baseline of the same pipeline, and at most 0.5 below P.
2. **Reproducible span:** at least 1 point and positive in the three seeds. It is called *useful* only if reproducible best - centroid is also at least 1 point and positive in the three seeds; otherwise *downward*.
3. **Stable preferences:** mean rank correlation between seeds at least 0.5, and fewer than half of the tasks flat.
4. **Task-specific benefit:** (a) selected - centroid at least 1 point, interval above 0, three seeds positive; (b) one preference per task - one common preference: interval above 0, three seeds positive. Yes = both, partial = one, no = none. For single tasks only (a) applies.
5. **Head specialisation:** on TriFeature, the intended factor is better read from its own head than from the other head of the same modality (shape r_i against u_i; deformation u1 against r1; texture u2 against r2), three seeds; and moving from the centroid to the own vertex raises the intended minus unintended accuracy of that head. On real datasets the contents of the heads are unknown: marked "not identifiable", with the available indirect evidence.

Yes = both budgets, partly = one, no = none. Many quantities are compared; isolated successes are not confirmations.

## Reading of modality results
A difference between a probe on one modality and on both contains unique and synergistic information. No PID value is claimed.
