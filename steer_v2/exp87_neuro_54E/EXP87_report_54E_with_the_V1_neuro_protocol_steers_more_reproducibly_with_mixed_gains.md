# EXP87 report: 54E with the V1 neuro protocol steers more reproducibly than V1, with mixed gains on the tasks

2027-01-01. Protocol: `EXP87_PROTOCOL.md` (written before the runs; Addition 1 before any 54E score). Cortical folding x tractography, left central sulcus region, UK Biobank training, five seeds (42 to 46), 5 preferences per update, all seeds reported. Only the objective differs from V1. Addition 2 (repaired training protocol) is a separate experiment and is not part of these results.

## Answer
- **Steering exists and is more reproducible than in V1** on prematurity and cognition.
- **Scores are mixed.** At the selected preference: prematurity +0.033 over V1 (five of five seeds), cognition -0.009 (one of five), Isomap +0.006 (five of five).
- **The prematurity gain belongs to one preference, not to the model as a whole.** Averaged over the 15 preferences 54E is slightly below V1 (0.639 against 0.654).
- **The shared output nearly collapses**, as on AV-MNIST, but the unique losses are not damaged.

## Scores at each method's selected preference (mean ± sd over five seeds)
| Method | Prematurity (AUC) | Cognition (r) | Isomap (r) |
|---|---|---|---|
| 54E | 0.711 ± 0.020 @ (.5,.25,.25) | 0.086 ± 0.007 @ (.75,0,.25) | 0.709 ± 0.005 @ (0,1,0) |
| V1, 5 preferences | 0.678 ± 0.018 @ (.25,.5,.25) | 0.095 ± 0.014 @ (0,0,1) | 0.703 ± 0.005 @ (.25,.75,0) |
| V1, 4 preferences | 0.679 ± 0.050 | 0.093 ± 0.015 | 0.710 ± 0.003 |
| GMC | 0.698 ± 0.033 | 0.054 ± 0.005 | 0.719 ± 0.004 |
| CoMM | 0.686 ± 0.015 | 0.057 ± 0.004 | 0.713 ± 0.006 |
| FactorCL | 0.659 ± 0.022 | -0.010 ± 0.023 | 0.678 ± 0.015 |
| CLIP | 0.614 ± 0.013 | 0.034 ± 0.003 | 0.445 ± 0.023 |
| Frozen folding encoder | 0.731 | -0.024 | 0.753 |
| Frozen tractography encoder | 0.582 | 0.148 | 0.264 |

Preferences are written (shared, unique folding, unique tractography). Baselines use the same five seeds and no preference.

Seeds in which 54E is higher: V1 5, 1, 5 (prematurity, cognition, Isomap); GMC 3, 5, 1; CoMM 4, 5, 1; FactorCL 5, 5, 5; CLIP 5, 5, 5.

Permutation test at the selected preference (1000 permutations, per seed): prematurity p = 0.001 to 0.004; cognition p = 0.017 to 0.045. The V1 Isomap function has no permutation test, so the one announced in the protocol was not computed. The p-values do not account for the choice among 15 preferences.

## Steering
| | V1 | 54E |
|---|---|---|
| Span over 15 preferences: prematurity / cognition / Isomap | 0.099 / 0.189 / 0.731 | 0.164 / 0.143 / 0.795 |
| Rank correlation between seeds | 0.17 / 0.72 / 0.97 | 0.58 / 0.85 / 0.99 |
| Preference chosen on four seeds, score on the fifth | 0.660 / 0.095 / 0.703 | 0.711 / 0.082 / 0.709 |
| Mean over the 15 preferences | 0.654 / -0.014 / 0.575 | 0.639 / 0.036 / 0.426 |

![Scores over the preferences](figures/exp87_preferences.png)

- Prematurity: 54E is higher at 3 of 15 preferences. With four seeds the same preference is always chosen. At V1's preference 54E is lower (0.639 against 0.678).
- Cognition: 54E is higher at 14 of 15 preferences, but not at V1's best one.
- Isomap comes from the folding image. Without weight on unique folding, V1 still reads it at 0.50 to 0.54 as soon as the shared head has weight; 54E reads almost nothing (-0.05 to 0.03). This agrees with less folding information in the shared output, but the near collapse of that output is an equally possible cause. It is not evidence of separation.

## Training checks
- Unique losses at the centroid from the epoch before the penalty to the end: folding 0.12-0.14 to 0.10-0.11, tractography 2.41-2.74 to 1.42-1.63 (chance 3.43). The check (+0.02) passes in five of five seeds.
- Shared loss 2.60-2.66 to 2.55-2.62 (chance 2.77): little shared information is learned.
- Variance between subjects of the read-out at the vertices, HCP and ABCD: unique tractography 0.23-0.58 (V1 0.0004-0.32, below 0.002 in three of five seeds); shared 0.07-0.11 along one direction (V1 0.16-0.27, two to three directions).

## Four heads [r1, u1, r2, u2] (secondary)
Prematurity 0.688 ± 0.038 (rank correlation 0.14), cognition 0.103 ± 0.015 (0.89), Isomap 0.718 ± 0.004 (0.91). There is no V1 counterpart scored in the same way.

## Reliability
- Evaluation validated on a stored V1 model: 8 of 9 scores to five decimals; the ninth lies on a collapsed V1 head.
- Noise of 2e-5, 20 draws: cognition and Isomap do not move. Prematurity moves in one seed of 54E (0.665-0.691) and two of V1 (0.632-0.656, 0.630-0.687).

## Limits
- Prematurity has 33 positive subjects; differences below about 0.1 AUC are not resolved. Seeds measure training noise on fixed subjects only.
- The preference is selected on the reported scores, as in V1. The baselines have no such choice. The score on the fifth seed removes the choice between seeds, not between subjects.
- For each task one frozen encoder alone is better than every trained model.
- 54E differs from V1 in several parts at once (unique losses, routing, penalty, no CLUB). The gain is not attributed to one of them.
