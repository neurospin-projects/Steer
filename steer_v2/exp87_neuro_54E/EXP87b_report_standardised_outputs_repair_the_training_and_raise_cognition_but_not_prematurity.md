# EXP87b report: standardised encoder outputs repair the training and raise cognition, but not prematurity

2027-01-01. Protocol: `EXP87_PROTOCOL.md`, Additions 2 (before the pilots) and 3 (before the final runs). Folding x tractography, UK Biobank training, seeds 42 to 46, 5 preferences per update, all seeds reported. "Repaired" is 54E with the encoder outputs standardised for each preference before the heads and the penalty; everything else is the V1 protocol. The results under the exact protocol are in the EXP87 report.

## Answer
- **The training is repaired in five of five seeds**: shared information is learned and the encoder outputs no longer collapse.
- **Cognition: 0.148 against 0.095 for V1**, higher in five of five seeds and above the four baselines in every seed, always with the unique tractography preference.
- **Prematurity: no gain.** 0.689 against 0.678 for V1 (two of five seeds clearly higher, three level or slightly lower), below the exact protocol (0.711) and GMC (0.698).
- **Isomap: unchanged** (0.709).
- **It is not shown that 54E causes the cognition gain.** V1 was not trained with standardised outputs, and the V1 tractography head was nearly constant in three of five seeds.

## Scores at each method's selected preference (mean ± sd over five seeds)
| Method | Prematurity (AUC) | Cognition (r) | Isomap (r) |
|---|---|---|---|
| 54E, repaired | 0.689 ± 0.014 @ (.25,.25,.5) | **0.148 ± 0.025** @ (0,0,1) | 0.709 ± 0.004 @ (.25,.75,0) |
| 54E, exact V1 protocol | **0.711 ± 0.020** @ (.5,.25,.25) | 0.086 ± 0.007 @ (.75,0,.25) | 0.709 ± 0.005 @ (0,1,0) |
| V1, 5 preferences | 0.678 ± 0.018 @ (.25,.5,.25) | 0.095 ± 0.014 @ (0,0,1) | 0.703 ± 0.005 @ (.25,.75,0) |
| GMC | 0.698 ± 0.033 | 0.054 ± 0.005 | **0.719 ± 0.004** |
| CoMM | 0.686 ± 0.015 | 0.057 ± 0.004 | 0.713 ± 0.006 |
| FactorCL | 0.659 ± 0.022 | -0.010 ± 0.023 | 0.678 ± 0.015 |
| CLIP | 0.614 ± 0.013 | 0.034 ± 0.003 | 0.445 ± 0.023 |
| Frozen folding encoder | 0.731 | -0.024 | 0.753 |
| Frozen tractography encoder | 0.582 | 0.148 | 0.264 |

Bold: best trained model. Preferences are (shared, unique folding, unique tractography). The two versions of 54E are two models; taking the better one for each task would be a choice on the reported scores.

Repaired minus V1 per seed: prematurity +0.044, -0.004, +0.018, 0.000, -0.005; cognition +0.080, +0.052, +0.025, +0.051, +0.056; Isomap +0.003, +0.004, +0.014, +0.006, +0.003.
Seeds in which the repaired version is higher (prematurity, cognition, Isomap): GMC 2, 5, 0; CoMM 3, 5, 1; FactorCL 5, 5, 5; CLIP 5, 5, 5.
Permutation test at the selected preference, per seed: prematurity p = 0.001 to 0.006, cognition p = 0.001 to 0.006; not corrected for the choice among 15 preferences.

## Steering
| | V1 | 54E exact | 54E repaired |
|---|---|---|---|
| Span: prematurity / cognition / Isomap | 0.099 / 0.189 / 0.731 | 0.164 / 0.143 / 0.795 | 0.146 / 0.214 / 0.723 |
| Rank correlation between seeds | 0.17 / 0.72 / 0.97 | 0.58 / 0.85 / 0.99 | 0.54 / 0.97 / 0.96 |
| Preference chosen on four seeds, score on the fifth | 0.660 / 0.095 / 0.703 | 0.711 / 0.082 / 0.709 | 0.683 / 0.148 / 0.707 |
| Mean over the 15 preferences | 0.654 / -0.014 / 0.575 | 0.639 / 0.036 / 0.426 | 0.652 / 0.032 / 0.520 |

![Scores over the preferences](figures/exp87b_preferences.png)

- The selected preferences agree with the single encoders: cognition is best with tractography, Isomap with folding.
- Isomap at the shared preference: V1 0.51, exact 0.03, repaired 0.16. Part of the near-zero value of the exact protocol came from its collapse. The repaired model still reads less folding there than V1, with a shared output of similar spread.

## Training
- Loss at the centroid, last epoch, exact to repaired: shared 2.55-2.62 to 2.05-2.16 (chance 2.77), folding 0.10-0.11 to 0.07-0.08, tractography 1.42-1.63 to 0.58-0.65 (chance 3.43). The unique losses fall after the start of the penalty in five of five seeds.
- Spread of the shared read-out on new subjects: variance 0.18-0.26, 2.4 to 3.2 directions, about the level of V1 (0.16-0.27), above the exact protocol (0.07-0.11, one direction).
- Pilots (seed 41, 2,000 held-out subjects): mean loss / chance 0.459 for the chosen variant, 0.470 with batch 64, 0.503 with one fixed standardisation, 0.556 for the exact protocol, 0.652 with adapters on top of the frozen encoders only. Adapters on top do not learn shared or tractography information.

## Four heads [r1, u1, r2, u2] (secondary)
Prematurity 0.693 ± 0.015, cognition 0.050 ± 0.005, Isomap 0.730 ± 0.002. Cognition is lost when all heads are kept: the gain needs the read-out that keeps only the tractography values.

## Limits
- The control is missing: the objective of V1, and a model without steering, with the same standardisation.
- Cognition equals the frozen tractography encoder (0.148); it does not exceed it. The best single encoder is at least as good as every trained model on each task.
- The preference is selected on the reported scores, as in V1; the baselines have no such choice.
- Prematurity has 33 positive subjects. Seeds measure training noise on fixed subjects only.
- This protocol was designed after the curves of the exact runs were seen, and launched after their scores. The choice among variants used held-out training-cohort losses only.
- Noise of 2e-5 changes no score of the repaired version.
