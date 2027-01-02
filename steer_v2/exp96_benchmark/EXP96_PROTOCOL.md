# EXP96 protocol: the benchmark structure of InfMasking, and STEER on Vision & Touch

Written 2027-01-02, **before any score of a trained Vision & Touch model**. Seen before writing: the raw inputs (contact 90.1 % balanced, next position R² 98.8 %), networks after 12 updates in the smoke tests, and an older diagnostic of this dataset (September 2026).

Four kinds of numbers, never mixed in one comparison: (1) published; (2) our runs of the authors' code; (3) controlled comparisons: same data, encoders, updates, probes; (4) diagnostics of STEER.

## 1. What the audit found
| Point | Finding | Consequence |
|---|---|---|
| Vision & Touch, released split | by file, 20 files of 50 steps per trajectory: **149 of 149 test trajectories are also in training** | published scores measure interpolation inside known trajectories. Main analysis: split by trajectory |
| Vision & Touch, validation | the released loader returns the test files for "val" | in InfMasking the epoch with the best "validation" probe is chosen on the test set |
| End-effector task | image + force, next x, y, z, yaw. Yaw carries about 91 % of the variance, hence of the MSE | R² per output reported beside the MSE |
| Contact task | image + proprioception, contact at the next step | the two tasks use different inputs: two configurations, two pretrainings |
| "Top-1 accuracy" in CoMM and InfMasking | the released probe averages over classes by default: balanced accuracy | rows taken from FactorCL's paper use ordinary accuracy: the published table mixes two metrics. We report both |
| Epoch choice | InfMasking: best validation probe; CoMM: last epoch (MultiBench), best test F1 (MM-IMDb) | ours: last epoch |
| MIMIC | needs PhysioNet credentials and the file `im.pk`, sent by the MultiBench authors on request. Not on our machines. Jean Zay holds MIMIC-IV-ECG, another dataset | not run, no substitute |

## 2. Vision & Touch, controlled comparison
- **Configurations.** vtf = image + force; vtp = image + proprioception. One pretraining per configuration and seed (42, 43, 44); the same checkpoint serves all targets.
- **Split.** 90 / 30 / 30 trajectories, 6 / 2 / 2 per recording session, drawn once (seed 96).
- **Targets, all kept whatever the result.** contact1 and ee1 (released tasks); contact10, disp10, force10, flow10: contact, displacement, log force, log optical flow 10 steps ahead. No target is an input at the same step. In vtp the present position is an input, so ee1 is a read-out of an input: shown apart, excluded from every count.
- **STEER** = exact Exp54E: adapters on every map, rank 4, scale 2, 15 preferences per update, conditional negatives, exclusive routing, encoder penalty. Only encoders and data differ: ResNet-18, released touch encoders, width 512, four heads of 128.
- **Others.** CLIP-style, Cross+Self, GMC, FactorCL-SSL, CoMM, DeCUR, FOCAL-noTemp, InfMasking; controls SimCLR, P, A1, untrained network, raw inputs. FOCAL with its temporal terms is not run here; the variant is named as such.
- **Budget.** 30 epochs = 20,670 updates of 128 for every method, last epoch. Not chosen on scores.
- **Probes.** Standardised features; logistic regression (equal class weights) and ridge; constant by validation. Labels: all 90 trajectories; 9 trajectories, 5 draws, secondary.
- **Representations.** STEER: `[r1, u1, r2, u2]`, always. Others: their released output or their two encoders, whichever is better on validation, per target (mean over seeds).

## 3. Preferences
Score for selection: balanced accuracy or R² (mean over outputs), both higher = better; for the MSE the sign is reversed. Selection on validation trajectories only. Global preference: V1 consensus of the mean over targets of the centred landscapes (`common` of Exp69). Per target: leave-one-seed-out V1 consensus, regional consensus, rank correlation, reproducible span, all from Exp69 without change. Modality usefulness, measured independently of STEER: image alone minus touch alone, for raw inputs and for the SimCLR encoders (trained without the other modality). Relation with the chosen `l_U1 - l_U2`: Spearman, permutation over targets. With 6 + 5 targets this test is weak; it is reported as such.

## 4. Statistics
Unit of resampling: the **trajectory** (30), paired between methods, 2,000 draws, seeds averaged. Supported = Holm-corrected p < .05 over all targets and both configurations for a given opponent, and the same sign in the three seeds. Intervals do not cover new recording sessions.

## 5. Table 2 on MOSI, UR-FUNNY, MUsTARD
STEER, P, A1, SimCLR and the other methods were already trained in the CoMM pipeline (Exp64, Exp94), which is that of InfMasking except for its weight decay on MUsTARD. No retraining. Scores: the released probe, both accuracies, MOSI without and with the neutral label. InfMasking: authors' code and settings, last epoch and best-validation epoch.

## 6. Authors' code on Vision & Touch
InfMasking and CoMM with their scripts and the released split, both tasks, seeds 42-44, compared only with published numbers. STEER with the released split is trained once per seed (vtf) to fill the same column, marked as leaking.

## 7. Averages
Classification averages only over tasks available for every method in the table; without MIMIC they are not comparable with the published averages.
