# EXP75: with the same format, A1 beats every baseline on MM-IMDb mean AP, but not on F1

Encoders, trained heads, and both joined, for every method, same probes and choices. Heads that were never trained are not evaluated (SimCLR: u1, u2 only; CLIP: r1, r2 only). TriFeature baselines have encoders only.

| 100 % of the labels, both joined | SimCLR | CLIP | GMC | FactorCL | CoMM | P (plain) | A1 | 54E | Exp70 | Exp71 |
|---|---|---|---|---|---|---|---|---|---|---|
| MM-IMDb mean AP | 61.5 | 60.9 | 59.2 | 61.0 | 60.5 | 61.3 | **62.1** | 61.2 | 60.7 | 61.3 |

- **MM-IMDb, mean AP:** A1 is better than SimCLR in the three formats (+0.4, +1.5, +0.6), and better than CLIP, GMC, FactorCL, CoMM and P. The interval against SimCLR on the encoders starts at 0.0: a small effect.
- **MM-IMDb, F1:** not confirmed. With both joined, A1 is worse than SimCLR (weighted −0.9) and CoMM (−1.5).
- **54E** is level with SimCLR with both joined and worse with encoders (−0.9): the penalty costs encoder quality.
- **AV-MNIST:** CLIP is the best with both joined (72.2); A1 (71.7) and 54E (71.8) are worse than CLIP, better than SimCLR, GMC, FactorCL and CoMM.
- **MOSEI sentiment, own pipeline:** SimCLR is better than A1 and 54E in every format.
- **UR-FUNNY:** all methods level, except the cross-modal ones, which are lower.
- Part of SimCLR's earlier lead came from comparing its encoders with our heads.

FactorCL on MM-IMDb was refitted in fresh processes: the forked pool deadlocked. Same estimator, arguments and data.

Tables: `tables/EXP75_table_all_labels.md`, `tables/EXP75_table_few_labels.md`. Figures: `figures/`.
