# EXP72: 54E steers AV-MNIST only downwards and is level with FactorCL and the plain model

Digit accuracy, official test set, seeds 42, 43, 44, four heads. All numbers and all 16 preferences: [table](tables/EXP72_table_54E_A1_and_baselines.md).

| 100 % of the labels | P | A1 | 54E | SimCLR | CLIP | GMC | FactorCL | CoMM |
|---|---|---|---|---|---|---|---|---|
| Accuracy (A1, 54E: selected) | 71.3 | 71.4 | 71.4 | 68.0 | 70.9 | 67.7 | 71.2 | 66.0 |

- **Steering:** 54E has a span of 2.0 points in all seeds, A1 0.3. The centroid is already the best preference (71.5): the span is a loss near U1 and U2, not a gain.
- **Preference:** 54E picks the centroid, 25/25/50 and 75/25/0. V1 and regional consensus: centroid. Rank correlation 0.67.
- **Baselines:** better than SimCLR, CLIP, GMC and CoMM; level with FactorCL and P.
- **Same format for everyone (encoders + heads):** CLIP is the best, 72.2; A1 71.7 and 54E 71.8 are worse than CLIP.
- **5 to 10 % of the labels:** CLIP 69.2, A1 68.5, 54E 68.3. Both are worse than CLIP.

SimCLR's heads are its two trained heads u1 and u2 only. CLIP: r1 and r2 only. CoMM has one output.

## Protocol deviation
Rule: at the centroid, both held-out unique losses must be lower at the last validation than at the first. Approved before any 54E test score.

| Seed | U1, first and last | U2, first and last |
|---|---|---|
| 42 | 0.360, 0.570 failed | 0.165, 0.155 passed |
| 43 | 0.363, 0.741 failed | 0.172, 0.228 failed |
| 44 | 0.378, 0.512 failed | 0.186, 0.193 failed |

All three seeds are reported. The encoder outputs of 54E are almost constant (variance below 0.05) at 10 of the 16 preferences. The probes standardise the features, so the accuracy does not show it.
