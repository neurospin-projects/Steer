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
Rule: at the centroid, both held-out unique losses must be lower at the last validation than at the first. The code accepts a rise of up to 0.02. Continuing was approved after seed 42 failed, before any 54E test score.

| Seed | U1, first and last | U2, first and last |
|---|---|---|
| 42 | 0.360, 0.570 failed | 0.165, 0.155 passed |
| 43 | 0.363, 0.741 failed | 0.172, 0.228 failed |
| 44 | 0.378, 0.512 failed | 0.186, 0.193 passed (within 0.02) |

All three seeds fail because of U1; U2 fails in seed 43 only. (Corrected 2026-12-26: U2 of seed 44 was first listed as failed.)

A1 and P pass in all seeds. Same data and duration, only the penalty is added in 54E:

| L_U1, mean of 3 seeds | Training (sampled preferences), first and last tenth | New recordings (centroid), epoch 10 and 100 |
|---|---|---|
| A1 | 0.219, 0.074 | 0.366, 0.243 |
| 54E | 0.219, 0.097 | 0.367, 0.608 |

**Corrected on 2026-12-26 (Exp80).** The two columns are not comparable: the training log averages the sampled preferences weighted by their U1 weight, the check uses the centroid. At the centroid L_U1 rises on the training recordings as well (0.36 to 0.60, new recordings 0.37 to 0.62). So the penalty damages the U1 objective at the centroid; it is not a generalisation failure. At U1 the loss stays low (0.27). Concentration of the outputs accompanies this but reproduces only 13 % of it.

All three seeds are reported. After L2 normalisation the encoder outputs of 54E point in almost one direction (variance below 0.05; this is not a small magnitude, see Exp80) at 10 of the 16 preferences. The probes standardise the features, so the accuracy does not show it.
