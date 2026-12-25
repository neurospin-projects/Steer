# EXP63: under the published protocols our existing models exceed the published scores, but so do raw features

2026-12-25, Stage 2, no training. Models of Exp53 and Exp58 (seeds 42, 43, 44; specialists seed 42), UR-FUNNY and MOSEI. **These are evaluation-only adaptations**, not reproductions: preprocessing, augmentation and encoders are those of Exp58. The probes are the published ones: FactorCL's notebook probe and CoMM's own `linear_probe.py`.

## Answers

1. **Do our representations look better under the official evaluation? Yes, a lot on MOSEI.** P scores 79.0 ± 0.1 with FactorCL's rule (published FactorCL-SSL 74.5 ± 0.1, supervised 77.8) and 63.5 on UR-FUNNY (published 60.5). With CoMM's rule P scores 63.7 ± 0.6 on UR-FUNNY (published 63.1 ± 0.65).
2. **Which difference explains most?** On MOSEI: counting neutral as positive with ordinary accuracy, +8.2 points; sentiment alone instead of seven tasks, +4.2; all labels instead of 5 %, +2.2. The type of probe changes at most 0.2 points on average for P, the representation at most 1.
3. **Is P competitive? Yes**, with both published methods and with our own retrained FactorCL and CoMM.
4. **Is 54E competitive? On UR-FUNNY yes (63.2-64.0). On MOSEI at the centroid it is weaker and unstable** under FactorCL's probe (76.4 ± 2.3, against 79.0 for P); at U1 it recovers P's level under CoMM's probe (70.9). FactorCL's probe uses C = 1 without scaling, which penalises the low-variance directions that 54E creates.
5. **Does vision help?** Vision alone is at 55-58 on UR-FUNNY and 58-61 on MOSEI sentiment. Joined to text it changes the score by -0.4 to +1.8 points. Details in EXP65.
6. **What still needs training (Stage 5)?** The effect of the official augmentation, encoder form, scaling and optimiser.

**The important control.** Averaged raw input features, without any encoder, score **79.3** on MOSEI (FactorCL rule) and **64.2** on UR-FUNNY (CoMM rule): as much as P. On these two benchmarks no self-supervised model here beats averaged word vectors when all labels are used. With 5-10 % of the labels the encoders do help (Table C: UR-FUNNY, FactorCL probe, 60.2 against 56.7; MOSEI 77.0 against 73.9).

## Table A. Our existing models under the published probes, 100 % of the labels, encoders joined, centroid

| Model | UR-FUNNY, factorcl, accuracy | UR-FUNNY, comm, balanced | UR-FUNNY, ours, balanced | MOSEI sentiment, factorcl, neutral positive, accuracy | MOSEI sentiment, factorcl, neutral positive, balanced | MOSEI sentiment, comm, balanced | MOSEI sentiment, ours, balanced |
|---|---|---|---|---|---|---|---|
| published FactorCL-SSL | 60.5 ± 0.8 | – | – | 74.5 ± 0.1 | – | – | – |
| published CoMM | – | 63.1 ± 0.65 | – | – | – | – | – |
| length | 52.3 | 50.0 | 52.4 | 71.0 | 50.0 | 54.5 | 55.4 |
| raw | 60.5 | 64.2 | 62.1 | 79.3 | 70.3 | 71.8 | 72.0 |
| untrained | 59.1 | 58.2 | 59.5 | 75.0 | 61.9 | 65.1 | 65.4 |
| specialist vision | 57.1 | 56.7 | 57.3 | 70.9 | 50.4 | 59.2 | 58.7 |
| specialist text | 62.5 | 63.6 | 63.3 | 78.2 | 68.3 | 70.5 | 70.3 |
| specialist shared_controlled | 59.9 | 59.7 | 60.2 | 78.1 | 66.3 | 69.2 | 69.1 |
| specialist joint | 64.7 | 64.1 | 63.9 | 78.7 | 68.7 | 70.7 | 70.4 |
| SimCLR | 63.2 ± 0.6 | 63.6 ± 0.9 | 63.2 ± 0.5 | 79.3 ± 0.4 | 70.5 ± 0.5 | 71.1 ± 0.2 | 71.2 ± 0.3 |
| CoMM | 62.6 ± 0.6 | 62.8 ± 0.5 | 62.9 ± 0.6 | 77.0 ± 0.3 | 64.2 ± 0.4 | 67.6 ± 0.3 | 66.7 ± 0.6 |
| FactorCL | 62.9 ± 1.5 | 63.2 ± 1.2 | 63.4 ± 1.6 | 78.6 ± 0.2 | 68.4 ± 0.2 | 69.3 ± 0.4 | 69.8 ± 0.8 |
| P | 63.5 ± 0.6 | 63.7 ± 0.6 | 63.7 ± 0.7 | 79.0 ± 0.1 | 69.2 ± 0.4 | 70.8 ± 0.2 | 70.7 ± 0.3 |
| A1 | 63.5 ± 1.1 | 63.5 ± 1.1 | 63.6 ± 1.6 | 78.8 ± 0.6 | 68.7 ± 1.2 | 70.8 ± 0.6 | 70.5 ± 0.8 |
| 54E | 64.0 ± 0.6 | 63.2 ± 1.5 | 63.7 ± 0.8 | 76.4 ± 2.3 | 62.5 ± 4.5 | 69.8 ± 0.7 | 69.3 ± 0.5 |

## Table B. Representation (CoMM probe, balanced accuracy, label > 0, 100 %, centroid)

| Dataset | Model | h1 | h2 | enc | r1 | r2 | u1 | u2 | heads |
|---|---|---|---|---|---|---|---|---|---|
| UR-FUNNY | untrained | 55.8 | 59.1 | 58.2 | – | – | – | – | – |
| UR-FUNNY | SimCLR | 54.5 ± 1.2 | 62.2 ± 1.1 | 63.6 ± 0.9 | – | – | 53.8 ± 0.7 | 62.5 ± 0.8 | – |
| UR-FUNNY | FactorCL | 57.9 ± 1.2 | 61.4 ± 1.0 | 63.2 ± 1.2 | – | – | – | – | – |
| UR-FUNNY | P | 56.1 ± 0.4 | 62.5 ± 0.7 | 63.7 ± 0.6 | 55.4 ± 0.8 | 62.5 ± 0.7 | 53.5 ± 0.6 | 63.3 ± 1.6 | 63.0 ± 1.1 |
| UR-FUNNY | A1 | 54.9 ± 1.4 | 62.1 ± 0.3 | 63.5 ± 1.1 | 53.4 ± 3.0 | 61.3 ± 0.6 | 55.0 ± 0.2 | 62.9 ± 1.4 | 62.9 ± 0.7 |
| UR-FUNNY | 54E | 56.7 ± 1.0 | 62.6 ± 0.8 | 63.2 ± 1.5 | 55.8 ± 0.7 | 61.7 ± 0.7 | 53.5 ± 0.1 | 62.9 ± 0.7 | 62.9 ± 0.5 |
| MOSEI sentiment | untrained | 58.2 | 63.1 | 65.1 | – | – | – | – | – |
| MOSEI sentiment | SimCLR | 59.5 ± 1.0 | 70.5 ± 0.2 | 71.1 ± 0.2 | – | – | 59.2 ± 0.8 | 70.0 ± 0.1 | – |
| MOSEI sentiment | FactorCL | 60.1 ± 0.1 | 69.0 ± 0.1 | 69.3 ± 0.4 | – | – | – | – | – |
| MOSEI sentiment | P | 60.7 ± 0.8 | 70.3 ± 0.4 | 70.8 ± 0.2 | 59.3 ± 0.2 | 69.5 ± 0.3 | 57.6 ± 0.1 | 70.1 ± 0.6 | 70.2 ± 0.3 |
| MOSEI sentiment | A1 | 60.6 ± 1.2 | 70.3 ± 0.2 | 70.8 ± 0.6 | 59.5 ± 0.5 | 69.8 ± 0.1 | 58.6 ± 1.0 | 70.1 ± 0.2 | 70.5 ± 0.2 |
| MOSEI sentiment | 54E | 59.2 ± 0.4 | 70.1 ± 0.3 | 69.8 ± 0.7 | 58.8 ± 0.5 | 69.8 ± 0.3 | 56.5 ± 2.3 | 70.5 ± 0.4 | 69.9 ± 0.2 |

## Table C. Label efficiency under the published probes, encoders joined, centroid. The CoMM probe always uses all validation labels

| Dataset | Model | factorcl 5 % | factorcl 10 % | factorcl 100 % | comm 5 % | comm 10 % | comm 100 % |
|---|---|---|---|---|---|---|---|
| UR-FUNNY | raw | 56.7 | 57.2 | 60.5 | 58.1 | 61.4 | 64.2 |
| UR-FUNNY | untrained | 55.7 | 56.7 | 59.1 | 57.5 | 57.6 | 58.2 |
| UR-FUNNY | SimCLR | 59.7 ± 0.4 | 61.3 ± 0.4 | 63.2 ± 0.6 | 60.8 ± 0.8 | 61.6 ± 0.3 | 63.6 ± 0.9 |
| UR-FUNNY | CoMM | 59.6 ± 0.3 | 62.1 ± 0.7 | 62.6 ± 0.6 | 61.8 ± 0.1 | 62.1 ± 0.7 | 62.8 ± 0.5 |
| UR-FUNNY | FactorCL | 58.5 ± 1.4 | 60.0 ± 1.0 | 62.9 ± 1.5 | 60.5 ± 0.7 | 61.5 ± 0.2 | 63.2 ± 1.2 |
| UR-FUNNY | P | 60.2 ± 0.4 | 61.7 ± 0.7 | 63.5 ± 0.6 | 61.6 ± 0.9 | 61.9 ± 1.0 | 63.7 ± 0.6 |
| UR-FUNNY | A1 | 59.9 ± 0.3 | 61.5 ± 0.5 | 63.5 ± 1.1 | 60.7 ± 1.2 | 61.8 ± 0.1 | 63.5 ± 1.1 |
| UR-FUNNY | 54E | 59.3 ± 0.3 | 61.2 ± 0.1 | 64.0 ± 0.6 | 60.9 ± 0.4 | 61.9 ± 0.1 | 63.2 ± 1.5 |
| MOSEI sentiment | raw | 73.9 | 75.8 | 79.3 | 69.9 | 70.0 | 71.8 |
| MOSEI sentiment | untrained | 72.6 | 72.9 | 75.0 | 53.7 | 63.8 | 65.1 |
| MOSEI sentiment | SimCLR | 76.6 ± 0.1 | 77.3 ± 0.1 | 79.3 ± 0.4 | 69.7 ± 0.1 | 69.9 ± 0.0 | 71.1 ± 0.2 |
| MOSEI sentiment | CoMM | 75.2 ± 0.2 | 75.4 ± 0.1 | 77.0 ± 0.3 | 67.5 ± 0.4 | 67.7 ± 0.4 | 67.6 ± 0.3 |
| MOSEI sentiment | FactorCL | 74.6 ± 0.5 | 76.2 ± 0.2 | 78.6 ± 0.2 | 68.7 ± 0.4 | 68.7 ± 0.4 | 69.3 ± 0.4 |
| MOSEI sentiment | P | 77.0 ± 0.2 | 77.5 ± 0.3 | 79.0 ± 0.1 | 69.9 ± 0.3 | 70.0 ± 0.1 | 70.8 ± 0.2 |
| MOSEI sentiment | A1 | 76.4 ± 0.5 | 76.9 ± 0.6 | 78.8 ± 0.6 | 69.6 ± 0.2 | 70.1 ± 0.3 | 70.8 ± 0.6 |
| MOSEI sentiment | 54E | 73.0 ± 1.2 | 73.8 ± 1.6 | 76.4 ± 2.3 | 68.5 ± 1.6 | 69.3 ± 0.9 | 69.8 ± 0.7 |

## Table D. What each protocol choice changes for P (encoders joined, centroid), points, one change at a time

| Change | UR-FUNNY | MOSEI sentiment |
|---|---|---|
| balanced -> ordinary accuracy (same predictions, our probe) | -0.0 | -0.1 |
| neutral negative -> positive (ordinary accuracy, FactorCL probe) | – | +8.2 |
| neutral negative -> positive (balanced, FactorCL probe) | – | -1.7 |
| 5 % -> 100 % of the labels (our probe, balanced) | +3.6 | +2.2 |
| our probe -> CoMM probe (balanced) | +0.0 | +0.1 |
| our probe -> FactorCL probe (balanced) | -0.2 | +0.2 |
| encoders -> four heads (our probe, balanced) | -0.7 | -1.0 |
| seven tasks -> sentiment alone (our probe, balanced, 100 %) | – | +4.2 |

## Table E. Vertices and centroid, CoMM probe, balanced accuracy, 100 %

| Dataset | Model | Representation | centroid | R | U1 | U2 | largest - smallest |
|---|---|---|---|---|---|---|---|
| UR-FUNNY | A1 | enc | 63.5 ± 1.1 | 63.2 ± 1.1 | 63.4 ± 0.9 | 63.2 ± 0.7 | 0.3 |
| UR-FUNNY | A1 | heads | 62.9 ± 0.7 | 63.5 ± 1.6 | 63.6 ± 0.7 | 63.4 ± 0.6 | 0.8 |
| UR-FUNNY | 54E | enc | 63.2 ± 1.5 | 62.5 ± 0.2 | 63.6 ± 1.0 | 63.8 ± 1.3 | 1.3 |
| UR-FUNNY | 54E | heads | 62.9 ± 0.5 | 63.2 ± 0.8 | 63.1 ± 0.6 | 63.4 ± 0.6 | 0.5 |
| MOSEI sentiment | A1 | enc | 70.8 ± 0.6 | 70.7 ± 0.7 | 70.7 ± 0.7 | 70.8 ± 0.4 | 0.2 |
| MOSEI sentiment | A1 | heads | 70.5 ± 0.2 | 69.6 ± 0.4 | 70.6 ± 0.3 | 70.1 ± 0.3 | 0.9 |
| MOSEI sentiment | 54E | enc | 69.8 ± 0.7 | 69.5 ± 0.1 | 70.9 ± 0.1 | 67.5 ± 1.1 | 3.4 |
| MOSEI sentiment | 54E | heads | 69.9 ± 0.2 | 69.9 ± 0.5 | 70.5 ± 0.4 | 67.5 ± 1.0 | 3.1 |

Notes: "comm" and "ours" choose C with all validation labels, also at 5 and 10 %; the strict budget is in Exp58 and Exp66. SimCLR has no shared heads, FactorCL and CoMM have other heads: empty cells.
