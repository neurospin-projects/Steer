# EXP75: matched-representation comparison (existing checkpoints, no training)

2026-12-25, written before any new score. **Exploratory**: the encoder and four-head scores of P, A1 and 54E were already known; what is new is encoders + heads for all models and the heads of SimCLR, CoMM and FactorCL where missing.

## Question
In the tables of Exp69, 54E is read on its four projection heads, while SimCLR, P and often FactorCL are read on their encoder outputs. Does the remaining gap come from the representation that was learned, or from the place where it is read?

## Three formats, the same for all models
| Model | E, encoders | H, heads | E + H |
|---|---|---|---|
| SimCLR | [h1, h2] | [u1, u2], its only trained heads | all four |
| FactorCL | [h1, h2] | the projections evaluated by the released code | both |
| CoMM | the fused output (it has one fusion encoder; no separate head-free pair exists) | its projection head applied to it | both |
| P, A1, 54E | [h1, h2] | [r1, u1, r2, u2] | all six |

Heads that were never trained are not used. Every block is normalised to length 1 and joined, then the probe standardises: unchanged code. Dimensions are reported; they are not equal, and E + H contains both others.

## Same budget
- Same probe, same regularisation grid, same labelled subsets, choice on validation (all labels) or by cross-validation inside the labelled rows (5-10 %).
- A baseline has **one** candidate per format. A1 and 54E are given twice: **at the centroid (one candidate, same budget)** and at the V1 preference chosen on two seeds and scored on the third (16 candidates, larger budget).
- No choice of format from test scores. A row "format chosen on validation" is given for every model.

## Reading, fixed now
Difference 54E - SimCLR (and each other baseline) in each format, with the paired 95 % interval of Exp69 (resampling of test units) and the three seeds. Better / worse needs both on the same side, as before.
- Worse in H and level or better in E: the gap is in the **readout**.
- Worse in E as well: the gap is in the **representation learned by the encoders**.
- E + H better than E for 54E but not for the baselines: the heads hold information that a linear probe does not find in the encoders.
- The same comparison for A1 says whether the variance penalty is responsible.
Encoder outputs of 54E are where the penalty acts, so a loss in E is expected from it (Exp68B). A linear probe measures what is linearly readable, not information.

Main budget: all labels. 5-10 % beside it. Data: MM-IMDb (AP and released F1), MOSEI (own, FactorCL, CoMM pipelines, and without neutral samples), UR-FUNNY; TriFeature if the stored features allow it; AV-MNIST when its models are complete. The primary representation of the paper, [r1, u1, r2, u2], was fixed in advance and does not change with this result.
