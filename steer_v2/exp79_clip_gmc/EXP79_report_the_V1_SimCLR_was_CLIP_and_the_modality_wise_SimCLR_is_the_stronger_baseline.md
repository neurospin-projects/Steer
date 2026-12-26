# EXP79: the V1 "SimCLR" was CLIP; training each modality alone is the stronger baseline

CLIP and GMC, seeds 42, 43, 44, on all datasets. All tasks: [table](tables/EXP79_table_CLIP_and_GMC.md).

## Why SimCLR looks so much better than in V1
- On the real datasets V1 called `clip` "SimCLR": it aligns the two modalities. The present SimCLR trains each modality alone with its own augmented view.
- Alignment keeps what is common to both modalities. On TriFeature CLIP gives shape 100, deformation 42.0, texture 11.4; SimCLR gives 98.9, 46.5, 70.5.
- The real tasks depend much on one modality (text), and the input features are already strong: on MOSEI sentiment they reach 79.0 without training.
- Evaluation also changed: encoders and 100 % of the labels.

| 100 % of the labels | CLIP | GMC | SimCLR | FactorCL | CoMM | 54E |
|---|---|---|---|---|---|---|
| MOSEI, non-neutral, own pipeline | 74.3 | 74.1 | 78.5 | 76.1 | 72.7 | 77.1 |
| UR-FUNNY, own pipeline | 60.2 | 59.9 | 63.2 | 62.9 | 62.9 | 64.0 |
| AV-MNIST | 70.9 | 67.7 | 68.0 | 71.2 | 66.0 | 71.4 |
| MM-IMDb, weighted F1 | 60.3 | 60.2 | 61.9 | 61.0 | 60.8 | 61.4 |
| MM-IMDb, mean AP | 61.0 | 59.0 | 61.4 | 61.0 | 60.1 | 60.0 |
| TriFeature, texture | 11.4 | 28.3 | 70.5 | 63.5 | 65.3 | 67.8 |

## Where they are strong
- **CLIP on AV-MNIST:** best method with 5 to 10 % of the labels (69.2), and best with encoders and heads joined at 100 % (72.2).
- **GMC in FactorCL's pipeline:** better than 54E on MOSEI sentiment (72.3 against 70.0) and MUsTARD (60.6 against 52.2).

## Check
CLIP seed 42 on MOSEI and UR-FUNNY repeats an older run: 105 common scores per dataset, difference 0.
