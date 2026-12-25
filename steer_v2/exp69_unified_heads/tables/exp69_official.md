# Exp69: official protocols

FactorCL protocol: C = 1, fitted on train, ordinary accuracy; MOSEI label sentiment >= 0. CoMM protocol: C on validation, refit on train + validation, balanced accuracy; label sentiment > 0. All labels. Selected preference: V1 consensus of two seeds on our validation scores, evaluated on the third. Baselines reproduced in Exp62.

| Dataset | Protocol | Representation | P | A1 centroid | A1 selected | 54E centroid | 54E selected | Published / reproduced here: label-free |
|---|---|---|---|---|---|---|---|---|
| MOSEI sentiment, own pipeline | FactorCL: ordinary accuracy | [r1, u1, r2, u2] | 79.2 ± 0.3 | 79.2 ± 0.2 | 79.1 ± 0.5 | 79.2 ± 0.6 | 79.3 ± 0.5 | FactorCL-SSL 74.5 / 72.8 ± 0.6; majority 71.0 |
| MOSEI sentiment, own pipeline | FactorCL: ordinary accuracy | [h1, h2] | 79.0 ± 0.1 | 78.8 ± 0.6 | 78.8 ± 0.4 | 76.4 ± 2.3 | 77.7 ± 1.2 | FactorCL-SSL 74.5 / 72.8 ± 0.6; majority 71.0 |
| MOSEI sentiment, own pipeline | CoMM: balanced accuracy | [r1, u1, r2, u2] | 70.2 ± 0.3 | 70.5 ± 0.2 | 70.3 ± 0.4 | 69.9 ± 0.2 | 70.3 ± 0.5 | – / CoMM 69.4 ± 0.7 |
| MOSEI sentiment, own pipeline | CoMM: balanced accuracy | [h1, h2] | 70.8 ± 0.2 | 70.8 ± 0.6 | 70.8 ± 0.5 | 69.8 ± 0.7 | 70.4 ± 0.4 | – / CoMM 69.4 ± 0.7 |
| MOSEI sentiment, FactorCL pipeline | FactorCL: ordinary accuracy | [r1, u1, r2, u2] | 77.2 ± 0.1 | 77.2 ± 0.4 | 77.1 ± 0.5 | 76.5 ± 0.3 | 74.9 ± 0.5 | FactorCL-SSL 74.5 / 72.8 ± 0.6; majority 71.0 |
| MOSEI sentiment, FactorCL pipeline | FactorCL: ordinary accuracy | [h1, h2] | 77.1 ± 0.1 | 77.2 ± 0.2 | 77.1 ± 0.1 | 76.0 ± 0.9 | 75.4 ± 0.5 | FactorCL-SSL 74.5 / 72.8 ± 0.6; majority 71.0 |
| MOSEI sentiment, CoMM pipeline | CoMM: balanced accuracy | [r1, u1, r2, u2] | 68.9 ± 0.3 | 69.5 ± 0.1 | 69.2 ± 0.5 | 69.5 ± 0.4 | 69.7 ± 0.6 | – / CoMM 69.4 ± 0.7 |
| MOSEI sentiment, CoMM pipeline | CoMM: balanced accuracy | [h1, h2] | 69.4 ± 0.3 | 69.9 ± 0.2 | 69.6 ± 0.3 | 68.9 ± 0.8 | 69.6 ± 0.4 | – / CoMM 69.4 ± 0.7 |
| UR-FUNNY, own pipeline | FactorCL: ordinary accuracy | [r1, u1, r2, u2] | 63.1 ± 0.8 | 63.6 ± 1.8 | 63.1 ± 1.7 | 63.3 ± 0.4 | 63.7 ± 1.8 | FactorCL-SSL 60.5 / 60.9 ± 0.8 |
| UR-FUNNY, own pipeline | FactorCL: ordinary accuracy | [h1, h2] | 63.5 ± 0.6 | 63.5 ± 1.1 | 63.9 ± 1.4 | 64.0 ± 0.6 | 63.8 ± 0.8 | FactorCL-SSL 60.5 / 60.9 ± 0.8 |
| UR-FUNNY, own pipeline | CoMM: balanced accuracy | [r1, u1, r2, u2] | 63.0 ± 1.1 | 62.9 ± 0.7 | 63.4 ± 0.6 | 62.9 ± 0.5 | 63.4 ± 0.5 | CoMM 63.1 / 63.4 ± 0.7 |
| UR-FUNNY, own pipeline | CoMM: balanced accuracy | [h1, h2] | 63.7 ± 0.6 | 63.5 ± 1.1 | 63.3 ± 1.1 | 63.2 ± 1.5 | 63.7 ± 1.1 | CoMM 63.1 / 63.4 ± 0.7 |
| UR-FUNNY, FactorCL pipeline | FactorCL: ordinary accuracy | [r1, u1, r2, u2] | 60.6 ± 0.6 | 59.9 ± 0.7 | 60.4 ± 1.8 | 61.2 ± 0.6 | 60.5 ± 1.6 | FactorCL-SSL 60.5 / 60.9 ± 0.8 |
| UR-FUNNY, FactorCL pipeline | FactorCL: ordinary accuracy | [h1, h2] | 60.3 ± 0.5 | 59.9 ± 0.7 | 60.2 ± 0.9 | 60.3 ± 0.4 | 58.9 ± 2.1 | FactorCL-SSL 60.5 / 60.9 ± 0.8 |
| UR-FUNNY, CoMM pipeline | CoMM: balanced accuracy | [r1, u1, r2, u2] | 62.9 ± 0.6 | 63.0 ± 0.8 | 63.2 ± 1.0 | 63.2 ± 1.0 | 62.9 ± 1.2 | CoMM 63.1 / 63.4 ± 0.7 |
| UR-FUNNY, CoMM pipeline | CoMM: balanced accuracy | [h1, h2] | 62.3 ± 0.4 | 63.3 ± 0.8 | 63.0 ± 0.3 | 62.6 ± 0.8 | 63.0 ± 1.1 | CoMM 63.1 / 63.4 ± 0.7 |
| MOSI, FactorCL pipeline | FactorCL: ordinary accuracy | [r1, u1, r2, u2] | 51.9 ± 1.0 | 55.5 ± 2.6 | 56.7 ± 1.4 | 53.1 ± 4.2 | 54.2 ± 5.1 | FactorCL-SSL 51.2 / 53.6 ± 1.5 |
| MOSI, FactorCL pipeline | FactorCL: ordinary accuracy | [h1, h2] | 53.5 ± 0.5 | 55.2 ± 3.0 | 54.4 ± 2.7 | 54.0 ± 1.9 | 48.5 ± 1.5 | FactorCL-SSL 51.2 / 53.6 ± 1.5 |
| MOSI, CoMM pipeline | CoMM: balanced accuracy | [r1, u1, r2, u2] | 59.3 ± 5.5 | 62.6 ± 2.0 | 63.1 ± 0.3 | 60.8 ± 1.1 | 60.6 ± 0.9 | CoMM 67.5 / 65.9 ± 2.3 |
| MOSI, CoMM pipeline | CoMM: balanced accuracy | [h1, h2] | 58.6 ± 2.6 | 63.1 ± 1.8 | 63.9 ± 2.3 | 63.3 ± 1.6 | 61.1 ± 1.4 | CoMM 67.5 / 65.9 ± 2.3 |
| MUsTARD, FactorCL pipeline | FactorCL: ordinary accuracy | [r1, u1, r2, u2] | 50.5 ± 3.0 | 52.2 ± 1.3 | 51.7 ± 2.1 | 52.7 ± 2.1 | 54.1 ± 0.8 | FactorCL-SSL 55.8 / 53.6 ± 5.0 |
| MUsTARD, FactorCL pipeline | FactorCL: ordinary accuracy | [h1, h2] | 51.7 ± 5.6 | 53.6 ± 1.9 | 51.9 ± 0.4 | 54.1 ± 1.1 | 54.1 ± 2.5 | FactorCL-SSL 55.8 / 53.6 ± 5.0 |
| MUsTARD, CoMM pipeline | CoMM: balanced accuracy | [r1, u1, r2, u2] | 58.1 ± 3.9 | 61.2 ± 3.7 | 60.7 ± 2.7 | 59.4 ± 1.9 | 57.2 ± 5.6 | CoMM 63.9 / 63.9 ± 2.4 |
| MUsTARD, CoMM pipeline | CoMM: balanced accuracy | [h1, h2] | 63.9 ± 3.8 | 62.7 ± 2.7 | 62.0 ± 4.6 | 56.7 ± 2.0 | 61.3 ± 2.6 | CoMM 63.9 / 63.9 ± 2.4 |

## MM-IMDb, released multilabel probe of CoMM

One common preference for all genres, chosen on validation macro-F1. Published weighted F1 of CoMM with other backbones and data preparation is not directly comparable (Exp67).

| Model | Representation | Macro-F1, centroid | Weighted F1, centroid | Macro-F1, selected | Weighted F1, selected |
|---|---|---|---|---|---|
| P | [r1, u1, r2, u2] | 53.4 ± 0.2 | 60.4 ± 0.2 | – | – |
| P | [h1, h2] | 53.6 ± 0.1 | 60.4 ± 0.2 | – | – |
| A1 | [r1, u1, r2, u2] | 53.0 ± 0.6 | 60.3 ± 0.2 | 54.0 ± 0.3 | 61.2 ± 0.1 |
| A1 | [h1, h2] | 54.3 ± 0.2 | 60.7 ± 0.2 | 54.7 ± 0.2 | 61.2 ± 0.1 |
| 54E | [r1, u1, r2, u2] | 54.1 ± 0.1 | 61.2 ± 0.1 | 54.3 ± 0.1 | 61.4 ± 0.2 |
| 54E | [h1, h2] | 53.0 ± 1.1 | 60.3 ± 0.5 | 54.1 ± 0.4 | 60.7 ± 0.2 |
| CoMM | own output, best on validation | 53.7 ± 0.3 | 60.8 ± 0.2 | – | – |
| FactorCL | own output, best on validation | 53.1 ± 0.1 | 61.0 ± 0.2 | – | – |
| SimCLR | own output, best on validation | 55.2 ± 0.8 | 61.7 ± 0.4 | – | – |
