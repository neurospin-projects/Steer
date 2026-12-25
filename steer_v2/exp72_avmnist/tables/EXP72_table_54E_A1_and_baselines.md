# EXP72: AV-MNIST, 54E and A1 against every baseline, four heads, three seeds

## 100 % of the labels

| Method (representation) | Centroid or only score | Selected | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Reproducible span | Rank correlation |
|---|---|---|---|---|---|---|---|---|---|
| P, four heads (heads) | 71.3 | – | – | – | – | – | – | – | – |
| P (heads) | 71.3 | – | – | – | – | – | – | – | – |
| SimCLR (enc) | 68.0 | – | – | – | – | – | – | – | – |
| CLIP (enc) | 70.9 | – | – | – | – | – | – | – | – |
| GMC (enc) | 67.7 | – | – | – | – | – | – | – | – |
| FactorCL (cat) | 71.2 | – | – | – | – | – | – | – | – |
| CoMM (cat) | 66.0 | – | – | – | – | – | – | – | – |
| input features (cat) | 64.5 | – | – | – | – | – | – | – | – |
| A1 | 71.5 | 71.4 | 75/0/25 | 75/25/0 | 50/0/50 | 75/0/25 | 75/25/0 | 0.3 [-0.0, 0.5] | 0.64 |
| 54E | 71.5 | 71.4 | centroid | 25/25/50 | 75/25/0 | centroid | centroid | 2.0 [1.5, 2.4] | 0.67 |

Selected minus baseline (95 % interval):

| Model | P | SimCLR | CLIP | GMC | FactorCL | CoMM | input features |
|---|---|---|---|---|---|---|---|
| A1 | +0.1 [-0.3, +0.4] level | +3.4 [+2.8, +4.0] better | +0.5 [+0.1, +0.9] level | +3.7 [+3.1, +4.3] better | +0.2 [-0.2, +0.7] level | +5.4 [+4.7, +6.1] better | +7.0 [+6.0, +7.8] better |
| 54E | +0.1 [-0.3, +0.5] level | +3.4 [+2.9, +3.9] better | +0.5 [+0.0, +1.0] better | +3.7 [+3.1, +4.3] better | +0.2 [-0.2, +0.6] level | +5.4 [+4.8, +6.1] better | +7.0 [+6.1, +7.8] better |

All 16 preferences, mean of three seeds:

| Preference R/U1/U2 | A1 | 54E |
|---|---|---|
| U2 | 71.1 | 69.3 |
| 0/25/75 | 71.2 | 69.8 |
| 0/50/50 | 71.3 | 70.1 |
| 0/75/25 | 71.3 | 70.2 |
| U1 | 71.3 | 70.2 |
| 25/0/75 | 71.4 | 70.6 |
| 25/25/50 | 71.5 | 71.0 |
| 25/50/25 | 71.5 | 71.2 |
| 25/75/0 | 71.4 | 71.1 |
| 50/0/50 | 71.3 | 71.2 |
| 50/25/25 | 71.4 | 71.4 |
| 50/50/0 | 71.3 | 71.1 |
| 75/0/25 | 71.4 | 71.4 |
| 75/25/0 | 71.4 | 71.1 |
| R | 71.2 | 71.1 |
| centroid | 71.5 | 71.5 |

## 5-10 % of the labels

| Method (representation) | Centroid or only score | Selected | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Reproducible span | Rank correlation |
|---|---|---|---|---|---|---|---|---|---|
| P, four heads (heads) | 68.2 | – | – | – | – | – | – | – | – |
| P (heads) | 68.2 | – | – | – | – | – | – | – | – |
| SimCLR (enc) | 61.7 | – | – | – | – | – | – | – | – |
| CLIP (enc) | 69.2 | – | – | – | – | – | – | – | – |
| GMC (enc) | 63.0 | – | – | – | – | – | – | – | – |
| FactorCL (cat) | 68.0 | – | – | – | – | – | – | – | – |
| CoMM (cat) | 63.2 | – | – | – | – | – | – | – | – |
| input features (cat) | 60.6 | – | – | – | – | – | – | – | – |
| A1 | 68.3 | 68.5 | 50/0/50 | 75/0/25 | R | 75/0/25 | 75/0/25 | 0.4 [0.2, 0.6] | 0.81 |
| 54E | 68.0 | 68.3 | 75/25/0 | R | 50/50/0 | 75/25/0 | 75/25/0 | 3.4 [3.0, 3.8] | 0.90 |

Selected minus baseline (95 % interval):

| Model | P | SimCLR | CLIP | GMC | FactorCL | CoMM | input features |
|---|---|---|---|---|---|---|---|
| A1 | +0.3 [+0.0, +0.5] better | +6.7 [+6.3, +7.2] better | -0.7 [-1.0, -0.4] worse | +5.5 [+5.0, +5.9] better | +0.5 [+0.1, +0.9] better | +5.2 [+4.8, +5.7] better | +7.8 [+7.1, +8.4] better |
| 54E | +0.1 [-0.2, +0.4] level | +6.6 [+6.1, +7.0] better | -0.9 [-1.3, -0.5] worse | +5.3 [+4.8, +5.7] better | +0.3 [-0.1, +0.7] level | +5.1 [+4.6, +5.6] better | +7.6 [+7.0, +8.3] better |

All 16 preferences, mean of three seeds:

| Preference R/U1/U2 | A1 | 54E |
|---|---|---|
| U2 | 68.1 | 64.8 |
| 0/25/75 | 68.1 | 65.5 |
| 0/50/50 | 68.1 | 65.8 |
| 0/75/25 | 68.2 | 65.9 |
| U1 | 68.1 | 65.9 |
| 25/0/75 | 68.3 | 66.9 |
| 25/25/50 | 68.3 | 67.6 |
| 25/50/25 | 68.3 | 67.7 |
| 25/75/0 | 68.2 | 67.6 |
| 50/0/50 | 68.5 | 67.7 |
| 50/25/25 | 68.4 | 68.3 |
| 50/50/0 | 68.3 | 68.2 |
| 75/0/25 | 68.5 | 68.3 |
| 75/25/0 | 68.4 | 68.3 |
| R | 68.5 | 68.1 |
| centroid | 68.3 | 68.0 |
