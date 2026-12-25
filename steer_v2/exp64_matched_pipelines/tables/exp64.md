## Family F, official probe, centroid, representation `heads` (ordinary accuracy / balanced accuracy)

| Model | MOSEI | MOSI | UR-FUNNY | MUsTARD |
|---|---|---|---|---|
| published | 74.5 | 51.2 | 60.5 | 55.8 |
| factorcl_ssl (Exp62) | – / – | 53.6 ± 1.5 / 56.2 ± 1.0 | 60.9 ± 0.8 / 60.9 ± 0.8 | 53.6 ± 5.0 / 54.7 ± 5.8 |
| SimCLR | – / – | 52.9 ± 0.2 / 54.8 ± 0.4 | 59.9 ± 1.5 / 59.9 ± 1.5 | 51.2 ± 1.5 / 52.2 ± 1.8 |
| P | – / – | 52.1 ± 2.4 / 54.4 ± 2.0 | 60.6 ± 0.6 / 60.7 ± 0.6 | 50.5 ± 3.0 / 51.7 ± 3.1 |
| A1 | – / – | – / – | – / – | 52.2 ± 1.3 / 53.5 ± 1.3 |
| 54E | – / – | – / – | – / – | 52.7 ± 2.1 / 55.0 ± 2.4 |
| untrained | 72.7 / 56.3 | 51.6 / 55.6 | 59.7 / 59.8 | 54.3 / 55.4 |
| raw | 79.5 / 70.3 | 69.5 / 70.8 | 61.9 / 61.9 | 58.0 / 55.1 |

Differences, mean (seed 42, 43, 44); * = at least 1 point and positive in the three seeds, balanced accuracy

| Difference | MOSEI | MOSI | UR-FUNNY | MUsTARD |
|---|---|---|---|---|
| P - official | – | -1.9 (-2.2, -0.5, -3.0) | -0.2 (+0.0, -0.5, -0.3) | -3.0 (-9.1, +2.5, -2.3) |
| 54E - official | – | – | – | +0.3 (-8.9, +3.2, +6.6) |
| P - SimCLR | – | -0.4 (-2.3, +2.3, -1.3) | +0.8 (-0.2, +2.3, +0.2) | -0.4 (+0.4, +0.4, -2.1) |
| conditioning, A1 - P | – | – | – | +1.8 (-0.2, +0.0, +5.5) |
| removal, 54E - A1 | – | – | – | +1.5 (+0.4, +0.7, +3.4) * |
| P - untrained | – | -1.2 (-2.6, +1.1, -2.2) | +0.9 (+0.4, +0.7, +1.6) | -3.7 (-3.2, -0.8, -7.0) |
| P - raw features | – | -16.4 (-17.8, -14.1, -17.4) | -1.2 (-1.8, -1.4, -0.5) | -3.4 (-2.9, -0.6, -6.7) |

## Family C, official probe, centroid, representation `enc` (balanced accuracy)

| Model | MOSEI | MOSI | UR-FUNNY | MUsTARD |
|---|---|---|---|---|
| published | – | 67.5 | 63.1 | 63.9 |
| comm (Exp62) | – | 65.9 ± 2.3 | 63.5 | 63.9 ± 2.4 |
| SimCLR | 69.8 | 62.2 ± 2.6 | 62.3 ± 1.7 | 59.2 ± 3.0 |
| P | – | 58.6 ± 2.6 | 62.3 ± 0.4 | 63.9 ± 3.8 |
| A1 | – | – | – | 62.7 ± 2.7 |
| 54E | – | – | – | 56.7 ± 2.0 |
| untrained | 62.1 | 58.9 | 61.6 | 53.5 |
| raw | 72.0 | 71.3 | 61.9 | 54.9 |

Differences, mean (seed 42, 43, 44); * = at least 1 point and positive in the three seeds

| Difference | MOSEI | MOSI | UR-FUNNY | MUsTARD |
|---|---|---|---|---|
| P - official | – | +58.6 (+60.7, +55.7, +59.3) * | +62.3 (+62.3) | +63.9 (+62.6, +60.9, +68.1) * |
| 54E - official | – | – | – | +56.7 (+55.2, +55.8, +59.0) * |
| P - SimCLR | – | -3.7 (-4.2, -6.3, -0.4) | -0.1 (-2.0, +1.6, +0.1) | +4.6 (+3.0, -1.1, +12.0) |
| conditioning, A1 - P | – | – | – | -1.2 (-3.0, +3.8, -4.4) |
| removal, 54E - A1 | – | – | – | -6.0 (-4.4, -8.9, -4.7) |
| P - untrained | – | -0.3 (+1.8, -3.2, +0.4) | +0.7 (+0.7, +1.0, +0.3) | +10.4 (+9.1, +7.4, +14.6) * |
| P - raw features | – | -12.7 (-10.5, -15.6, -12.0) | +0.3 (+0.4, +0.7, -0.1) | +8.9 (+7.7, +6.0, +13.2) * |

## Effect of the pipeline: P trained in each pipeline, CoMM probe, encoders joined, balanced accuracy

| Dataset | Exp58 pipeline | family C | family F | C - Exp58 | F - Exp58 |
|---|---|---|---|---|---|
| MOSEI | 70.8 ± 0.2 | – | – | – | – |
| UR-FUNNY | 63.7 ± 0.6 | 62.3 ± 0.4 | 59.5 ± 1.0 | -1.5 (-2.1, -0.6, -1.8) | -4.3 (-6.0, -2.9, -3.9) |

## Representation, CoMM probe, balanced accuracy, centroid, mean of the seeds

| Family | Dataset | Model | h1 | h2 | encoders | r1 | r2 | u1 | u2 | heads |
|---|---|---|---|---|---|---|---|---|---|---|
| F | MOSEI | untrained | 59.5 | 62.2 | 64.8 | – | – | – | – | – |
| F | MOSI | SimCLR | 53.4 | 58.1 | 58.9 | 53.9 | 56.2 | 52.0 | 55.5 | 53.7 |
| F | MOSI | P | 54.6 | 53.2 | 54.3 | 56.5 | 50.4 | 53.7 | 53.3 | 54.3 |
| F | MOSI | untrained | 53.8 | 62.5 | 62.2 | – | – | – | – | – |
| F | UR-FUNNY | SimCLR | 52.6 | 60.6 | 60.5 | 54.1 | 59.7 | 53.9 | 59.6 | 60.0 |
| F | UR-FUNNY | P | 55.0 | 58.8 | 59.5 | 55.7 | 59.0 | 54.9 | 58.6 | 60.6 |
| F | UR-FUNNY | untrained | 57.5 | 58.0 | 60.2 | – | – | – | – | – |
| F | MUsTARD | SimCLR | 56.3 | 56.5 | 57.0 | 57.8 | 56.6 | 52.1 | 52.4 | 54.4 |
| F | MUsTARD | P | 59.3 | 57.6 | 58.0 | 61.1 | 57.8 | 57.3 | 55.4 | 56.8 |
| F | MUsTARD | 54E | 56.4 | 58.7 | 55.8 | 59.3 | 59.6 | 56.7 | 57.8 | 61.9 |
| F | MUsTARD | untrained | 58.8 | 61.4 | 55.2 | – | – | – | – | – |
| C | MOSEI | SimCLR | 55.4 | 69.2 | 69.8 | 55.6 | 69.0 | 56.1 | 69.4 | 68.7 |
| C | MOSEI | untrained | 58.5 | 60.0 | 62.1 | – | – | – | – | – |
| C | MOSI | SimCLR | 56.0 | 61.3 | 62.2 | 56.1 | 58.9 | 54.2 | 60.4 | 56.5 |
| C | MOSI | P | 55.3 | 56.3 | 58.6 | 56.1 | 53.5 | 52.9 | 56.8 | 59.3 |
| C | MOSI | untrained | 52.4 | 58.2 | 58.9 | – | – | – | – | – |
| C | UR-FUNNY | SimCLR | 54.8 | 61.4 | 62.3 | 54.0 | 61.3 | 53.0 | 61.3 | 63.1 |
| C | UR-FUNNY | P | 52.0 | 61.4 | 62.3 | 50.0 | 59.0 | 50.0 | 61.0 | 62.9 |
| C | UR-FUNNY | untrained | 50.0 | 59.4 | 61.6 | – | – | – | – | – |
| C | MUsTARD | SimCLR | 54.2 | 58.0 | 59.2 | 58.5 | 57.4 | 53.7 | 53.9 | 55.4 |
| C | MUsTARD | P | 54.8 | 66.5 | 63.9 | 54.8 | 63.4 | 53.2 | 63.2 | 58.1 |
| C | MUsTARD | 54E | 51.8 | 58.2 | 56.7 | 58.3 | 60.3 | 54.4 | 61.9 | 59.4 |
| C | MUsTARD | untrained | 59.0 | 55.6 | 53.5 | – | – | – | – | – |
