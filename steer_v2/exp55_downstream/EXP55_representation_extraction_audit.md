# EXP55 extraction audit: the frozen features are correct and reproduce the published probes

| check | result |
|---|---|
| dimensions, read from the weights | h1, h2: 256; r1, r2, u1, u2: 128; both concatenations: 512 |
| contextual models | SimCLR, CLIP, FactorCL: 1,024; CoMM: 512 (one fused vector); STEER V2.0: encoders 512, heads 256, concatenations 1,024 |
| length of every STEER block | 1 (within 1e-6): the model itself normalises encoders and heads |
| SHA-256 of all weights and buffers before and after extraction | identical, 22 models |
| mode | evaluation mode, no gradient, clean images, same image order for every model and preference |
| preferences | 15 grid points and the exact centroid, 16 distinct points |
| overlap between probe training, validation, test and held-out | 0 images |
| published linear probes recomputed (96 cells of A1, C1, 54E, 54B) | median difference 0.0; largest 0.57 points held-out, 1.0 on test (two images) |
| labelled subsets | nested; at 5 % and more, exactly balanced; at 1 %, 1 to 2 images per class for shape, 2 to 3 for the others |
| multilabel and regression paths of the generic code | run on synthetic data |

**Order of operations:** block -> L2 per block -> concatenation -> standardisation fitted on the labelled images -> probe. Earlier evaluations used the same order for single blocks.

**Normalisation convention.** STEER blocks already have length 1, so the original convention and the per-block one give the same features. The scores agree within 0.6 points except in one cell (54E, heads at R, deformation: 3.2 points). There, rounding errors of 1e-7 changed one validation answer and so the chosen C. This shows how flat the validation score is, not a different normalisation.

**Without feature standardisation** (small directions stay small):

| model | representation | task | C, standardised/not | R, standardised/not | U1, standardised/not | U2, standardised/not |
|---|---|---|---|---|---|---|
| P | four heads | shape | 100.0/100.0 [100.0/100.0] | - | - | - |
| P | four heads | deformation | 80.3/74.8 [79.5/72.5] | - | - | - |
| P | four heads | texture | 63.2/63.4 [58.0/57.5] | - | - | - |
| P | both encoders | shape | 99.9/99.8 [100.0/100.0] | - | - | - |
| P | both encoders | deformation | 72.9/72.7 [75.0/75.0] | - | - | - |
| P | both encoders | texture | 68.8/67.7 [62.5/62.0] | - | - | - |
| A1 | four heads | shape | 100.0/100.0 [100.0/100.0] | 100.0/100.0 [100.0/100.0] | 100.0/100.0 [100.0/100.0] | 99.9/99.9 [100.0/100.0] |
| A1 | four heads | deformation | 79.4/77.6 [76.5/76.0] | 74.9/75.5 [74.5/74.0] | 79.5/79.5 [77.0/78.5] | 78.4/78.4 [76.0/76.5] |
| A1 | four heads | texture | 64.7/63.8 [67.0/66.0] | 61.5/61.1 [59.0/59.5] | 67.6/67.6 [70.0/65.5] | 66.3/66.6 [68.0/67.5] |
| A1 | both encoders | shape | 100.0/99.9 [100.0/100.0] | 100.0/100.0 [100.0/100.0] | 100.0/100.0 [99.5/99.5] | 100.0/100.0 [99.5/99.5] |
| A1 | both encoders | deformation | 72.9/72.5 [76.0/74.0] | 67.3/69.3 [63.5/67.5] | 74.1/73.4 [74.0/73.5] | 73.5/72.9 [73.0/71.0] |
| A1 | both encoders | texture | 69.8/70.5 [66.5/67.5] | 66.0/65.8 [64.5/67.5] | 70.8/71.9 [68.5/69.5] | 71.9/72.1 [68.0/70.0] |
| C1 | four heads | shape | 99.9/99.9 [100.0/100.0] | 100.0/100.0 [100.0/100.0] | 99.6/99.5 [99.5/99.5] | 99.2/99.2 [98.0/98.5] |
| C1 | four heads | deformation | 76.6/76.6 [78.0/79.5] | 69.8/68.7 [75.5/75.0] | 77.1/76.7 [78.5/78.0] | 76.4/76.3 [76.0/75.5] |
| C1 | four heads | texture | 59.7/59.6 [65.0/63.5] | 48.7/49.0 [46.0/51.0] | 59.7/61.9 [60.0/63.0] | 61.4/61.3 [63.0/62.0] |
| C1 | both encoders | shape | 99.9/100.0 [100.0/100.0] | 100.0/100.0 [100.0/100.0] | 99.1/99.1 [99.5/100.0] | 99.2/98.4 [100.0/99.0] |
| C1 | both encoders | deformation | 72.2/71.6 [71.0/73.0] | 67.8/67.4 [66.5/66.0] | 73.3/71.7 [75.0/75.0] | 72.1/72.1 [76.0/75.0] |
| C1 | both encoders | texture | 70.0/68.7 [69.0/67.0] | 54.1/53.8 [54.5/52.5] | 71.9/71.6 [71.5/69.0] | 72.5/72.4 [69.0/70.0] |
| 54E | four heads | shape | 100.0/100.0 [100.0/100.0] | 100.0/100.0 [100.0/100.0] | 98.4/98.2 [97.5/97.5] | 94.5/94.7 [92.5/92.5] |
| 54E | four heads | deformation | 77.9/78.1 [80.0/79.5] | 39.3/42.1 [43.0/46.5] | 81.1/81.0 [76.5/76.0] | 49.9/48.9 [52.5/50.0] |
| 54E | four heads | texture | 64.5/63.7 [62.0/61.5] | 29.9/30.4 [30.5/28.0] | 54.3/51.8 [58.0/60.0] | 72.7/72.7 [72.5/73.0] |
| 54E | both encoders | shape | 99.9/99.9 [100.0/100.0] | 100.0/99.7 [100.0/100.0] | 99.3/98.3 [98.0/97.0] | 94.5/96.7 [92.0/97.5] |
| 54E | both encoders | deformation | 70.3/72.4 [74.0/72.0] | 40.6/10.0 [45.5/10.0] | 73.2/74.9 [72.5/77.5] | 50.9/50.0 [57.5/54.5] |
| 54E | both encoders | texture | 66.8/65.3 [70.0/65.5] | 28.6/10.0 [25.0/10.0] | 58.3/54.2 [55.5/55.5] | 72.8/72.9 [67.0/69.5] |
| 54B | four heads | shape | 96.3/96.6 [95.5/95.0] | 100.0/100.0 [100.0/100.0] | 92.7/93.3 [90.5/91.5] | 88.4/87.4 [89.0/87.0] |
| 54B | four heads | deformation | 74.0/73.9 [77.0/75.0] | 43.1/43.2 [44.5/46.5] | 80.5/80.2 [80.5/80.5] | 54.1/53.7 [54.0/53.0] |
| 54B | four heads | texture | 61.6/61.9 [65.5/66.0] | 28.5/28.9 [26.0/24.0] | 53.8/53.5 [52.5/49.5] | 69.0/68.4 [67.5/66.5] |
| 54B | both encoders | shape | 99.1/98.7 [98.5/98.5] | 99.9/99.6 [100.0/99.5] | 98.2/94.5 [99.0/94.5] | 90.5/93.9 [91.0/93.5] |
| 54B | both encoders | deformation | 67.8/69.7 [66.5/70.0] | 44.7/10.0 [40.0/10.0] | 73.1/75.5 [71.0/78.5] | 57.2/53.0 [59.5/59.0] |
| 54B | both encoders | texture | 67.7/68.0 [67.5/68.5] | 24.8/10.0 [20.5/10.0] | 54.6/51.7 [53.0/53.0] | 71.3/73.9 [67.5/70.5] |

Nearly all cells move by less than 3 points. The exception is important: in 54E and 54B, encoders at R, deformation and texture fall to chance (10 %) without standardisation, and to 25 to 45 % with it. What remains of them at R sits in very small directions. At U1 and U2 shape stays readable even without standardisation.
