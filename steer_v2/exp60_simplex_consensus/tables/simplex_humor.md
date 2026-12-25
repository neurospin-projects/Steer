## Table 1. Benchmark, 100 % (validation split), balanced accuracy, mean of 3 seeds

| method | humor |
|---|---|
| SimCLR | 62.5 |
| CoMM | 62.5 |
| FactorCL | 63.4 |
| P | 63.2 |
| A1, centroid | 62.9 |
| A1, consensus | 63.1 |
| 54E, centroid | 63.0 |
| 54E, consensus | 63.2 |

## Table 1. Benchmark, strict 5 and 10 %, balanced accuracy, mean of 3 seeds

| method | humor |
|---|---|
| SimCLR | 61.1 |
| CoMM | 60.9 |
| FactorCL | 60.5 |
| P | 60.8 |
| A1, centroid | 60.5 |
| A1, consensus | 60.6 |
| 54E, centroid | 60.5 |
| 54E, consensus | 60.4 |

## Table 2. 54E at the 16 preferences, 100 % labels, representation of the task: validation / test, mean of 3 seeds

| preference (R, U1, U2) | humor [u2] |
|---|---|
| centroid | 62.7 / 63.0 |
| (1.00, 0.00, 0.00) | 61.9 / 62.7 |
| (0.00, 1.00, 0.00) | 62.6 / 63.3 |
| (0.00, 0.00, 1.00) | 62.8 / 63.3 |
| (0.25, 0.25, 0.50) | 62.5 / 63.2 |
| (0.25, 0.50, 0.25) | 62.8 / 63.3 |
| (0.25, 0.75, 0.00) | 62.9 / 63.0 |
| (0.25, 0.00, 0.75) | 62.8 / 63.0 |
| (0.50, 0.25, 0.25) | 62.4 / 62.6 |
| (0.50, 0.50, 0.00) | 63.1 / 63.0 |
| (0.50, 0.00, 0.50) | 62.6 / 63.0 |
| (0.75, 0.25, 0.00) | 62.7 / 62.3 |
| (0.75, 0.00, 0.25) | 62.5 / 62.6 |
| (0.00, 0.25, 0.75) | 63.0 / 63.2 ★ |
| (0.00, 0.50, 0.50) | 63.1 / 63.3 |
| (0.00, 0.75, 0.25) | 62.8 / 63.2 |

★ = consensus. Global consensus: (0.00, 0.25, 0.75).

## Table 3. Consensus, A1, 100 % labels, selection on validation

| task | representation | own best, seeds 42 / 43 / 44 | consensus | eps | accepted by | worst rank of 16 | rank correlation between seeds | leave one seed out | validation range | test at consensus | two seeds to third - centroid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | u2 | (0.50, 0.50, 0.00) / (1.00, 0.00, 0.00) / (0.25, 0.50, 0.25) | (0.00, 0.75, 0.25) | 0.4 | 3/3 | 5 | +0.10 | changes (1/3) | 0.6 | 63.1 | -0.0 |

## Table 3. Consensus, 54E, 100 % labels, selection on validation

| task | representation | own best, seeds 42 / 43 / 44 | consensus | eps | accepted by | worst rank of 16 | rank correlation between seeds | leave one seed out | validation range | test at consensus | two seeds to third - centroid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | u2 | (0.00, 0.50, 0.50) / (0.00, 0.25, 0.75) / (0.50, 0.50, 0.00) | (0.00, 0.25, 0.75) | 0.3 | 2/3 | 16 | +0.08 | changes (2/3) | 1.2 | 63.2 | +0.3 |

## Table 4. Steering utility, A1, 100 % (validation split), test

| task | P | centroid | global | per seed | consensus | vertex | vertex per seed | two seeds to third | consensus - centroid | consensus - P | consensus - global | interpolation: consensus - vertex | per seed: simplex - vertices |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 63.2 | 62.9 | 63.1 | 63.2 | 63.1 | 63.3 | 63.4 | 62.9 | +0.2 (-0.6, +0.9) | -0.1 (-1.1, +0.9) | +0.0 (+0.0, +0.0) | -0.2 (-0.5, +0.1) | -0.2 (-0.7, +0.3) |

Same number of candidates (3): vertices 63.27, random non-vertex triples 62.95.

Consensus choices: 0 vertices, 0 centroid, 1 intermediate, of 1 (by chance 3, 1 and 12 of 16).

## Table 4. Steering utility, 54E, 100 % (validation split), test

| task | P | centroid | global | per seed | consensus | vertex | vertex per seed | two seeds to third | consensus - centroid | consensus - P | consensus - global | interpolation: consensus - vertex | per seed: simplex - vertices |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 63.2 | 63.0 | 63.2 | 63.0 | 63.2 | 63.3 | 63.0 | 63.3 | +0.2 (-0.5, +1.0) | +0.0 (-1.0, +1.0) | +0.0 (+0.0, +0.0) | -0.1 (-0.4, +0.3) | +0.1 (-0.6, +0.7) |

Same number of candidates (3): vertices 63.27, random non-vertex triples 63.16.

Consensus choices: 0 vertices, 0 centroid, 1 intermediate, of 1 (by chance 3, 1 and 12 of 16).

## Table 4. Steering utility, A1, strict 5 and 10 %, test

| task | P | centroid | global | per seed | consensus | vertex | vertex per seed | two seeds to third | consensus - centroid | consensus - P | consensus - global | interpolation: consensus - vertex | per seed: simplex - vertices |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 60.8 | 60.5 | 60.6 | 60.5 | 60.6 | 60.7 | 60.6 | 60.4 | +0.0 (-0.2, +0.3) | -0.3 (-0.8, +0.3) | +0.0 (+0.0, +0.0) | -0.1 (-0.3, +0.1) | -0.1 (-0.3, +0.1) |

Same number of candidates (3): vertices 60.70, random non-vertex triples 60.52.

Consensus choices: 3 vertices, 1 centroid, 6 intermediate, of 10 (by chance 3, 1 and 12 of 16).

## Table 4. Steering utility, 54E, strict 5 and 10 %, test

| task | P | centroid | global | per seed | consensus | vertex | vertex per seed | two seeds to third | consensus - centroid | consensus - P | consensus - global | interpolation: consensus - vertex | per seed: simplex - vertices |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| humor | 60.8 | 60.5 | 60.4 | 60.4 | 60.4 | 60.0 | 60.3 | 60.3 | -0.1 (-0.4, +0.2) | -0.4 (-1.1, +0.2) | +0.0 (+0.0, +0.0) | +0.4 (+0.2, +0.7) | +0.1 (-0.2, +0.3) |

Same number of candidates (3): vertices 59.98, random non-vertex triples 60.51.

Consensus choices: 4 vertices, 1 centroid, 5 intermediate, of 10 (by chance 3, 1 and 12 of 16).

## Table 5. Label efficiency, mean over tasks, strict budget (100 %: selection on the validation split)

| method | 1 % | 5 % | 10 % | 25 % | 100 % |
|---|---|---|---|---|---|
| SimCLR | 56.1 | 60.5 | 61.6 | 62.1 | 62.5 |
| CoMM | 56.1 | 60.3 | 61.6 | 61.8 | 62.5 |
| FactorCL | 57.3 | 60.1 | 60.9 | 61.7 | 63.4 |
| P | 55.6 | 60.2 | 61.5 | 61.9 | 63.2 |
| A1, centroid | 56.1 | 60.0 | 61.1 | 62.2 | 62.9 |
| A1, consensus | 56.2 | 60.1 | 61.1 | 62.3 | 63.1 |
| 54E, centroid | 55.4 | 59.8 | 61.1 | 62.2 | 63.0 |
| 54E, consensus | 55.7 | 60.0 | 60.8 | 61.9 | 63.2 |
| 54E, global | 55.7 | 60.0 | 60.8 | 61.9 | 63.2 |
| 54E consensus - P | +0.0 (-0.9, +0.9) | -0.1 (-0.9, +0.7) | -0.8 (-1.5, +0.0) | -0.0 (-0.8, +0.7) | +0.0 (-1.0, +1.0) |
| 54E consensus - 54E centroid | +0.2 (-0.4, +0.8) | +0.2 (-0.2, +0.7) | -0.4 (-0.8, +0.0) | -0.3 (-0.6, +0.1) | +0.2 (-0.5, +1.0) |

## Table 6. Span over the 16 preferences, 100 % labels, mean over tasks. Reproducible: best and worst by validation on two seeds, test on the third

| model | representation | raw span | reproducible span | each rotation | best - centroid | centroid - worst |
|---|---|---|---|---|---|---|
| A1 | h1 | 1.1 | -0.2 | -0.4 / -0.2 / -0.1 | -0.3 | +0.1 |
| A1 | h2 | 1.1 | +0.2 | +0.2 / +0.7 / -0.1 | +0.2 | +0.1 |
| A1 | r1 | 1.9 | +0.4 | +0.6 / +0.8 / -0.3 | -0.2 | +0.5 |
| A1 | r2 | 1.3 | +0.4 | +0.4 / +0.8 / +0.1 | +0.1 | +0.3 |
| A1 | u1 | 1.7 | +0.3 | -0.8 / +0.8 / +1.0 | -0.3 | +0.6 |
| A1 | u2 | 1.0 | -0.3 | -0.0 / -0.8 / -0.1 | -0.0 | -0.3 |
| A1 | enc | 1.0 | -0.4 | -0.5 / -0.1 / -0.5 | -0.0 | -0.4 |
| A1 | heads | 0.9 | -0.4 | -0.1 / -0.9 / -0.2 | -0.3 | -0.2 |
| 54E | h1 | 1.6 | +0.0 | +0.5 / -0.0 / -0.4 | -0.4 | +0.4 |
| 54E | h2 | 1.9 | -0.8 | -1.6 / -1.1 / +0.2 | -0.5 | -0.3 |
| 54E | r1 | 1.8 | +0.3 | -0.6 / +1.9 / -0.3 | -0.2 | +0.5 |
| 54E | r2 | 1.2 | -0.4 | -0.2 / -0.5 / -0.6 | -0.4 | +0.0 |
| 54E | u1 | 3.2 | +1.2 | +3.1 / +0.2 / +0.3 | +1.2 | -0.0 |
| 54E | u2 | 1.9 | +0.5 | +1.6 / -1.2 / +1.2 | +0.3 | +0.3 |
| 54E | enc | 1.7 | +0.8 | +1.3 / +0.5 / +0.5 | +0.1 | +0.7 |
| 54E | heads | 2.2 | +0.2 | +0.5 / +0.0 / -0.0 | +0.2 | +0.0 |
