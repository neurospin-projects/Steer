# F:humor, seeds [42, 43, 44]

## Strategies, 100 % of the labels: balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | FactorCL | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | humor | 59.8 | 60.3 | 60.1 | 59.7 | 60.2 | 59.9 | 60.2 | 60.4 | 60.8 | 59.1 | 60.7 | 60.8 | +0.4 (-0.2, +0.5, +0.8) | +0.6 (-0.2, +1.0, +0.9) | +1.1 (+1.3, -0.2, +2.2) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | humor | 60.2 | 60.2 | 59.5 | 60.2 | 60.0 | 60.6 | 60.0 | 60.4 | 61.5 | 59.1 | 60.7 | 60.8 | -0.2 (+1.6, -1.4, -0.9) | +0.2 (+1.6, -0.8, -0.1) | +0.9 (+1.7, -0.1, +1.1) | +0.0 (+0.0, +0.0, +0.0) |

## Strategies, 5 and 10 % (strict budget): balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | FactorCL | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | humor | 58.0 | 57.8 | 58.2 | 58.1 | 57.9 | 57.9 | 57.9 | 58.0 | 59.2 | 57.7 | 58.8 | 58.4 | -0.1 (+0.2, -0.4, +0.0) | +0.0 (+0.5, -0.4, -0.1) | +0.2 (+0.0, -0.3, +0.9) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | humor | 58.1 | 56.7 | 57.5 | 58.2 | 58.1 | 57.8 | 58.1 | 58.1 | 59.3 | 57.7 | 58.8 | 58.4 | -0.1 (+0.0, -0.4, +0.1) | -0.0 (+0.5, -0.5, -0.2) | +0.3 (-0.1, +0.1, +1.0) | +0.0 (+0.0, +0.0, +0.0) |

## Span over the simplex, 100 % of the labels, test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | humor | 1.0 | 0.9 | 0.1 | -0.3 (-0.6, -0.6, +0.2) | +0.6 (-0.2, +1.0, +0.9) | -0.9 (-0.4, -1.5, -0.7) |
| 54E | humor | 1.2 | 0.5 | 0.7 | +0.2 (+1.3, -0.0, -0.6) | +0.2 (+1.6, -0.8, -0.1) | -0.0 (-0.4, +0.8, -0.5) |

## Span over the simplex, 5 and 10 % (strict budget), test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | humor | 1.6 | 0.7 | 0.9 | +0.5 (+0.9, +0.3, +0.1) | +0.3 (+0.6, +0.1, +0.0) | +0.2 (+0.4, +0.2, +0.1) |
| 54E | humor | 2.5 | 0.8 | 1.7 | +0.6 (+1.1, +1.0, -0.3) | -0.1 (+0.2, -0.6, -0.0) | +0.7 (+0.9, +1.6, -0.2) |

## Stability of the chosen preference, 100 % of the labels unless stated

Distance: 0 = same preference, 1 = two different vertices; two random preferences are at 0.49 on average. Regret: loss of selection score of the consensus against the best of each seed. Region = preferences within eps of the best.

| model | task | representation | best, seed 42 | best, seed 43 | best, seed 44 | consensus | accepted by | eps | regret | distance between seeds | overlap of regions | rank correlation of seeds | distance between labelled subsets (10 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | humor | enc | (0.75, 0.00, 0.25) | (0.50, 0.25, 0.25) | (0.50, 0.25, 0.25) | (0.50, 0.25, 0.25) | 2/3 | 0.5 | 0.2 | 0.17 | 0.20 | +0.01 | 0.43 |
| 54E | humor | enc | (0.75, 0.00, 0.25) | (0.25, 0.50, 0.25) | U2 | (0.00, 0.25, 0.75) | 2/3 | 0.7 | 0.6 | 0.64 | 0.14 | +0.14 | 0.49 |
