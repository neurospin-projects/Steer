# own:humor, seeds [42, 43, 44]

## Strategies, 100 % of the labels: balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | FactorCL | CoMM | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | humor | 62.9 | 62.9 | 63.3 | 63.2 | 63.1 | 63.2 | 63.1 | 62.9 | 63.5 | 63.2 | 62.5 | 63.4 | 62.5 | +0.2 (+0.3, +0.2, +0.0) | -0.0 (+0.3, -0.4, +0.0) | -0.1 (-0.7, +0.7, -0.3) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | humor | 63.0 | 62.7 | 63.3 | 63.3 | 63.2 | 63.0 | 63.2 | 63.3 | 63.9 | 63.2 | 62.5 | 63.4 | 62.5 | +0.2 (+0.5, -0.1, +0.3) | +0.3 (+0.6, -0.0, +0.3) | +0.0 (-1.4, +0.8, +0.8) | +0.0 (+0.0, +0.0, +0.0) |

## Strategies, 5 and 10 % (strict budget): balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | FactorCL | CoMM | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | humor | 60.5 | 60.0 | 60.7 | 60.7 | 60.6 | 60.5 | 60.6 | 60.4 | 61.3 | 60.8 | 61.1 | 60.5 | 60.9 | +0.1 (-0.1, +0.3, +0.1) | -0.2 (-0.3, -0.5, +0.3) | -0.2 (+0.1, -0.8, -0.0) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | humor | 60.5 | 59.7 | 60.6 | 60.4 | 60.4 | 60.5 | 60.4 | 60.3 | 61.4 | 60.8 | 61.1 | 60.5 | 60.9 | -0.1 (+0.2, -0.3, -0.1) | -0.2 (+0.0, -0.6, +0.1) | -0.4 (-0.0, -1.3, +0.0) | +0.0 (+0.0, +0.0, +0.0) |

## Span over the simplex, 100 % of the labels, test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | humor | 0.5 | 0.3 | 0.2 | -0.3 (-0.0, -0.8, -0.1) | -0.0 (+0.3, -0.4, +0.0) | -0.3 (-0.3, -0.5, -0.1) |
| 54E | humor | 1.0 | 0.3 | 0.7 | +0.5 (+1.6, -1.2, +1.2) | +0.3 (+0.6, -0.0, +0.3) | +0.3 (+1.1, -1.2, +1.0) |

## Span over the simplex, 5 and 10 % (strict budget), test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | humor | 1.1 | 0.4 | 0.7 | +0.2 (+0.2, +0.1, +0.3) | -0.1 (-0.3, -0.3, +0.3) | +0.3 (+0.5, +0.4, +0.0) |
| 54E | humor | 1.7 | 0.6 | 1.0 | -0.1 (+0.6, -0.6, -0.3) | -0.2 (+0.2, -0.6, -0.2) | +0.1 (+0.4, -0.1, -0.1) |

## Stability of the chosen preference, 100 % of the labels unless stated

Distance: 0 = same preference, 1 = two different vertices; two random preferences are at 0.49 on average. Regret: loss of selection score of the consensus against the best of each seed. Region = preferences within eps of the best.

| model | task | representation | best, seed 42 | best, seed 43 | best, seed 44 | consensus | accepted by | eps | regret | distance between seeds | overlap of regions | rank correlation of seeds | distance between labelled subsets (10 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | humor | u2 | (0.50, 0.50, 0.00) | R | (0.25, 0.50, 0.25) | (0.00, 0.75, 0.25) | 3/3 | 0.4 | 0.2 | 0.47 | 0.25 | +0.09 | 0.54 |
| 54E | humor | u2 | (0.00, 0.50, 0.50) | (0.00, 0.25, 0.75) | (0.50, 0.50, 0.00) | (0.00, 0.25, 0.75) | 2/3 | 0.3 | 0.5 | 0.47 | 0.17 | +0.06 | 0.51 |
