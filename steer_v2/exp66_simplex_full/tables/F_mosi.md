# F:mosi, seeds [42, 43, 44]

## Strategies, 100 % of the labels: balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | FactorCL | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sentiment | 58.1 | 57.5 | 57.3 | 57.7 | 57.3 | 57.5 | 57.3 | 57.4 | 59.6 | 57.1 | 58.7 | 67.4 | -0.8 (+1.5, -5.1, +1.2) | -0.7 (+1.5, -5.1, +1.4) | +0.1 (+4.1, -4.7, +1.0) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | sentiment | 57.3 | 57.6 | 56.1 | 55.7 | 55.6 | 57.4 | 55.6 | 55.9 | 59.2 | 57.1 | 58.7 | 67.4 | -1.7 (-1.0, -1.3, -2.9) | -1.5 (-0.6, -0.8, -2.9) | -1.6 (+1.0, -3.4, -2.3) | +0.0 (+0.0, +0.0, +0.0) |

## Strategies, 5 and 10 % (strict budget): balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | FactorCL | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sentiment | 52.0 | 51.8 | 52.0 | 51.6 | 51.7 | 51.9 | 51.7 | 51.8 | 54.3 | 50.4 | 51.6 | 53.9 | -0.3 (-0.1, -0.3, -0.4) | -0.2 (+0.2, -0.4, -0.4) | +1.3 (+2.4, +0.4, +1.2) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | sentiment | 51.0 | 51.4 | 50.4 | 50.7 | 51.6 | 51.2 | 51.6 | 51.3 | 54.0 | 50.4 | 51.6 | 53.9 | +0.7 (+1.8, +0.3, -0.1) | +0.4 (+1.8, -0.2, -0.4) | +1.2 (+3.3, -0.3, +0.7) | +0.0 (+0.0, +0.0, +0.0) |

## Span over the simplex, 100 % of the labels, test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | sentiment | 1.6 | 0.7 | 0.9 | -0.6 (+0.2, -4.8, +2.9) | -1.0 (+0.8, -5.1, +1.4) | +0.4 (-0.6, +0.3, +1.5) |
| 54E | sentiment | 3.2 | 1.3 | 1.9 | -1.1 (-2.3, +0.8, -1.9) | -1.5 (-0.6, -0.8, -2.9) | +0.3 (-1.7, +1.7, +1.0) |

## Span over the simplex, 5 and 10 % (strict budget), test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | sentiment | 2.6 | 1.1 | 1.4 | -0.5 (-0.9, +0.1, -0.6) | -0.2 (+0.0, -0.1, -0.6) | -0.3 (-0.9, +0.2, -0.1) |
| 54E | sentiment | 3.6 | 2.0 | 1.6 | +0.7 (+1.3, +0.5, +0.4) | +0.6 (+1.9, -0.1, -0.1) | +0.1 (-0.6, +0.6, +0.5) |

## Stability of the chosen preference, 100 % of the labels unless stated

Distance: 0 = same preference, 1 = two different vertices; two random preferences are at 0.49 on average. Regret: loss of selection score of the consensus against the best of each seed. Region = preferences within eps of the best.

| model | task | representation | best, seed 42 | best, seed 43 | best, seed 44 | consensus | accepted by | eps | regret | distance between seeds | overlap of regions | rank correlation of seeds | distance between labelled subsets (10 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sentiment | enc | (0.00, 0.75, 0.25) | U1 | (0.00, 0.50, 0.50) | (0.00, 0.50, 0.50) | 3/3 | 3.0 | 0.5 | 0.33 | 0.52 | +0.32 | 0.47 |
| 54E | sentiment | enc | (0.50, 0.00, 0.50) | (0.00, 0.75, 0.25) | R | (0.00, 0.50, 0.50) | 1/3 | 2.1 | 3.6 | 0.69 | 0.00 | +0.05 | 0.36 |
