# C:humor, seeds [42, 43, 44]

## Strategies, 100 % of the labels: balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | CoMM | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | humor | 61.7 | 61.7 | 61.8 | 62.0 | 61.8 | 62.0 | 61.8 | 61.6 | 62.5 | 61.3 | 62.8 | 63.9 | +0.1 (+0.4, -0.6, +0.6) | -0.1 (+0.5, -0.6, -0.1) | +0.5 (-0.9, +0.6, +1.8) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | humor | 61.5 | 60.2 | 60.7 | 62.1 | 62.1 | 61.7 | 62.1 | 62.1 | 62.3 | 61.3 | 62.8 | 63.9 | +0.6 (+1.4, +0.2, +0.3) | +0.6 (+1.5, -0.0, +0.3) | +0.8 (+1.1, +0.3, +1.0) | +0.0 (+0.0, +0.0, +0.0) |

## Strategies, 5 and 10 % (strict budget): balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | CoMM | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | humor | 61.1 | 61.1 | 61.3 | 61.4 | 61.3 | 61.2 | 61.3 | 61.3 | 62.3 | 60.9 | 60.8 | 61.7 | +0.2 (+0.4, +0.1, +0.0) | +0.2 (+0.5, +0.2, -0.1) | +0.4 (+0.4, +0.3, +0.6) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | humor | 60.3 | 58.6 | 59.6 | 59.7 | 60.0 | 60.0 | 60.0 | 59.6 | 61.4 | 60.9 | 60.8 | 61.7 | -0.3 (-0.5, -0.0, -0.3) | -0.6 (-0.5, -0.4, -1.0) | -0.9 (-0.9, -1.2, -0.5) | +0.0 (+0.0, +0.0, +0.0) |

## Span over the simplex, 100 % of the labels, test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | humor | 0.7 | 0.6 | 0.2 | -0.1 (+0.3, +0.4, -0.9) | -0.1 (+0.5, -0.6, -0.1) | -0.0 (-0.2, +1.0, -0.8) |
| 54E | humor | 2.5 | 0.6 | 1.9 | +1.7 (+2.4, +1.3, +1.4) | +0.6 (+1.4, -0.0, +0.3) | +1.2 (+1.1, +1.3, +1.1) |

## Span over the simplex, 5 and 10 % (strict budget), test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | humor | 1.6 | 0.8 | 0.8 | +0.2 (+0.5, -0.3, +0.5) | +0.2 (+0.4, +0.1, +0.2) | +0.0 (+0.1, -0.4, +0.3) |
| 54E | humor | 2.7 | 0.6 | 2.1 | +0.3 (+0.1, +0.4, +0.3) | -0.9 (-0.9, -0.4, -1.3) | +1.1 (+1.0, +0.7, +1.6) |

## Stability of the chosen preference, 100 % of the labels unless stated

Distance: 0 = same preference, 1 = two different vertices; two random preferences are at 0.49 on average. Regret: loss of selection score of the consensus against the best of each seed. Region = preferences within eps of the best.

| model | task | representation | best, seed 42 | best, seed 43 | best, seed 44 | consensus | accepted by | eps | regret | distance between seeds | overlap of regions | rank correlation of seeds | distance between labelled subsets (10 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | humor | u2 | (0.25, 0.25, 0.50) | (0.50, 0.00, 0.50) | (0.00, 0.50, 0.50) | (0.00, 0.50, 0.50) | 2/3 | 0.4 | 0.2 | 0.33 | 0.19 | +0.25 | 0.46 |
| 54E | humor | h2 | (0.25, 0.50, 0.25) | U2 | (0.00, 0.25, 0.75) | U2 | 2/3 | 0.4 | 0.3 | 0.45 | 0.17 | +0.60 | 0.40 |
