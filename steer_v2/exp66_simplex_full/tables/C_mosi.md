# C:mosi, seeds [42, 43, 44]

## Strategies, 100 % of the labels: balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | CoMM | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sentiment | 63.6 | 62.6 | 64.3 | 65.0 | 62.6 | 64.5 | 62.6 | 62.7 | 65.1 | 59.8 | 60.4 | 65.0 | -1.0 (-2.3, -1.0, +0.4) | -0.8 (-2.3, -1.0, +0.8) | +2.8 (-1.5, +3.4, +6.6) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | sentiment | 62.4 | 56.9 | 64.3 | 63.8 | 63.0 | 61.3 | 63.0 | 61.8 | 65.2 | 59.8 | 60.4 | 65.0 | +0.6 (-0.0, +3.0, -1.1) | -0.6 (-0.0, +3.0, -4.9) | +3.2 (-1.0, +5.5, +5.1) | +0.0 (+0.0, +0.0, +0.0) |

## Strategies, 5 and 10 % (strict budget): balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | CoMM | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sentiment | 56.5 | 54.2 | 57.2 | 57.2 | 56.8 | 56.8 | 56.8 | 56.5 | 58.7 | 52.7 | 55.0 | 56.6 | +0.2 (+0.3, +0.8, -0.4) | -0.0 (+0.2, +0.2, -0.4) | +4.1 (+1.8, +7.4, +3.1) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | sentiment | 56.6 | 51.5 | 57.3 | 57.3 | 56.6 | 57.2 | 56.6 | 56.7 | 59.7 | 52.7 | 55.0 | 56.6 | +0.0 (+0.2, -0.3, +0.2) | +0.1 (+0.5, -0.0, -0.0) | +3.9 (+1.8, +7.2, +2.8) | +0.0 (+0.0, +0.0, +0.0) |

## Span over the simplex, 100 % of the labels, test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | sentiment | 2.7 | 1.4 | 1.3 | -1.6 (-3.3, -1.7, +0.2) | -0.8 (-2.3, -1.0, +0.8) | -0.8 (-1.0, -0.7, -0.5) |
| 54E | sentiment | 7.5 | 1.9 | 5.5 | -0.7 (-3.0, -2.8, +3.7) | -1.4 (-0.0, +0.8, -4.9) | +0.7 (-3.0, -3.6, +8.6) |

## Span over the simplex, 5 and 10 % (strict budget), test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | sentiment | 3.9 | 1.4 | 2.5 | +1.9 (+1.1, +2.8, +1.7) | +0.1 (+0.5, +0.4, -0.6) | +1.8 (+0.7, +2.3, +2.3) |
| 54E | sentiment | 8.0 | 2.1 | 5.9 | +2.1 (+2.1, +2.6, +1.7) | -0.2 (-0.4, -0.1, -0.2) | +2.4 (+2.5, +2.7, +1.9) |

## Stability of the chosen preference, 100 % of the labels unless stated

Distance: 0 = same preference, 1 = two different vertices; two random preferences are at 0.49 on average. Regret: loss of selection score of the consensus against the best of each seed. Region = preferences within eps of the best.

| model | task | representation | best, seed 42 | best, seed 43 | best, seed 44 | consensus | accepted by | eps | regret | distance between seeds | overlap of regions | rank correlation of seeds | distance between labelled subsets (10 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sentiment | h2 | U2 | (0.00, 0.25, 0.75) | (0.25, 0.00, 0.75) | R | 2/3 | 1.8 | 1.3 | 0.25 | 0.14 | -0.13 | 0.61 |
| 54E | sentiment | h2 | (0.50, 0.25, 0.25) | (0.50, 0.00, 0.50) | (0.50, 0.50, 0.00) | (0.25, 0.75, 0.00) | 2/3 | 1.5 | 1.1 | 0.33 | 0.15 | +0.36 | 0.55 |
