# C:sarcasm, seeds [42, 43, 44]

## Strategies, 100 % of the labels: balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | CoMM | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sarcasm | 61.7 | 61.0 | 60.7 | 57.3 | 61.7 | 61.0 | 61.7 | 57.3 | 66.3 | 61.7 | 59.2 | 63.0 | +0.0 (+0.0, +0.0, +0.0) | -4.4 (+0.0, -13.3, +0.0) | +0.0 (+0.9, +8.1, -8.9) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | sarcasm | 54.6 | 53.7 | 56.2 | 58.1 | 54.6 | 52.7 | 54.6 | 58.2 | 60.8 | 61.7 | 59.2 | 63.0 | +0.0 (+0.0, +0.0, +0.0) | +3.5 (+8.2, +2.3, +0.0) | -7.0 (-14.0, -1.9, -5.3) | +0.0 (+0.0, +0.0, +0.0) |

## Strategies, 5 and 10 % (strict budget): balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | CoMM | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sarcasm | 54.6 | 55.4 | 54.2 | 53.3 | 54.7 | 54.2 | 54.7 | 54.6 | 58.6 | 56.5 | 53.7 | 57.2 | +0.1 (+0.4, +0.8, -0.9) | +0.0 (+0.1, -0.4, +0.3) | -1.7 (-2.2, +1.5, -4.6) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | sarcasm | 54.8 | 58.1 | 53.9 | 54.3 | 55.5 | 54.4 | 55.5 | 55.6 | 61.4 | 56.5 | 53.7 | 57.2 | +0.7 (-1.6, +0.7, +2.9) | +0.8 (-1.1, +0.6, +2.9) | -1.0 (-3.4, +1.8, -1.3) | +0.0 (+0.0, +0.0, +0.0) |

## Span over the simplex, 100 % of the labels, test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | sarcasm | 7.1 | 2.6 | 4.4 | -3.9 (-5.7, -0.8, -5.3) | +0.0 (+0.0, +0.0, +0.0) | -3.9 (-5.7, -0.8, -5.3) |
| 54E | sarcasm | 6.3 | 3.8 | 2.5 | -1.0 (+0.6, -6.3, +2.8) | +1.7 (+8.2, -3.2, +0.0) | -2.7 (-7.6, -3.2, +2.8) |

## Span over the simplex, 5 and 10 % (strict budget), test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | sarcasm | 5.7 | 2.7 | 3.0 | +1.1 (+2.2, -0.4, +1.6) | -0.2 (-0.5, -0.1, +0.1) | +1.3 (+2.8, -0.4, +1.5) |
| 54E | sarcasm | 8.1 | 4.8 | 3.3 | +1.4 (+2.1, +0.3, +1.7) | +1.1 (-0.8, +0.7, +3.4) | +0.3 (+2.9, -0.4, -1.7) |

## Stability of the chosen preference, 100 % of the labels unless stated

Distance: 0 = same preference, 1 = two different vertices; two random preferences are at 0.49 on average. Regret: loss of selection score of the consensus against the best of each seed. Region = preferences within eps of the best.

| model | task | representation | best, seed 42 | best, seed 43 | best, seed 44 | consensus | accepted by | eps | regret | distance between seeds | overlap of regions | rank correlation of seeds | distance between labelled subsets (10 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sarcasm | h2 | (0.50, 0.50, 0.00) | (0.25, 0.00, 0.75) | centroid | centroid | 3/3 | 5.1 | 0.9 | 0.44 | 0.71 | -0.12 | 0.49 |
| 54E | sarcasm | enc | centroid | centroid | R | centroid | 2/3 | 2.7 | 3.4 | 0.38 | 0.17 | +0.11 | 0.44 |
