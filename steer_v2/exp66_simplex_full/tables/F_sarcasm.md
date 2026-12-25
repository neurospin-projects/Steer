# F:sarcasm, seeds [42, 43, 44]

## Strategies, 100 % of the labels: balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | FactorCL | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sarcasm | 59.3 | 58.9 | 56.9 | 59.9 | 59.3 | 58.4 | 59.3 | 59.0 | 62.0 | 56.3 | 54.5 | 58.0 | +0.0 (+0.0, +0.0, +0.0) | -0.3 (+0.0, +0.0, -0.8) | +3.0 (+3.0, +1.0, +5.0) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | sarcasm | 56.2 | 57.7 | 52.2 | 52.2 | 52.0 | 56.1 | 52.0 | 52.3 | 60.7 | 56.3 | 54.5 | 58.0 | -4.2 (-10.0, -3.0, +0.4) | -3.9 (-10.0, -2.3, +0.6) | -4.3 (-7.6, -11.0, +5.9) | +0.0 (+0.0, +0.0, +0.0) |

## Strategies, 5 and 10 % (strict budget): balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | SimCLR | FactorCL | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sarcasm | 51.8 | 54.3 | 50.2 | 50.6 | 52.8 | 51.8 | 52.8 | 52.1 | 55.6 | 54.2 | 52.3 | 56.4 | +1.1 (+0.7, +1.6, +0.9) | +0.4 (-0.5, +1.6, -0.0) | -1.4 (-1.1, -3.5, +0.4) | +0.0 (+0.0, +0.0, +0.0) |
| 54E | sarcasm | 55.5 | 56.6 | 51.8 | 52.1 | 53.9 | 54.8 | 53.9 | 53.7 | 60.1 | 54.2 | 52.3 | 56.4 | -1.6 (-2.7, -2.0, -0.0) | -1.8 (-2.6, -2.7, +0.1) | -0.3 (-2.7, +0.2, +1.6) | +0.0 (+0.0, +0.0, +0.0) |

## Span over the simplex, 100 % of the labels, test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | sarcasm | 3.0 | 0.6 | 2.3 | +3.3 (+5.5, -0.6, +4.9) | +0.0 (+0.0, +0.0, +0.0) | +3.3 (+5.5, -0.6, +4.9) |
| 54E | sarcasm | 6.1 | 1.9 | 4.2 | -2.2 (-0.8, -7.0, +1.3) | -3.2 (-7.8, -2.3, +0.6) | +1.0 (+7.0, -4.7, +0.6) |

## Span over the simplex, 5 and 10 % (strict budget), test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | sarcasm | 5.7 | 2.8 | 2.9 | +1.3 (+1.8, -0.4, +2.4) | +0.9 (+0.0, +2.0, +0.7) | +0.4 (+1.8, -2.4, +1.7) |
| 54E | sarcasm | 8.6 | 2.9 | 5.7 | +2.0 (+3.1, +1.5, +1.4) | -0.8 (-1.1, -1.5, +0.3) | +2.8 (+4.2, +3.0, +1.1) |

## Stability of the chosen preference, 100 % of the labels unless stated

Distance: 0 = same preference, 1 = two different vertices; two random preferences are at 0.49 on average. Regret: loss of selection score of the consensus against the best of each seed. Region = preferences within eps of the best.

| model | task | representation | best, seed 42 | best, seed 43 | best, seed 44 | consensus | accepted by | eps | regret | distance between seeds | overlap of regions | rank correlation of seeds | distance between labelled subsets (10 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | sarcasm | h1 | centroid | (0.50, 0.00, 0.50) | (0.00, 0.25, 0.75) | centroid | 2/3 | 1.0 | 0.6 | 0.37 | 0.11 | +0.23 | 0.46 |
| 54E | sarcasm | r2 | (0.75, 0.00, 0.25) | (0.25, 0.50, 0.25) | (0.00, 0.75, 0.25) | (0.00, 0.25, 0.75) | 3/3 | 3.3 | 1.0 | 0.50 | 0.52 | +0.10 | 0.62 |
