# trifeature, seeds [42, 43, 44]

## Strategies, 100 % of the labels: balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | shape | 100.0 | 100.0 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 | 100.0 | 100.0 | -0.0 (+0.0, -0.1, +0.0) | -0.0 (+0.0, -0.1, +0.0) | -0.1 (+0.0, -0.1, -0.1) | -0.0 (+0.0, -0.1, +0.0) |
| A1 | deformation | 80.0 | 77.0 | 80.4 | 80.1 | 80.3 | 80.3 | 80.4 | 80.4 | 80.6 | 80.1 | +0.4 (+1.1, +0.0, +0.0) | +0.4 (+1.4, +0.0, -0.3) | +0.3 (-0.2, +0.2, +0.9) | +0.1 (-0.1, -0.1, +0.5) |
| A1 | texture | 70.4 | 66.9 | 71.7 | 72.0 | 72.0 | 71.4 | 72.0 | 72.2 | 72.6 | 69.3 | +1.6 (+1.8, +1.8, +1.4) | +1.8 (+1.8, +1.8, +1.8) | +2.7 (+0.9, +1.2, +6.0) | +0.0 (+0.0, +0.0, +0.0) |
| A1 | **mean** | 83.5 | 81.3 | 84.0 | 84.0 | 84.1 | 83.9 | 84.1 | 84.2 | 84.4 | 83.1 | +0.7 (+1.0, +0.5, +0.5) | +0.7 (+1.1, +0.5, +0.5) | +1.0 (+0.3, +0.4, +2.3) | +0.0 (-0.0, -0.0, +0.2) |
| 54E | shape | 100.0 | 100.0 | 99.7 | 98.0 | 98.9 | 99.3 | 99.9 | 99.9 | 100.0 | 100.0 | -0.1 (-0.1, -0.0, +0.0) | -0.1 (-0.1, -0.0, +0.0) | -0.1 (-0.2, +0.0, -0.1) | +1.0 (+1.4, +0.8, +0.8) |
| 54E | deformation | 77.9 | 46.1 | 80.1 | 55.2 | 79.3 | 79.7 | 80.1 | 80.1 | 80.3 | 80.1 | +2.2 (+2.4, +2.4, +1.8) | +2.2 (+2.4, +2.4, +1.8) | +0.0 (-0.9, +0.6, +0.5) | +0.8 (+0.6, +1.2, +0.6) |
| 54E | texture | 68.8 | 29.0 | 58.3 | 73.2 | 72.8 | 72.0 | 73.7 | 73.5 | 73.8 | 69.3 | +4.9 (+4.4, +4.2, +6.1) | +4.7 (+3.7, +3.9, +6.6) | +4.4 (+3.1, +2.9, +7.1) | +0.9 (+0.7, +0.2, +1.6) |
| 54E | **mean** | 82.2 | 58.3 | 79.4 | 75.5 | 83.7 | 83.6 | 84.6 | 84.5 | 84.7 | 83.1 | +2.3 (+2.2, +2.2, +2.6) | +2.3 (+2.0, +2.1, +2.8) | +1.4 (+0.7, +1.2, +2.5) | +0.9 (+0.9, +0.7, +1.0) |

## Strategies, 5 and 10 % (strict budget): balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | shape | 100.0 | 100.0 | 99.8 | 99.6 | 99.7 | 99.9 | 99.9 | 99.9 | 100.0 | 100.0 | -0.0 (-0.1, -0.0, -0.1) | -0.1 (-0.1, -0.1, -0.1) | -0.0 (-0.1, -0.0, -0.1) | +0.2 (+0.2, +0.1, +0.2) |
| A1 | deformation | 57.3 | 52.7 | 58.0 | 57.5 | 57.8 | 57.4 | 57.7 | 57.7 | 58.4 | 55.8 | +0.4 (+0.6, +0.5, +0.1) | +0.4 (+0.7, +0.6, -0.2) | +1.9 (+2.8, +1.7, +1.0) | -0.1 (-0.2, -0.3, +0.2) |
| A1 | texture | 42.5 | 38.8 | 43.5 | 44.1 | 43.9 | 43.8 | 44.0 | 43.9 | 44.6 | 40.6 | +1.5 (+1.5, +1.9, +1.2) | +1.4 (+1.2, +1.8, +1.3) | +3.4 (+4.3, +3.0, +3.0) | +0.1 (+0.4, +0.0, -0.2) |
| A1 | **mean** | 66.6 | 63.8 | 67.1 | 67.1 | 67.1 | 67.0 | 67.2 | 67.2 | 67.7 | 65.4 | +0.6 (+0.7, +0.8, +0.4) | +0.6 (+0.6, +0.8, +0.3) | +1.8 (+2.4, +1.6, +1.3) | +0.1 (+0.2, -0.0, +0.1) |
| 54E | shape | 98.9 | 100.0 | 94.0 | 87.1 | 92.7 | 99.8 | 99.9 | 99.8 | 100.0 | 100.0 | +1.0 (+1.3, +1.0, +0.5) | +0.9 (+1.2, +1.0, +0.5) | -0.1 (-0.1, -0.1, -0.0) | +7.2 (+8.0, +7.2, +6.4) |
| 54E | deformation | 57.0 | 27.8 | 62.1 | 28.9 | 59.4 | 61.5 | 62.2 | 61.8 | 63.1 | 55.8 | +5.2 (+4.6, +6.7, +4.2) | +4.8 (+4.2, +5.6, +4.6) | +6.4 (+6.7, +7.6, +4.9) | +2.8 (+2.5, +4.0, +1.9) |
| 54E | texture | 42.2 | 14.5 | 34.5 | 51.9 | 48.3 | 53.6 | 55.0 | 53.8 | 55.1 | 40.6 | +12.8 (+14.6, +11.0, +12.8) | +11.5 (+12.5, +10.4, +11.6) | +14.5 (+14.9, +14.9, +13.7) | +6.8 (+7.6, +5.9, +6.9) |
| 54E | **mean** | 66.1 | 47.4 | 63.6 | 56.0 | 66.8 | 71.6 | 72.4 | 71.8 | 72.7 | 65.4 | +6.3 (+6.8, +6.2, +5.8) | +5.7 (+6.0, +5.7, +5.6) | +6.9 (+7.2, +7.5, +6.2) | +5.6 (+6.0, +5.7, +5.0) |

## Span over the simplex, 100 % of the labels, test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | shape | 0.1 | 0.0 | 0.1 | +0.0 (+0.0, +0.0, +0.0) | -0.0 (+0.0, -0.1, +0.0) | +0.0 (+0.0, +0.1, -0.0) |
| A1 | deformation | 3.4 | 0.4 | 3.0 | +3.4 (+4.1, +2.8, +3.3) | +0.4 (+1.4, +0.0, -0.3) | +3.0 (+2.7, +2.8, +3.6) |
| A1 | texture | 5.4 | 1.9 | 3.5 | +5.3 (+4.0, +5.1, +6.9) | +1.8 (+1.9, +1.8, +1.8) | +3.5 (+2.1, +3.3, +5.1) |
| A1 | **mean** | 3.0 | 0.8 | 2.2 | +2.9 (+2.7, +2.6, +3.4) | +0.7 (+1.1, +0.5, +0.5) | +2.2 (+1.6, +2.1, +2.9) |
| 54E | shape | 2.0 | 0.0 | 1.9 | +1.9 (+1.9, +2.0, +1.6) | -0.1 (-0.1, -0.0, +0.0) | +1.9 (+2.1, +2.0, +1.6) |
| 54E | deformation | 34.1 | 2.2 | 31.9 | +32.9 (+37.8, +32.2, +28.8) | +1.6 (+0.7, +2.4, +1.8) | +31.3 (+37.0, +29.8, +27.0) |
| 54E | texture | 44.7 | 4.9 | 39.8 | +43.9 (+45.8, +43.2, +42.6) | +4.0 (+3.7, +3.9, +4.4) | +39.8 (+42.1, +39.3, +38.1) |
| 54E | **mean** | 26.9 | 2.4 | 24.5 | +26.2 (+28.5, +25.8, +24.3) | +1.9 (+1.4, +2.1, +2.1) | +24.3 (+27.1, +23.7, +22.3) |

## Span over the simplex, 5 and 10 % (strict budget), test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | shape | 0.4 | 0.0 | 0.4 | +0.3 (+0.4, +0.2, +0.3) | -0.1 (-0.1, -0.1, -0.1) | +0.3 (+0.4, +0.2, +0.3) |
| A1 | deformation | 5.5 | 0.8 | 4.6 | +5.0 (+6.0, +4.5, +4.5) | +0.4 (+0.6, +0.5, +0.1) | +4.6 (+5.5, +4.0, +4.4) |
| A1 | texture | 5.6 | 1.9 | 3.7 | +4.6 (+5.6, +4.2, +4.0) | +1.5 (+1.5, +1.8, +1.3) | +3.1 (+4.1, +2.4, +2.8) |
| A1 | **mean** | 3.8 | 0.9 | 2.9 | +3.3 (+4.0, +3.0, +2.9) | +0.6 (+0.7, +0.8, +0.4) | +2.7 (+3.3, +2.2, +2.5) |
| 54E | shape | 13.0 | 1.1 | 11.9 | +12.2 (+13.5, +11.6, +11.5) | +0.9 (+1.2, +1.0, +0.5) | +11.3 (+12.3, +10.6, +11.0) |
| 54E | deformation | 46.2 | 5.8 | 40.4 | +44.0 (+48.1, +42.5, +41.5) | +5.0 (+4.5, +6.0, +4.5) | +39.0 (+43.6, +36.5, +37.0) |
| 54E | texture | 44.5 | 12.8 | 31.7 | +43.3 (+46.3, +43.7, +39.9) | +11.6 (+12.5, +10.4, +11.8) | +31.7 (+33.8, +33.2, +28.1) |
| 54E | **mean** | 34.6 | 6.5 | 28.0 | +33.2 (+36.0, +32.6, +31.0) | +5.8 (+6.1, +5.8, +5.6) | +27.3 (+29.9, +26.8, +25.3) |

## Stability of the chosen preference, 100 % of the labels unless stated

Distance: 0 = same preference, 1 = two different vertices; two random preferences are at 0.49 on average. Regret: loss of selection score of the consensus against the best of each seed. Region = preferences within eps of the best.

| model | task | representation | best, seed 42 | best, seed 43 | best, seed 44 | consensus | accepted by | eps | regret | distance between seeds | overlap of regions | rank correlation of seeds | distance between labelled subsets (10 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | shape | enc | U2 | U2 | U2 | U2 | 3/3 | 0.0 | 0.0 | 0.00 | 1.00 | +1.00 | 0.26 |
| A1 | deformation | r1u1 | (0.25, 0.75, 0.00) | (0.00, 0.25, 0.75) | (0.00, 0.50, 0.50) | (0.25, 0.75, 0.00) | 3/3 | 1.4 | 0.7 | 0.45 | 0.32 | +0.56 | 0.52 |
| A1 | texture | h2 | (0.00, 0.75, 0.25) | (0.00, 0.25, 0.75) | centroid | (0.00, 0.75, 0.25) | 3/3 | 2.3 | 0.8 | 0.42 | 0.44 | +0.31 | 0.34 |
| 54E | shape | h2 | U1 | (0.00, 0.25, 0.75) | (0.00, 0.50, 0.50) | (0.25, 0.25, 0.50) | 3/3 | 0.2 | 0.0 | 0.50 | 0.79 | +0.97 | 0.22 |
| 54E | deformation | r1u1 | U1 | (0.25, 0.50, 0.25) | (0.00, 0.75, 0.25) | U1 | 3/3 | 2.8 | 0.3 | 0.31 | 0.67 | +0.84 | 0.27 |
| 54E | texture | h2 | (0.25, 0.00, 0.75) | (0.00, 0.50, 0.50) | (0.00, 0.75, 0.25) | (0.00, 0.25, 0.75) | 3/3 | 3.1 | 2.0 | 0.45 | 0.53 | +0.92 | 0.13 |

## Transfer between tasks, A1, 100 % of the labels

Row: task that chose the preference (consensus of the other seeds). Column: task evaluated. Points against the centroid.

| chosen for | shape | deformation | texture |
|---|---|---|---|
| shape | **-0.0** | +0.1 | +1.6 |
| deformation | -0.1 | **+0.4** | +1.5 |
| texture | -0.1 | +0.3 | **+1.8** |

Own task +0.70; own minus other task, per seed +0.1 (-0.0, +0.4, +0.1).

## Transfer between tasks, 54E, 100 % of the labels

Row: task that chose the preference (consensus of the other seeds). Column: task evaluated. Points against the centroid.

| chosen for | shape | deformation | texture |
|---|---|---|---|
| shape | **-0.1** | -0.6 | +2.6 |
| deformation | -0.2 | **+2.2** | -10.4 |
| texture | -1.3 | -6.7 | **+4.7** |

Own task +2.29; own minus other task, per seed +5.1 (+2.9, +4.0, +8.3).
