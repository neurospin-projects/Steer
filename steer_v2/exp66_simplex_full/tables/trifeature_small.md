# trifeature_small, seeds [42, 43, 44]

## Strategies, 100 % of the labels: balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | shape | 100.0 | 100.0 | 99.5 | 99.8 | 99.7 | 99.8 | 99.8 | 99.8 | 100.0 | 100.0 | -0.2 (-0.5, +0.0, +0.0) | -0.2 (-0.5, +0.0, +0.0) | -0.2 (-0.5, +0.0, +0.0) | +0.2 (+0.0, +0.5, +0.0) |
| A1 | deformation | 77.3 | 76.7 | 78.5 | 78.5 | 79.3 | 79.3 | 78.0 | 78.5 | 80.7 | 79.7 | +0.7 (+0.5, +1.0, +0.5) | +1.2 (+0.5, +1.0, +2.0) | -1.7 (-4.0, +3.0, -4.0) | -1.3 (+0.0, -2.5, -1.5) |
| A1 | texture | 70.5 | 64.2 | 68.3 | 71.0 | 69.8 | 69.8 | 69.8 | 70.7 | 72.2 | 66.8 | -0.7 (-0.5, +0.0, -1.5) | +0.2 (-0.5, +0.0, +1.0) | +3.0 (+4.0, +3.5, +1.5) | +0.0 (+0.0, +0.0, +0.0) |
| A1 | **mean** | 82.6 | 80.3 | 82.1 | 83.1 | 82.9 | 83.0 | 82.6 | 83.0 | 84.3 | 82.2 | -0.1 (-0.2, +0.3, -0.3) | +0.4 (-0.2, +0.3, +1.0) | +0.4 (-0.2, +2.2, -0.8) | -0.4 (+0.0, -0.7, -0.5) |
| 54E | shape | 100.0 | 100.0 | 99.3 | 98.0 | 99.2 | 99.2 | 99.8 | 99.8 | 100.0 | 100.0 | -0.2 (+0.0, +0.0, -0.5) | -0.2 (+0.0, +0.0, -0.5) | -0.2 (+0.0, +0.0, -0.5) | +0.7 (+1.5, +0.0, +0.5) |
| 54E | deformation | 77.5 | 48.7 | 80.0 | 54.8 | 78.3 | 79.8 | 80.0 | 80.0 | 81.5 | 79.7 | +2.5 (+1.0, +3.0, +3.5) | +2.5 (+1.0, +3.0, +3.5) | +0.3 (-3.0, +4.5, -0.5) | +1.7 (+3.0, +3.0, -1.0) |
| 54E | texture | 66.3 | 30.0 | 56.0 | 72.3 | 70.2 | 68.8 | 71.2 | 70.7 | 73.2 | 66.8 | +4.8 (+0.5, +4.0, +10.0) | +4.3 (+1.5, +1.5, +10.0) | +4.3 (+0.0, +5.0, +8.0) | +1.0 (-1.0, +2.5, +1.5) |
| 54E | **mean** | 81.3 | 59.6 | 78.4 | 75.1 | 82.6 | 82.6 | 83.7 | 83.5 | 84.9 | 82.2 | +2.4 (+0.5, +2.3, +4.3) | +2.2 (+0.8, +1.5, +4.3) | +1.5 (-1.0, +3.2, +2.3) | +1.1 (+1.2, +1.8, +0.3) |

## Strategies, 5 and 10 % (strict budget): balanced accuracy on test, mean of 3 seeds

| model | task | A centroid | B R | C U1 | D U2 | E common consensus | F own seed | G consensus | G' consensus of the other seeds | H oracle on test | I P, best representation | G - A, per seed | G' - A, per seed | G - P, per seed | G - E, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | shape | 100.0 | 100.0 | 99.7 | 99.5 | 99.7 | 99.9 | 99.9 | 99.9 | 100.0 | 100.0 | -0.1 (-0.1, -0.1, -0.1) | -0.1 (-0.1, -0.1, -0.1) | -0.1 (-0.1, -0.1, -0.1) | +0.2 (+0.2, +0.3, +0.2) |
| A1 | deformation | 60.0 | 54.6 | 60.1 | 60.5 | 60.1 | 59.5 | 59.9 | 60.1 | 62.0 | 58.0 | -0.0 (-0.1, +1.0, -1.0) | +0.1 (-0.2, +1.5, -1.1) | +2.0 (+3.1, +1.5, +1.3) | -0.2 (-0.1, -0.3, -0.1) |
| A1 | texture | 42.1 | 39.1 | 43.5 | 43.9 | 44.1 | 43.2 | 43.8 | 44.0 | 45.3 | 40.1 | +1.6 (+0.9, +2.0, +2.0) | +1.9 (+1.1, +2.3, +2.2) | +3.7 (+2.5, +3.3, +5.4) | -0.3 (-0.3, -0.6, +0.0) |
| A1 | **mean** | 67.4 | 64.6 | 67.7 | 68.0 | 68.0 | 67.5 | 67.9 | 68.0 | 69.1 | 66.0 | +0.5 (+0.2, +1.0, +0.3) | +0.6 (+0.2, +1.2, +0.3) | +1.9 (+1.8, +1.6, +2.2) | -0.1 (-0.1, -0.2, +0.0) |
| 54E | shape | 98.7 | 100.0 | 94.3 | 87.2 | 92.5 | 99.5 | 99.7 | 99.8 | 100.0 | 100.0 | +1.1 (+1.1, +1.2, +1.0) | +1.1 (+1.1, +1.2, +1.0) | -0.3 (-0.3, -0.2, -0.2) | +7.3 (+7.9, +6.8, +7.2) |
| 54E | deformation | 59.0 | 29.4 | 63.7 | 29.0 | 61.3 | 62.7 | 62.8 | 63.1 | 65.1 | 58.0 | +3.8 (+3.0, +3.6, +4.6) | +4.1 (+3.7, +3.9, +4.8) | +4.8 (+4.9, +4.7, +4.8) | +1.4 (+0.7, +1.7, +2.0) |
| 54E | texture | 43.3 | 14.4 | 34.7 | 51.6 | 49.3 | 53.4 | 55.0 | 54.2 | 55.9 | 40.1 | +11.7 (+14.8, +10.2, +10.1) | +10.9 (+13.7, +9.5, +9.5) | +15.0 (+16.0, +15.5, +13.4) | +5.7 (+7.5, +4.8, +4.8) |
| 54E | **mean** | 67.0 | 47.9 | 64.2 | 55.9 | 67.7 | 71.9 | 72.5 | 72.4 | 73.7 | 66.0 | +5.5 (+6.3, +5.0, +5.2) | +5.4 (+6.2, +4.8, +5.0) | +6.5 (+6.8, +6.7, +6.0) | +4.8 (+5.3, +4.4, +4.7) |

## Span over the simplex, 100 % of the labels, test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | shape | 0.5 | 0.0 | 0.5 | +0.0 (+0.0, +0.0, +0.0) | -0.2 (-0.5, +0.0, +0.0) | +0.2 (+0.5, +0.0, +0.0) |
| A1 | deformation | 2.8 | 2.2 | 0.7 | +1.8 (+3.0, +3.0, -0.5) | +1.2 (+0.5, +1.0, +2.0) | +0.7 (+2.5, +2.0, -2.5) |
| A1 | texture | 7.0 | 0.7 | 6.3 | +6.5 (+6.5, +6.0, +7.0) | +0.2 (-0.5, +0.0, +1.0) | +6.3 (+7.0, +6.0, +6.0) |
| A1 | **mean** | 3.4 | 0.9 | 2.5 | +2.8 (+3.2, +3.0, +2.2) | +0.4 (-0.2, +0.3, +1.0) | +2.4 (+3.3, +2.7, +1.2) |
| 54E | shape | 2.0 | 0.0 | 2.0 | +1.8 (+2.0, +2.5, +1.0) | -0.2 (+0.0, +0.0, -0.5) | +2.0 (+2.0, +2.5, +1.5) |
| 54E | deformation | 32.5 | 3.7 | 28.8 | +31.7 (+33.5, +34.0, +27.5) | +3.0 (+2.5, +3.0, +3.5) | +28.7 (+31.0, +31.0, +24.0) |
| 54E | texture | 42.3 | 6.0 | 36.3 | +40.2 (+42.0, +35.5, +43.0) | +3.8 (+1.5, +1.5, +8.5) | +36.3 (+40.5, +34.0, +34.5) |
| 54E | **mean** | 25.6 | 3.2 | 22.4 | +24.6 (+25.8, +24.0, +23.8) | +2.2 (+1.3, +1.5, +3.8) | +22.3 (+24.5, +22.5, +20.0) |

## Span over the simplex, 5 and 10 % (strict budget), test points

Reproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).

| model | task | raw span | raw best - centroid | centroid - raw worst | reproducible span, per seed | reproducible best - centroid | centroid - reproducible worst |
|---|---|---|---|---|---|---|---|
| A1 | shape | 0.5 | 0.0 | 0.5 | +0.3 (+0.3, +0.4, +0.3) | -0.1 (-0.2, -0.1, -0.1) | +0.4 (+0.4, +0.5, +0.4) |
| A1 | deformation | 6.4 | 1.1 | 5.4 | +5.4 (+6.3, +5.8, +4.0) | -0.0 (-0.4, +1.4, -1.1) | +5.4 (+6.8, +4.4, +5.0) |
| A1 | texture | 5.6 | 2.3 | 3.3 | +4.4 (+4.0, +4.0, +5.1) | +1.7 (+1.5, +1.7, +1.8) | +2.7 (+2.5, +2.3, +3.4) |
| A1 | **mean** | 4.2 | 1.1 | 3.0 | +3.3 (+3.5, +3.4, +3.1) | +0.5 (+0.3, +1.0, +0.2) | +2.8 (+3.2, +2.4, +2.9) |
| 54E | shape | 13.0 | 1.4 | 11.6 | +11.8 (+13.1, +10.4, +12.0) | +1.1 (+1.3, +1.2, +0.9) | +10.7 (+11.8, +9.2, +11.0) |
| 54E | deformation | 45.2 | 5.2 | 40.0 | +42.9 (+45.4, +42.4, +40.9) | +3.8 (+2.7, +4.4, +4.3) | +39.1 (+42.7, +37.9, +36.6) |
| 54E | texture | 44.6 | 11.9 | 32.7 | +43.0 (+48.2, +42.3, +38.6) | +10.8 (+13.7, +9.4, +9.4) | +32.2 (+34.5, +32.8, +29.2) |
| 54E | **mean** | 34.2 | 6.2 | 28.1 | +32.6 (+35.6, +31.7, +30.5) | +5.3 (+5.9, +5.0, +4.9) | +27.3 (+29.7, +26.6, +25.6) |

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
| shape | **-0.2** | +1.2 | +0.5 |
| deformation | -0.3 | **+1.2** | +0.0 |
| texture | -0.5 | +2.0 | **+0.2** |

Own task +0.39; own minus other task, per seed -0.1 (-0.3, -0.1, +0.2).

## Transfer between tasks, 54E, 100 % of the labels

Row: task that chose the preference (consensus of the other seeds). Column: task evaluated. Points against the centroid.

| chosen for | shape | deformation | texture |
|---|---|---|---|
| shape | **-0.2** | -0.2 | +5.8 |
| deformation | -0.7 | **+2.5** | -10.3 |
| texture | -1.0 | -7.0 | **+4.3** |

Own task +2.22; own minus other task, per seed +4.4 (+2.2, +2.1, +9.0).
