## Balanced accuracy, strict budget, 5 and 10 % labels

| model | seed 42 | mean | SD seeds | SD labelled subsets | 100 %: mean | SD seeds |
|---|---|---|---|---|---|---|
| SimCLR | 62.0 | 62.0 | - | 0.9 | 65.9 | - |
| CoMM | 61.5 | 61.5 | - | 1.6 | 65.7 | - |
| FactorCL | 62.2 | 62.2 | - | 0.6 | 65.9 | - |
| P | 60.9 | 60.9 | - | 1.7 | 64.1 | - |
| A1 | 60.8 | 60.8 | - | 0.9 | 64.5 | - |
| 54E | 60.0 | 60.0 | - | 0.9 | 63.0 | - |

## Differences, 5 and 10 % labels (95 % interval; * = present)

| difference | seed 42 | rule on 43 and 44 | 100 % labels, each seed |
|---|---|---|---|
| 54E - P | -0.9 (-1.3, -0.4) | incomplete | -1.1 |
| 54E - A1 | -0.7 (-1.1, -0.3) | incomplete | -1.6 |
| A1 - P | -0.1 (-0.5, +0.3) | incomplete | +0.5 |
| 54E - FactorCL | -2.2 (-2.7, -1.6) | incomplete | -2.9 |
| 54E - CoMM | -1.5 (-2.0, -0.9) | incomplete | -2.7 |
| P - SimCLR | -1.1 (-1.6, -0.6) | incomplete | -1.8 |
| P - raw | +0.0 (-0.5, +0.6) | incomplete | -1.9 |
| 54E - raw | -0.8 (-1.5, -0.2) | incomplete | -3.0 |

## Does the preference help?

| model | seed | centroid only | one preference and representation for all tasks | chosen per task | per task - centroid | per task - one for all |
|---|---|---|---|---|---|---|
| A1 | 42 | 61.4 | 62.3 | 60.8 | -0.7 (-0.9, -0.5) | -1.6 (-2.0, -1.2) |
| 54E | 42 | 60.1 | 60.9 | 60.0 | -0.0 (-0.3, +0.2) | -0.8 (-1.2, -0.5) |

## Preference chosen (10 draws: 5 and 10 % labels, 5 subsets)

| model | task | seed | C | R | U1 | U2 | most frequent choice |
|---|---|---|---|---|---|---|---|
| A1 | sentiment | 42 | 5 | 0 | 1 | 4 | h2@C (5/10) |
| A1 | happy | 42 | 3 | 2 | 4 | 1 | r1@U1 (2/10) |
| A1 | sad | 42 | 0 | 3 | 2 | 5 | r2@U2 (2/10) |
| A1 | anger | 42 | 5 | 2 | 2 | 1 | r2@C (2/10) |
| A1 | surprise | 42 | 0 | 2 | 3 | 5 | r2@U2 (2/10) |
| A1 | disgust | 42 | 2 | 2 | 2 | 4 | r1@U2 (1/10) |
| A1 | fear | 42 | 4 | 1 | 3 | 2 | h1@U1 (2/10) |
| 54E | sentiment | 42 | 4 | 2 | 4 | 0 | r2@U1 (3/10) |
| 54E | happy | 42 | 6 | 1 | 0 | 3 | r1@C (2/10) |
| 54E | sad | 42 | 2 | 5 | 0 | 3 | r1@U2 (3/10) |
| 54E | anger | 42 | 1 | 7 | 1 | 1 | r2@R (5/10) |
| 54E | surprise | 42 | 1 | 5 | 1 | 3 | r2@R (2/10) |
| 54E | disgust | 42 | 3 | 3 | 1 | 3 | h2@R (2/10) |
| 54E | fear | 42 | 4 | 2 | 1 | 3 | h1@U2 (3/10) |

## Per task, mean over seeds, 5 and 10 % labels (100 %)

| model | sentiment | happy | sad | anger | surprise | disgust | fear |
|---|---|---|---|---|---|---|---|
| SimCLR | 69.4 (70.3) | 63.8 (65.3) | 58.9 (61.8) | 59.1 (65.6) | 58.0 (63.6) | 70.8 (72.0) | 54.0 (62.8) |
| CoMM | 68.6 (69.5) | 64.1 (66.5) | 58.6 (63.0) | 59.1 (64.5) | 57.4 (63.3) | 68.4 (71.6) | 54.5 (61.3) |
| FactorCL | 68.0 (70.1) | 63.5 (68.8) | 59.2 (62.7) | 58.5 (64.9) | 60.3 (62.8) | 69.6 (71.3) | 56.4 (60.4) |
| P | 69.4 (70.7) | 61.7 (62.2) | 56.1 (62.4) | 60.1 (56.5) | 58.3 (62.8) | 66.5 (72.3) | 54.1 (61.7) |
| A1 | 68.8 (69.8) | 61.6 (63.5) | 57.1 (58.0) | 57.9 (65.1) | 57.1 (63.3) | 68.5 (72.2) | 54.3 (59.9) |
| 54E | 67.7 (69.6) | 60.0 (61.8) | 56.9 (57.2) | 59.0 (57.2) | 56.4 (62.1) | 65.4 (72.1) | 54.8 (60.9) |
