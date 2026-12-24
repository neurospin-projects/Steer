## Verdict

| question | answer |
|---|---|
| 54E - P | incomplete |
| 54E - A1 | incomplete |
| steering rule, seed 42 | 0/4 vertices pass (54E), 0/4 (A1) |

## Primary endpoint (strict budget, mean of 5 and 10 % labels, best single representation)

| seed | task | P | A1 | 54E | 54E - P | 54E - A1 |
|---|---|---|---|---|---|---|
| 42 | shape | 100.0 ± 0.0 [100.0] | 100.0 ± 0.0 [100.0] | 100.0 ± 0.0 [100.0] | +0.0 (+0.0, +0.0) [+0.0] | +0.0 (+0.0, +0.0) [+0.0] |
| 42 | deformation | 70.4 ± 2.5 [71.7] | 71.5 ± 1.6 [71.6] | 73.5 ± 1.5 [72.5] | +3.1 (+2.2, +3.9) [+0.8] * | +2.0 (+1.3, +2.8) [+0.9] * |
| 42 | texture | 50.6 ± 1.8 [48.8] | 55.4 ± 1.5 [54.1] | 61.9 ± 1.5 [61.0] | +11.3 (+10.4, +12.1) [+12.1] * | +6.5 (+5.8, +7.2) [+6.9] * |
| 42 | mean | 73.7 ± 1.0 [73.5] | 75.6 ± 0.9 [75.2] | 78.5 ± 0.9 [77.8] | +4.8 (+4.4, +5.2) [+4.3] * | +2.9 (+2.5, +3.2) [+2.6] * |

## Over seeds

| task | difference | mean over seeds, held-out [test] | SD between training seeds | SD between labelled subsets (mean) | each seed |
|---|---|---|---|---|---|
| shape | 54E - P | +0.0 [+0.0] | - | 0.0 | +0.0 |
| shape | 54E - A1 | +0.0 [+0.0] | - | 0.0 | +0.0 |
| deformation | 54E - P | +3.1 [+0.8] | - | 1.3 | +3.1 |
| deformation | 54E - A1 | +2.0 [+0.9] | - | 0.5 | +2.0 |
| texture | 54E - P | +11.3 [+12.1] | - | 2.8 | +11.3 |
| texture | 54E - A1 | +6.5 [+6.9] | - | 1.8 | +6.5 |
| mean | 54E - P | +4.8 [+4.3] | - | 1.1 | +4.8 |
| mean | 54E - A1 | +2.9 [+2.6] | - | 0.6 | +2.9 |

## What 54E chose (5 and 10 %, 10 subsets)

| seed | shape | deformation | texture |
|---|---|---|---|
| 42 | r2@R 10/10 | u1@U1 10/10 | h2@U2 9/10, h2@C 1/10 |

## Exp54 steering rule (points lost from the centroid to the vertex, linear/MLP)

| seed | run | encoder | unwanted factor (at least 10) | wanted factor (at most 3) | rank kept | rule |
|---|---|---|---|---|---|---|
| 42 | A1 | h1 at R | deformation +5.2/+4.6 [+10.5/+7.0] | shape -1.4/-0.8 | yes | fail |
| 42 | A1 | h1 at U1 | shape +1.4/+1.5 [+1.0/+3.0] | deformation -2.2/+0.9 | yes | fail |
| 42 | A1 | h2 at R | texture +2.2/+3.1 [+7.5/+5.0] | shape +0.0/-0.1 | yes | fail |
| 42 | A1 | h2 at U2 | shape +0.1/+0.2 [+0.0/+0.0] | texture -2.3/-0.8 | yes | fail |
| 42 | 54E | h1 at R | deformation +33.0/+43.5 [+33.0/+39.0] | shape -2.9/-3.5 | no | fail |
| 42 | 54E | h1 at U1 | shape +6.6/+8.8 [+4.0/+7.5] | deformation -1.9/-1.1 | yes | fail |
| 42 | 54E | h2 at R | texture +46.1/+44.1 [+47.5/+43.5] | shape -0.0/-1.3 | no | fail |
| 42 | 54E | h2 at U2 | shape +2.2/+11.4 [+2.0/+10.5] | texture -2.4/-7.4 | yes | fail |

## Unwanted factor in the heads, linear/MLP, held-out [test]

| seed | run | head | unwanted factor | at the centroid | at its own vertex | wanted factor at its vertex |
|---|---|---|---|---|---|---|
| 42 | A1 | u1 | shape | 70/81 [72/84] | 65/75 [69/76] | 80/84 |
| 42 | A1 | u2 | shape | 79/91 [77/93] | 71/84 [73/86] | 62/69 |
| 42 | A1 | r1 | deformation | 70/78 [68/78] | 64/73 [64/76] | 99/99 |
| 42 | A1 | r2 | texture | 66/64 [64/64] | 62/58 [60/58] | 100/100 |
| 42 | 54E | u1 | shape | 76/82 [81/85] | 57/64 [60/62] | 81/83 |
| 42 | 54E | u2 | shape | 96/96 [94/95] | 39/40 [39/39] | 70/72 |
| 42 | 54E | r1 | deformation | 70/73 [68/70] | 40/27 [42/20] | 98/98 |
| 42 | 54E | r2 | texture | 64/61 [60/59] | 23/10 [22/11] | 100/100 |

## Geometry

| seed | run | rank h1 C | R | U1 | rank h2 C | R | U2 | CKA h1 C-R | C-U1 | CKA h2 C-R | C-U2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | A1 | 95 | 93 | 95 | 57 | 61 | 53 | 0.95 | 0.99 | 0.97 | 0.99 |
| 42 | 54E | 96 | 5 | 86 | 50 | 4 | 37 | 0.10 | 0.90 | 0.24 | 0.89 |
