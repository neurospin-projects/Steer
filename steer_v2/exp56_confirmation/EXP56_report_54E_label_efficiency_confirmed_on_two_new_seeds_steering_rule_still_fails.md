# EXP56 report: the few-label gain of 54E is confirmed on two new seeds; the steering rule still fails

Trifeature V2. Seed 42 is exploratory (the hypothesis was found on it); 43 and 44 are the replication. Strict budget: classifier, representation and preference chosen by cross-validation inside the labelled images, no validation label. Held-out 3,000 images [200 test images]. `*` = advantage present by the rule of the protocol.

## Verdict

| question | answer |
|---|---|
| 54E better than P with 5 and 10 % labels | **confirmed** (+3.8 and +4.8; seed 42: +4.8) |
| 54E better than A1 with 5 and 10 % labels | **confirmed** (+3.1 and +3.8; seed 42: +2.9) |
| steering rule of Exp54 | **fails in every seed**, 0 of 4 vertices |

## Primary endpoint, mean of 5 and 10 % labels

| seed | task | P | A1 | 54E | 54E - P | 54E - A1 |
|---|---|---|---|---|---|---|
| 42 | shape | 100.0 ± 0.0 [100.0] | 100.0 ± 0.0 [100.0] | 100.0 ± 0.0 [100.0] | +0.0 (+0.0, +0.0) [+0.0] | +0.0 (+0.0, +0.0) [+0.0] |
| 42 | deformation | 70.4 ± 2.5 [71.7] | 71.5 ± 1.6 [71.6] | 73.5 ± 1.5 [72.5] | +3.1 (+2.2, +3.9) [+0.8] * | +2.0 (+1.3, +2.8) [+0.9] * |
| 42 | texture | 50.6 ± 1.8 [48.8] | 55.4 ± 1.5 [54.1] | 61.9 ± 1.5 [61.0] | +11.3 (+10.4, +12.1) [+12.1] * | +6.5 (+5.8, +7.2) [+6.9] * |
| 42 | mean | 73.7 ± 1.0 [73.5] | 75.6 ± 0.9 [75.2] | 78.5 ± 0.9 [77.8] | +4.8 (+4.4, +5.2) [+4.3] * | +2.9 (+2.5, +3.2) [+2.6] * |
| 43 | shape | 100.0 ± 0.0 [100.0] | 100.0 ± 0.0 [100.0] | 100.0 ± 0.0 [100.0] | +0.0 (+0.0, +0.0) [+0.0] | +0.0 (+0.0, +0.0) [+0.0] |
| 43 | deformation | 62.7 ± 1.5 [65.0] | 62.3 ± 1.5 [63.7] | 65.1 ± 1.8 [67.5] | +2.4 (+1.5, +3.3) [+2.5] * | +2.8 (+1.9, +3.7) [+3.8] * |
| 43 | texture | 48.2 ± 1.1 [46.5] | 50.4 ± 0.4 [48.8] | 57.1 ± 3.8 [57.1] | +8.9 (+8.1, +9.8) [+10.6] * | +6.7 (+5.9, +7.4) [+8.2] * |
| 43 | mean | 70.3 ± 0.7 [70.5] | 70.9 ± 0.5 [70.8] | 74.1 ± 1.3 [74.9] | +3.8 (+3.4, +4.2) [+4.4] * | +3.1 (+2.8, +3.5) [+4.0] * |
| 44 | shape | 100.0 ± 0.0 [100.0] | 100.0 ± 0.0 [100.0] | 100.0 ± 0.0 [100.0] | +0.0 (+0.0, +0.0) [+0.0] | +0.0 (+0.0, +0.0) [+0.0] |
| 44 | deformation | 67.8 ± 2.1 [70.4] | 67.0 ± 2.2 [67.4] | 69.3 ± 1.1 [71.2] | +1.6 (+0.7, +2.5) [+0.8] * | +2.3 (+1.6, +3.1) [+3.8] * |
| 44 | texture | 43.9 ± 1.4 [41.7] | 47.8 ± 2.4 [46.8] | 56.8 ± 1.5 [55.5] | +12.9 (+12.0, +13.8) [+13.9] * | +9.0 (+8.2, +9.8) [+8.8] * |
| 44 | mean | 70.6 ± 0.7 [70.7] | 71.6 ± 1.0 [71.4] | 75.4 ± 0.6 [75.6] | +4.8 (+4.4, +5.2) [+4.9] * | +3.8 (+3.4, +4.1) [+4.2] * |

Shape is at 100 % for every model, so the mean over three factors is carried by texture, and a little by deformation.

## Training seeds and labelled subsets, separately

| task | difference | mean over seeds, held-out [test] | SD between training seeds | SD between labelled subsets (mean) | each seed |
|---|---|---|---|---|---|
| shape | 54E - P | +0.0 [+0.0] | 0.0 | 0.0 | +0.0 / +0.0 / +0.0 |
| shape | 54E - A1 | +0.0 [+0.0] | 0.0 | 0.0 | +0.0 / +0.0 / +0.0 |
| deformation | 54E - P | +2.4 [+1.4] | 0.7 | 1.4 | +3.1 / +2.4 / +1.6 |
| deformation | 54E - A1 | +2.4 [+2.9] | 0.4 | 1.5 | +2.0 / +2.8 / +2.3 |
| texture | 54E - P | +11.0 [+12.2] | 2.0 | 2.7 | +11.3 / +8.9 / +12.9 |
| texture | 54E - A1 | +7.4 [+8.0] | 1.4 | 2.4 | +6.5 / +6.7 / +9.0 |
| mean | 54E - P | +4.5 [+4.5] | 0.6 | 1.1 | +4.8 / +3.8 / +4.8 |
| mean | 54E - A1 | +3.3 [+3.6] | 0.5 | 0.9 | +2.9 / +3.1 / +3.8 |

## How much comes from the preference (secondary)

| seed | task | 54E at the centroid only - P | 54E, 4 preferences - P | gain from the preference |
|---|---|---|---|---|
| 42 | texture | +2.5 (+1.7, +3.3) [+4.1] * | +11.3 (+10.4, +12.1) [+12.1] * | +8.8 (+8.1, +9.6) [+8.1] * |
| 42 | deformation | -0.5 (-1.5, +0.4) [+0.2] | +3.1 (+2.2, +4.0) [+0.8] * | +3.6 (+2.8, +4.4) [+0.6] * |
| 42 | mean | +0.6 (+0.2, +1.0) [+1.4] | +4.8 (+4.4, +5.2) [+4.3] * | +4.2 (+3.8, +4.6) [+2.9] * |
| 43 | texture | +3.0 (+2.2, +3.8) [+5.8] * | +8.9 (+8.1, +9.7) [+10.6] * | +5.9 (+5.2, +6.6) [+4.9] * |
| 43 | deformation | -2.5 (-3.4, -1.6) [-3.3] | +2.4 (+1.5, +3.3) [+2.5] * | +4.9 (+4.2, +5.7) [+5.8] * |
| 43 | mean | +0.2 (-0.2, +0.6) [+0.8] | +3.8 (+3.4, +4.2) [+4.4] * | +3.6 (+3.3, +3.9) [+3.6] * |
| 44 | texture | +0.8 (-0.0, +1.6) [+2.7] | +12.9 (+12.0, +13.8) [+13.9] * | +12.1 (+11.3, +13.0) [+11.2] * |
| 44 | deformation | -1.0 (-2.0, -0.1) [-3.2] | +1.6 (+0.7, +2.5) [+0.8] * | +2.6 (+1.8, +3.4) [+4.1] * |
| 44 | mean | -0.1 (-0.5, +0.3) [-0.2] | +4.8 (+4.4, +5.2) [+4.9] * | +4.9 (+4.5, +5.3) [+5.1] * |

At the centroid alone, 54E is as good as P (+0.6, +0.2, -0.1). The gain appears when the preference may be chosen, and the choice is stable: r2 at R for shape, u1 at U1 for deformation, h2 at U2 for texture, in 29, 29 and 27 or more of 30 draws.

## By number of labels (secondary)

| seed | labels | task | P | A1 | 54E | 54E - P | 54E - A1 |
|---|---|---|---|---|---|---|---|
| 42 | 5 % | texture | 46.0 ± 3.8 [44.3] | 51.3 ± 2.8 [50.6] | 57.6 ± 2.3 [58.0] | +11.7 (+10.7, +12.6) [+13.7] * | +6.3 (+5.5, +7.2) [+7.4] * |
| 42 | 5 % | mean | 71.2 ± 1.5 [70.9] | 73.5 ± 1.1 [73.3] | 76.3 ± 1.1 [76.2] | +5.1 (+4.6, +5.5) [+5.3] * | +2.8 (+2.4, +3.2) [+2.9] * |
| 42 | 10 % | texture | 55.3 ± 0.7 [53.4] | 59.4 ± 2.2 [57.6] | 66.2 ± 1.8 [64.0] | +10.9 (+9.8, +11.9) [+10.6] * | +6.7 (+5.9, +7.6) [+6.4] * |
| 42 | 10 % | mean | 76.1 ± 0.6 [76.2] | 77.7 ± 1.0 [77.1] | 80.6 ± 0.9 [79.5] | +4.5 (+4.0, +5.0) [+3.3] * | +2.9 (+2.5, +3.3) [+2.3] * |
| 42 | 25 % | texture | 64.6 ± 0.7 [60.2] | 68.7 ± 1.0 [67.0] | 71.4 ± 1.1 [68.2] | +6.9 (+5.8, +8.0) [+8.0] * | +2.8 (+1.9, +3.6) [+1.2] * |
| 42 | 25 % | mean | 80.5 ± 0.3 [79.4] | 81.9 ± 0.4 [81.0] | 83.2 ± 0.5 [82.0] | +2.7 (+2.2, +3.2) [+2.6] * | +1.2 (+0.8, +1.7) [+1.0] * |
| 42 | 100 % | texture | 72.8 ± 0.0 [71.5] | 75.6 ± 0.0 [73.0] | 75.8 ± 0.0 [73.0] | +3.0 (+1.4, +4.7) [+1.5] * | +0.3 (-1.1, +1.8) [+0.0] |
| 42 | 100 % | mean | 84.7 ± 0.0 [84.3] | 85.4 ± 0.0 [83.2] | 85.6 ± 0.0 [83.7] | +0.9 (+0.1, +1.6) [-0.7] | +0.1 (-0.5, +0.8) [+0.5] |
| 43 | 5 % | texture | 42.8 ± 2.7 [41.6] | 46.0 ± 1.9 [44.7] | 54.0 ± 3.8 [54.7] | +11.2 (+10.2, +12.2) [+13.1] * | +8.0 (+7.1, +8.9) [+10.0] * |
| 43 | 5 % | mean | 67.7 ± 1.1 [68.3] | 68.3 ± 0.7 [68.4] | 72.1 ± 1.2 [73.2] | +4.4 (+4.0, +4.9) [+4.8] * | +3.8 (+3.3, +4.2) [+4.8] * |
| 43 | 10 % | texture | 53.6 ± 0.6 [51.3] | 54.9 ± 1.3 [52.9] | 60.2 ± 4.6 [59.4] | +6.6 (+5.7, +7.6) [+8.1] * | +5.3 (+4.4, +6.2) [+6.5] * |
| 43 | 10 % | mean | 72.9 ± 0.5 [72.6] | 73.5 ± 0.7 [73.3] | 76.0 ± 1.6 [76.6] | +3.1 (+2.6, +3.6) [+3.9] * | +2.5 (+2.1, +3.0) [+3.3] * |
| 43 | 25 % | texture | 63.6 ± 0.7 [58.5] | 64.1 ± 1.7 [61.3] | 68.8 ± 0.8 [66.5] | +5.1 (+4.1, +6.3) [+8.0] * | +4.7 (+3.8, +5.6) [+5.2] * |
| 43 | 25 % | mean | 77.8 ± 0.3 [77.1] | 77.8 ± 0.6 [77.9] | 80.2 ± 0.3 [80.3] | +2.4 (+1.9, +2.9) [+3.2] * | +2.4 (+1.9, +2.8) [+2.4] * |
| 43 | 100 % | texture | 72.0 ± 0.0 [71.0] | 71.6 ± 0.0 [69.0] | 73.5 ± 0.0 [73.5] | +1.5 (-0.2, +3.2) [+2.5] | +1.9 (+0.4, +3.4) [+4.5] * |
| 43 | 100 % | mean | 82.4 ± 0.0 [82.7] | 82.1 ± 0.0 [81.8] | 83.0 ± 0.0 [83.8] | +0.6 (-0.1, +1.4) [+1.2] | +0.9 (+0.2, +1.6) [+2.0] |
| 44 | 5 % | texture | 39.9 ± 2.2 [37.4] | 42.3 ± 4.6 [42.7] | 52.4 ± 3.7 [52.5] | +12.5 (+11.5, +13.5) [+15.1] * | +10.1 (+9.2, +11.0) [+9.8] * |
| 44 | 5 % | mean | 68.4 ± 1.0 [68.6] | 69.1 ± 1.2 [69.5] | 73.2 ± 1.2 [73.8] | +4.8 (+4.3, +5.2) [+5.2] * | +4.1 (+3.7, +4.5) [+4.3] * |
| 44 | 10 % | texture | 47.9 ± 1.2 [46.0] | 53.3 ± 1.6 [50.8] | 61.2 ± 0.8 [58.6] | +13.3 (+12.2, +14.4) [+12.6] * | +7.9 (+7.0, +8.9) [+7.8] * |
| 44 | 10 % | mean | 72.7 ± 0.6 [72.8] | 74.1 ± 1.0 [73.3] | 77.6 ± 0.5 [77.4] | +4.9 (+4.4, +5.4) [+4.6] * | +3.4 (+3.0, +3.9) [+4.1] * |
| 44 | 25 % | texture | 55.7 ± 1.0 [53.4] | 63.6 ± 1.2 [61.3] | 66.1 ± 1.7 [64.0] | +10.4 (+9.2, +11.5) [+10.6] * | +2.5 (+1.5, +3.4) [+2.7] * |
| 44 | 25 % | mean | 76.5 ± 0.4 [76.6] | 79.0 ± 0.6 [78.4] | 80.3 ± 0.6 [80.5] | +3.8 (+3.2, +4.3) [+3.9] * | +1.3 (+0.9, +1.8) [+2.2] * |
| 44 | 100 % | texture | 64.8 ± 0.0 [64.0] | 70.3 ± 0.0 [64.5] | 72.0 ± 0.0 [71.0] | +7.2 (+5.5, +9.0) [+7.0] * | +1.7 (+0.1, +3.3) [+6.5] * |
| 44 | 100 % | mean | 81.0 ± 0.0 [81.2] | 82.9 ± 0.0 [80.0] | 83.3 ± 0.0 [83.2] | +2.3 (+1.5, +3.0) [+2.0] * | +0.4 (-0.3, +1.1) [+3.2] |

The gain shrinks as labels are added. With all labels, 54E - A1 is below 1 point on the mean.

## Steering rule, 54E (linear/MLP; points lost from the centroid to the vertex)

| seed | run | encoder | unwanted factor (at least 10) | wanted factor (at most 3) | rank kept | rule |
|---|---|---|---|---|---|---|
| 42 | 54E | h1 at R | deformation +33.0/+43.5 [+33.0/+39.0] | shape -2.9/-3.5 | no | fail |
| 42 | 54E | h1 at U1 | shape +6.6/+8.8 [+4.0/+7.5] | deformation -1.9/-1.1 | yes | fail |
| 42 | 54E | h2 at R | texture +46.1/+44.1 [+47.5/+43.5] | shape -0.0/-1.3 | no | fail |
| 42 | 54E | h2 at U2 | shape +2.2/+11.4 [+2.0/+10.5] | texture -2.4/-7.4 | yes | fail |
| 43 | 54E | h1 at R | deformation +33.5/+41.4 [+31.0/+36.5] | shape -4.2/-3.4 | no | fail |
| 43 | 54E | h1 at U1 | shape +7.1/+7.2 [+7.5/+8.0] | deformation +0.1/-1.2 | yes | fail |
| 43 | 54E | h2 at R | texture +39.2/+50.1 [+34.5/+47.5] | shape +0.0/+0.4 | no | fail |
| 43 | 54E | h2 at U2 | shape +2.0/+8.5 [+2.5/+8.0] | texture -4.1/-4.5 | yes | fail |
| 44 | 54E | h1 at R | deformation +25.2/+45.2 [+25.0/+46.0] | shape -3.6/-4.0 | no | fail |
| 44 | 54E | h1 at U1 | shape +5.7/+6.2 [+4.5/+7.5] | deformation -4.8/-2.4 | yes | fail |
| 44 | 54E | h2 at R | texture +37.8/+51.1 [+35.5/+49.0] | shape -0.2/-0.3 | no | fail |
| 44 | 54E | h2 at U2 | shape +1.5/+13.4 [+1.5/+13.0] | texture -5.5/-7.8 | yes | fail |

- At R the unwanted factors fall strongly, but the representation collapses to one direction, so the rank condition fails.
- At U1 and U2 shape stays readable in the encoder with all labels: it is suppressed, not removed.
- Centroid condition (54E within 3 points of A1): the linear probe loses up to 3.8 points and the MLP up to 6.0, so it is not met either.

## Shape in the unique heads, linear/MLP, held-out [test]

| seed | run | head | unwanted factor | at the centroid | at its own vertex | wanted factor at its vertex |
|---|---|---|---|---|---|---|
| 42 | A1 | u1 | shape | 70/81 [72/84] | 65/75 [69/76] | 80/84 |
| 42 | A1 | u2 | shape | 79/91 [77/93] | 71/84 [73/86] | 62/69 |
| 42 | 54E | u1 | shape | 76/82 [81/85] | 57/64 [60/62] | 81/83 |
| 42 | 54E | u2 | shape | 96/96 [94/95] | 39/40 [39/39] | 70/72 |
| 43 | A1 | u1 | shape | 77/83 [80/86] | 73/81 [73/83] | 75/79 |
| 43 | A1 | u2 | shape | 86/94 [82/94] | 76/91 [73/90] | 59/65 |
| 43 | 54E | u1 | shape | 77/84 [80/83] | 58/68 [61/70] | 75/80 |
| 43 | 54E | u2 | shape | 97/98 [96/97] | 48/51 [48/50] | 66/68 |
| 44 | A1 | u1 | shape | 72/79 [76/82] | 67/80 [70/82] | 79/83 |
| 44 | A1 | u2 | shape | 88/95 [89/96] | 82/92 [80/90] | 56/63 |
| 44 | 54E | u1 | shape | 78/84 [77/80] | 57/68 [57/66] | 77/81 |
| 44 | 54E | u2 | shape | 98/98 [98/98] | 51/54 [51/54] | 63/65 |

In 54E, u2 at its own vertex holds much less shape than at the centroid, but it stays far above chance (10 %). Shape in u1 falls less.

## Limits

- One synthetic dataset. The held-out images are the same for all seeds.
- 54E has 24 candidates, P has 6. The strict budget pays for this search with the labelled images only.
- The matching checks passed: same starting weights, samples and mined partners; 54E equals A1 exactly until the penalty starts.
- The 96-candidate search over the whole simplex was not repeated for seeds 43 and 44. Geometry per seed is in `tables/exp56_tables.md`.
