# EXP55-ext 3: is the advantage of 54E a matter of a larger search?

Trifeature V2, one training seed (42). Evaluation only. Accuracy on the 3,000 held-out images ± SD over the five labelled subsets, [200 test images] in brackets. Differences: 95 % paired bootstrap interval over images; * = at least 1 point, interval above 0, same sign on the test split. The bootstrap does not contain training-seed variability: that is Exp56.

Strict budget: no validation label is used. For each task and each labelled subset, 5-fold cross-validation inside the labelled images chooses C, the single encoder or head (h1, h2, r1, r2, u1, u2) and, for conditional models, the preference (centroid or one of the three vertices).

## Answer

- **No, not of the number of candidates.** With 6 candidates, like P, 54E at the *intended* vertex of each task gains +5.0 [+4.4]. Searching 24 or 96 candidates gives no more (+4.8, +4.1).
- **It is a matter of knowing which vertex belongs to the task.** With 6 candidates and no such knowledge, 54E is no better than P: +0.6 at the centroid, -5.5 at a random preference, -6.9 with 6 random candidates of the 24.
- One global preference for the three tasks gives +1.5 [+2.0], after 96 candidates.
- For A1 the choice hardly matters (+1.4 to +2.0), again because the preference changes little.

The fair statement is therefore: *54E beats the plain model if the preference is matched to the task, either by prior knowledge at no extra cost, or by a search inside the labelled images (24 candidates instead of 6).* It is not a better representation at one fixed preference.

"Matched 6" draws 6 random candidates among 24 (mean of 20 draws). It is a severe control: P's own 6 candidates are not random but one of each representation.

| model | candidates allowed | candidates per task | values of C | probe fits per task and subset | shape | deformation | texture | mean | mean - P |
|---|---|---|---|---|---|---|---|---|---|
| P | centroid | 6 | 4 | 121 | 100.0 ± 0.0 [100.0] | 70.4 ± 2.5 [71.7] | 50.6 ± 1.8 [48.8] | 73.7 ± 1.0 [73.5] |  |
| A1 | centroid | 6 | 4 | 121 | 100.0 ± 0.0 [100.0] | 71.2 ± 1.7 [71.0] | 54.0 ± 0.9 [51.8] | 75.1 ± 0.7 [74.3] | +1.4 (+1.0, +1.7) [+0.8] * |
| A1 | random preference | 6 | 4 | 121 | 100.0 ± 0.0 [100.0] | 70.9 ± 1.6 [70.6] | 54.4 ± 1.1 [52.5] | 75.1 ± 0.7 [74.4] | +1.4 (+1.0, +1.7) [+0.8] * |
| A1 | intended | 6 | 4 | 121 | 100.0 ± 0.0 [100.0] | 71.5 ± 1.4 [71.6] | 55.3 ± 1.5 [53.5] | 75.6 ± 0.7 [75.0] | +1.9 (+1.5, +2.3) [+1.5] * |
| A1 | best global | 96 | 4 | 1921 | 99.9 ± 0.1 [100.0] | 71.3 ± 1.5 [71.3] | 55.3 ± 1.3 [54.0] | 75.5 ± 0.8 [75.1] | +1.8 (+1.5, +2.2) [+1.6] * |
| A1 | matched 6 | 6 | 4 | 121 | 99.2 ± 0.1 [99.3] | 64.7 ± 1.4 [64.8] | 49.8 ± 1.0 [48.2] | 71.2 ± 0.6 [70.8] | -2.5 (-2.8, -2.2) [-2.8] |
| A1 | vertices | 18 | 4 | 361 | 100.0 ± 0.0 [100.0] | 71.4 ± 1.4 [71.6] | 55.7 ± 1.4 [54.5] | 75.7 ± 0.7 [75.4] | +2.0 (+1.6, +2.4) [+1.9] * |
| A1 | vertices + centroid | 24 | 4 | 481 | 100.0 ± 0.0 [100.0] | 71.5 ± 1.6 [71.6] | 55.4 ± 1.5 [54.1] | 75.6 ± 0.9 [75.2] | +1.9 (+1.6, +2.3) [+1.7] * |
| A1 | full grid | 96 | 4 | 1921 | 100.0 ± 0.0 [100.0] | 71.3 ± 1.6 [71.2] | 55.2 ± 1.3 [53.8] | 75.5 ± 0.7 [75.0] | +1.8 (+1.5, +2.2) [+1.5] * |
| C1 | centroid | 6 | 4 | 121 | 100.0 ± 0.0 [100.0] | 69.8 ± 2.3 [71.1] | 53.9 ± 1.6 [53.6] | 74.6 ± 0.7 [74.9] | +0.9 (+0.5, +1.2) [+1.4] |
| C1 | random preference | 6 | 4 | 121 | 99.8 ± 0.0 [99.7] | 69.3 ± 2.2 [70.7] | 53.9 ± 1.1 [52.9] | 74.3 ± 0.8 [74.5] | +0.7 (+0.3, +1.0) [+0.9] |
| C1 | intended | 6 | 4 | 121 | 100.0 ± 0.0 [100.0] | 70.0 ± 2.4 [71.4] | 57.3 ± 1.2 [56.5] | 75.7 ± 0.8 [76.0] | +2.1 (+1.7, +2.4) [+2.4] * |
| C1 | best global | 96 | 4 | 1921 | 99.7 ± 0.3 [99.4] | 69.9 ± 2.1 [71.4] | 56.1 ± 1.8 [54.8] | 75.2 ± 1.0 [75.2] | +1.5 (+1.2, +1.9) [+1.7] * |
| C1 | matched 6 | 6 | 4 | 121 | 99.2 ± 0.1 [99.0] | 61.8 ± 2.1 [63.2] | 44.3 ± 0.9 [44.0] | 68.4 ± 0.7 [68.7] | -5.2 (-5.6, -4.9) [-4.8] |
| C1 | vertices | 18 | 4 | 361 | 100.0 ± 0.0 [100.0] | 69.7 ± 2.4 [71.2] | 57.2 ± 0.9 [57.2] | 75.6 ± 0.9 [76.1] | +2.0 (+1.6, +2.3) [+2.6] * |
| C1 | vertices + centroid | 24 | 4 | 481 | 100.0 ± 0.0 [100.0] | 69.9 ± 2.6 [70.9] | 56.9 ± 1.2 [57.1] | 75.6 ± 1.0 [76.0] | +1.9 (+1.5, +2.3) [+2.5] * |
| C1 | full grid | 96 | 4 | 1921 | 100.0 ± 0.0 [100.0] | 69.7 ± 2.5 [71.1] | 57.2 ± 1.0 [56.2] | 75.6 ± 1.1 [75.8] | +2.0 (+1.6, +2.3) [+2.3] * |
| 54E | centroid | 6 | 4 | 121 | 99.8 ± 0.0 [100.0] | 69.9 ± 1.3 [71.9] | 53.1 ± 1.6 [52.9] | 74.3 ± 0.5 [74.9] | +0.6 (+0.2, +1.0) [+1.4] |
| 54E | random preference | 6 | 4 | 121 | 95.4 ± 0.3 [95.7] | 58.4 ± 1.2 [59.2] | 50.8 ± 0.8 [50.1] | 68.2 ± 0.3 [68.3] | -5.5 (-5.9, -5.2) [-5.2] |
| 54E | intended | 6 | 4 | 121 | 100.0 ± 0.0 [100.0] | 73.5 ± 1.5 [72.5] | 62.6 ± 1.1 [61.3] | 78.7 ± 0.8 [77.9] | +5.0 (+4.6, +5.4) [+4.4] * |
| 54E | best global | 96 | 4 | 1921 | 97.4 ± 2.9 [97.4] | 70.4 ± 2.6 [71.8] | 57.9 ± 1.0 [57.2] | 75.2 ± 0.7 [75.5] | +1.5 (+1.1, +1.9) [+2.0] * |
| 54E | matched 6 | 6 | 4 | 121 | 98.5 ± 0.1 [98.6] | 58.3 ± 1.4 [58.8] | 43.5 ± 0.4 [42.9] | 66.8 ± 0.5 [66.8] | -6.9 (-7.3, -6.6) [-6.8] |
| 54E | vertices | 18 | 4 | 361 | 100.0 ± 0.0 [100.0] | 73.5 ± 1.5 [72.5] | 62.6 ± 1.1 [61.3] | 78.7 ± 0.8 [77.9] | +5.0 (+4.6, +5.4) [+4.4] * |
| 54E | vertices + centroid | 24 | 4 | 481 | 100.0 ± 0.0 [100.0] | 73.5 ± 1.5 [72.5] | 61.9 ± 1.5 [61.0] | 78.5 ± 0.9 [77.8] | +4.8 (+4.4, +5.2) [+4.3] * |
| 54E | full grid | 96 | 4 | 1921 | 100.0 ± 0.0 [100.0] | 72.7 ± 2.0 [72.2] | 60.8 ± 1.2 [60.3] | 77.8 ± 0.8 [77.5] | +4.1 (+3.7, +4.5) [+4.0] * |
| 54B | centroid | 6 | 4 | 121 | 98.0 ± 0.2 [96.6] | 65.2 ± 1.9 [65.8] | 51.3 ± 2.5 [50.4] | 71.5 ± 1.2 [71.0] | -2.2 (-2.7, -1.8) [-2.5] |
| 54B | random preference | 6 | 4 | 121 | 91.0 ± 0.2 [90.9] | 58.1 ± 1.7 [58.7] | 49.3 ± 1.4 [49.1] | 66.1 ± 0.8 [66.2] | -7.6 (-7.9, -7.2) [-7.3] |
| 54B | intended | 6 | 4 | 121 | 99.8 ± 0.3 [99.9] | 72.8 ± 1.3 [74.8] | 61.9 ± 1.7 [61.3] | 78.2 ± 0.9 [78.7] | +4.5 (+4.1, +5.0) [+5.2] * |
| 54B | best global | 96 | 4 | 1921 | 91.7 ± 6.1 [91.4] | 68.6 ± 3.5 [70.1] | 55.3 ± 2.7 [55.5] | 71.9 ± 1.4 [72.3] | -1.8 (-2.2, -1.4) [-1.2] |
| 54B | matched 6 | 6 | 4 | 121 | 96.0 ± 0.1 [96.2] | 56.5 ± 1.4 [57.9] | 39.1 ± 0.7 [39.3] | 63.9 ± 0.7 [64.4] | -9.8 (-10.2, -9.4) [-9.1] |
| 54B | vertices | 18 | 4 | 361 | 99.8 ± 0.3 [99.9] | 72.8 ± 1.3 [74.8] | 61.9 ± 1.7 [61.3] | 78.2 ± 0.9 [78.7] | +4.5 (+4.1, +5.0) [+5.2] * |
| 54B | vertices + centroid | 24 | 4 | 481 | 99.8 ± 0.3 [99.9] | 71.8 ± 2.9 [73.9] | 61.1 ± 3.2 [60.5] | 77.6 ± 1.7 [78.2] | +3.9 (+3.5, +4.3) [+4.6] * |
| 54B | full grid | 96 | 4 | 1921 | 99.8 ± 0.3 [99.9] | 72.6 ± 1.8 [74.7] | 61.0 ± 1.8 [59.2] | 77.8 ± 1.1 [77.9] | +4.1 (+3.7, +4.5) [+4.4] * |

"Probe fits" = candidates x 4 values of C x 5 folds + 1 final fit. The baselines without preference (FactorCL, CoMM, SimCLR, CLIP) were given only their real choices: representation and C.
