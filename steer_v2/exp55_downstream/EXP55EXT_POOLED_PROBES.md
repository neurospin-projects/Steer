# EXP55-ext 2: does one classifier work at every preference?

Trifeature V2, one training seed (42). Evaluation only. Accuracy on the 3,000 held-out images ± SD over the five labelled subsets, [200 test images] in brackets. Differences: 95 % paired bootstrap interval over images; * = at least 1 point, interval above 0, same sign on the test split. The bootstrap does not contain training-seed variability: that is Exp56.

Concatenated encoders (512 values) or the four heads (512 values). A: refitted at each preference. B: trained at the centroid. C: trained on all 16 preferences, each copy weighted 1/16. D: one random preference per image. No classifier receives the preference. All copies of an image are in the same fold. The probes are solved to their optimum, so optimiser steps play no role.

## Answer

- **A classifier trained at the centroid does not transfer to the vertices of 54E.** On the encoders at the intended vertex, 5 % labels: 64.0 when refitted, 34.1 with the centroid classifier. For shape at R it falls from 100 to 15. The information is there; it is coded differently.
- **One pooled classifier is enough on the encoders of 54E**: +1.0 [+1.0] at 5 % and +1.9 [+1.6] at 10 % compared with refitting. It has seen the labelled images at every preference, which acts as augmentation.
- **On the four heads, the pooled classifier loses 4 to 6 points.** The heads change more than one linear rule can follow.
- One random preference per image is clearly worse for 54E and 54B (-6 to -17 points).
- A1 does not care (all within about 1 point), because its representations change little with the preference.

So for 54E the preference changes the code, not only the emphasis. A user would need a pooled or a refitted classifier; a single classifier made at the centroid is not enough.

| model | labels | representation | B - A | C - A | D - A |
|---|---|---|---|---|---|
| A1 | 5 % | enc | -1.1 (-1.3, -0.9) [-0.5] | -0.6 (-0.8, -0.4) [-0.4] | -0.9 (-1.1, -0.6) [-0.8] |
| A1 | 5 % | heads | -0.5 (-0.7, -0.3) [-0.3] | -0.4 (-0.6, -0.2) [-0.8] | -0.7 (-0.9, -0.5) [-0.6] |
| A1 | 10 % | enc | -0.3 (-0.5, -0.1) [-0.3] | -0.4 (-0.6, -0.2) [-0.3] | -0.9 (-1.1, -0.7) [-0.4] |
| A1 | 10 % | heads | -0.7 (-1.0, -0.5) [-0.9] | -0.7 (-0.9, -0.5) [-1.5] | -1.1 (-1.3, -0.9) [-1.0] |
| C1 | 5 % | enc | -1.8 (-2.1, -1.6) [-0.7] | -0.5 (-0.8, -0.2) [-0.0] | -2.6 (-2.9, -2.3) [-1.4] |
| C1 | 5 % | heads | -0.9 (-1.1, -0.6) [+0.2] | -1.6 (-1.9, -1.4) [-1.2] | -1.9 (-2.1, -1.6) [-1.2] |
| C1 | 10 % | enc | -1.2 (-1.5, -0.9) [-1.9] | -0.3 (-0.6, -0.1) [-1.2] | -2.5 (-2.8, -2.2) [-3.0] |
| C1 | 10 % | heads | -0.8 (-1.1, -0.6) [-0.6] | -1.4 (-1.7, -1.2) [-1.3] | -1.7 (-2.0, -1.4) [-1.6] |
| 54E | 5 % | enc | -11.1 (-11.6, -10.6) [-10.9] | +1.0 (+0.7, +1.4) [+1.0] * | -14.9 (-15.4, -14.4) [-15.4] |
| 54E | 5 % | heads | -5.7 (-6.2, -5.3) [-5.8] | -6.1 (-6.5, -5.7) [-5.7] | -13.5 (-14.0, -13.0) [-12.6] |
| 54E | 10 % | enc | -8.6 (-9.1, -8.2) [-9.5] | +1.9 (+1.5, +2.3) [+1.6] * | -6.5 (-6.9, -6.0) [-8.1] |
| 54E | 10 % | heads | -6.3 (-6.7, -5.9) [-6.4] | -4.4 (-4.8, -4.1) [-4.3] | -12.0 (-12.4, -11.5) [-11.9] |
| 54B | 5 % | enc | -11.9 (-12.4, -11.3) [-11.7] | -0.5 (-0.9, -0.1) [-0.1] | -14.7 (-15.2, -14.1) [-13.8] |
| 54B | 5 % | heads | -11.8 (-12.3, -11.2) [-12.4] | -5.7 (-6.1, -5.3) [-5.5] | -17.1 (-17.6, -16.5) [-17.7] |
| 54B | 10 % | enc | -11.7 (-12.3, -11.1) [-10.8] | +0.2 (-0.2, +0.5) [+0.8] | -10.2 (-10.7, -9.7) [-9.0] |
| 54B | 10 % | heads | -11.0 (-11.6, -10.5) [-10.8] | -5.8 (-6.2, -5.3) [-5.3] | -16.3 (-16.9, -15.7) [-16.4] |

Values: accuracy at the centroid / at the intended vertex / at the preference chosen by cross-validation, then the span (largest minus smallest accuracy over the 16 preferences).

| model | labels | representation | task | A refitted: centroid / intended / chosen; span over 16 preferences | B trained at the centroid | C pooled | D one random preference per image |
|---|---|---|---|---|---|---|---|
| A1 | 5 % | enc | mean | 57.7 / 60.0 / 59.7; span 7.7 | 57.6 / 59.2 / 58.6; span 6.2 | 57.3 / 59.3 / 59.1; span 6.0 | 57.2 / 59.3 / 58.8; span 6.9 |
| A1 | 5 % | heads | mean | 61.1 / 62.3 / 61.8; span 3.9 | 61.3 / 61.6 / 61.3; span 3.1 | 61.4 / 61.8 / 61.5; span 3.0 | 61.0 / 61.6 / 61.1; span 3.3 |
| A1 | 10 % | enc | mean | 66.0 / 67.6 / 67.3; span 6.2 | 66.2 / 67.1 / 67.0; span 6.1 | 66.1 / 67.3 / 66.9; span 5.7 | 65.4 / 66.6 / 66.4; span 6.5 |
| A1 | 10 % | heads | mean | 68.3 / 69.2 / 69.5; span 5.3 | 68.3 / 68.6 / 68.7; span 4.0 | 68.2 / 68.6 / 68.8; span 3.8 | 67.9 / 68.3 / 68.4; span 4.3 |
| C1 | 5 % | enc | mean | 56.7 / 61.7 / 61.1; span 16.9 | 56.5 / 59.7 / 59.3; span 18.3 | 57.1 / 60.9 / 60.6; span 15.2 | 55.4 / 59.3 / 58.5; span 19.8 |
| C1 | 5 % | heads | mean | 59.5 / 60.0 / 60.3; span 7.1 | 59.5 / 59.3 / 59.5; span 8.4 | 58.5 / 58.6 / 58.7; span 5.8 | 58.6 / 58.8 / 58.5; span 7.5 |
| C1 | 10 % | enc | mean | 64.4 / 68.3 / 68.1; span 14.4 | 64.7 / 66.9 / 66.9; span 20.8 | 65.4 / 68.0 / 67.8; span 14.9 | 63.1 / 65.9 / 65.6; span 19.0 |
| C1 | 10 % | heads | mean | 65.2 / 65.8 / 66.0; span 7.2 | 65.1 / 64.6 / 65.2; span 10.5 | 64.5 / 64.4 / 64.6; span 7.5 | 64.3 / 64.3 / 64.3; span 8.8 |
| 54E | 5 % | enc | shape | 82.8 / 100.0 / 100.0; span 70.4 | 82.8 / 15.4 / 82.8; span 69.7 | 94.0 / 99.9 / 99.5; span 56.8 | 72.3 / 60.0 / 75.1; span 56.7 |
| 54E | 5 % | enc | deformation | 42.1 / 41.2 / 45.3; span 33.8 | 42.0 / 42.2 / 41.2; span 33.7 | 42.2 / 48.4 / 48.3; span 39.2 | 32.5 / 37.8 / 36.5; span 27.8 |
| 54E | 5 % | enc | texture | 40.4 / 50.8 / 55.3; span 45.3 | 40.8 / 44.7 / 43.4; span 35.1 | 39.0 / 54.8 / 55.9; span 45.9 | 31.9 / 43.6 / 44.2; span 34.9 |
| 54E | 5 % | enc | mean | 55.1 / 64.0 / 66.9; span 49.8 | 55.2 / 34.1 / 55.8; span 46.1 | 58.4 / 67.7 / 67.9; span 47.3 | 45.6 / 47.1 / 52.0; span 39.8 |
| 54E | 5 % | heads | shape | 97.9 / 100.0 / 100.0; span 18.0 | 97.7 / 99.5 / 99.5; span 41.7 | 98.1 / 99.9 / 99.9; span 17.9 | 96.5 / 99.4 / 99.0; span 29.0 |
| 54E | 5 % | heads | deformation | 57.6 / 61.4 / 60.9; span 47.4 | 57.8 / 60.4 / 60.0; span 49.9 | 50.8 / 57.0 / 57.9; span 46.7 | 42.7 / 46.7 / 46.3; span 36.5 |
| 54E | 5 % | heads | texture | 29.2 / 43.0 / 44.6; span 33.6 | 28.9 / 20.5 / 28.7; span 19.4 | 21.2 / 30.8 / 29.2; span 22.5 | 17.4 / 22.6 / 19.7; span 12.8 |
| 54E | 5 % | heads | mean | 61.5 / 68.1 / 68.5; span 33.0 | 61.5 / 60.1 / 62.7; span 37.0 | 56.7 / 62.6 / 62.4; span 29.0 | 52.2 / 56.2 / 55.0; span 26.1 |
| 54E | 10 % | enc | mean | 64.1 / 69.8 / 71.5; span 43.7 | 63.9 / 36.5 / 62.9; span 53.2 | 65.9 / 73.1 / 73.4; span 45.4 | 55.6 / 59.5 / 65.0; span 48.8 |
| 54E | 10 % | heads | mean | 68.0 / 74.8 / 75.0; span 35.4 | 68.1 / 64.3 / 68.8; span 42.7 | 63.9 / 71.0 / 70.6; span 34.9 | 58.2 / 64.0 / 63.1; span 31.5 |
| 54B | 5 % | enc | mean | 52.6 / 64.4 / 65.2; span 47.1 | 52.6 / 31.5 / 53.3; span 43.7 | 56.4 / 65.2 / 64.7; span 46.5 | 41.8 / 44.2 / 50.5; span 38.9 |
| 54B | 5 % | heads | mean | 55.4 / 63.2 / 66.5; span 33.9 | 55.5 / 48.8 / 54.8; span 41.0 | 50.8 / 58.4 / 60.8; span 32.4 | 45.1 / 49.7 / 49.5; span 28.0 |
| 54B | 10 % | enc | mean | 60.4 / 69.7 / 71.8; span 40.3 | 60.2 / 31.5 / 60.1; span 49.5 | 64.3 / 71.0 / 72.0; span 43.8 | 52.1 / 55.4 / 61.6; span 47.1 |
| 54B | 10 % | heads | mean | 62.3 / 69.9 / 72.9; span 36.3 | 62.3 / 53.2 / 61.9; span 48.2 | 58.7 / 65.5 / 67.2; span 36.1 | 51.7 / 55.9 / 56.6; span 29.9 |

Per task for every model: `tables_ext/fixed_or_refitted.md`. A large span is not a quality by itself: for 54E it comes mostly from accuracy falling at the preferences that ask for another factor.

Not run: pooled classifiers at 1, 25 and 100 % labels.
