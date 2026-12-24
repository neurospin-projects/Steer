# EXP55-ext: main conclusions

Trifeature V2, one training seed (42). Evaluation only. Accuracy on the 3,000 held-out images ± SD over the five labelled subsets, [200 test images] in brackets. Differences: 95 % paired bootstrap interval over images; * = at least 1 point, interval above 0, same sign on the test split. The bootstrap does not contain training-seed variability: that is Exp56.

1. **With few labels, 54E beats the plain model even when the plain model picks its best representation** (+4.8 [+4.3] at 5 and 10 % labels, no validation labels). With all labels the advantage is gone.
2. **About 80 % of the gain is texture.** Deformation gains a little (+3.1 held-out, +0.8 test). Shape gains nothing: it is already at 100 %. It would be wrong to say that STEER improves all factors.
3. **Where the gain comes from:** adapters with routing +1.9 [+1.7]; encoder variance removal +2.9 [+2.6] on top; head removal adds nothing (-0.9 [+0.3]).
4. **It exists only at the matching vertex.** At the centroid 54E and P are nearly equal (+0.6 [+1.4]). Going from the centroid to the intended vertex gives +4.4 [+3.0]. The same step gives A1 only +0.5 [+0.8].
5. **The search does not create it**: the intended vertex, chosen without any search, is as good as the best of 96 candidates.
6. **The code changes with the preference.** A classifier trained at the centroid fails at the vertices of 54E; a classifier trained on all preferences works for the encoders, not for the heads.
7. Concatenating the encoders or the heads is 4 to 6 points *worse* than the best single representation with few labels, for every model.

What this does not show: that shape is removed from the unique heads (Exp54: it is not), or that the result holds for other training seeds (Exp56).

| comparison, mean of 5 and 10 % labels | shape | deformation | texture | mean | origin of the difference |
|---|---|---|---|---|---|
| adapters and routing: A1 - P | +0.0 (+0.0, +0.0) [+0.0] | +1.0 (+0.3, +1.8) [-0.2] | +4.7 (+4.0, +5.5) [+5.2] * | +1.9 (+1.6, +2.3) [+1.7] * | shape 0 %, deformation 18 %, texture 82 % |
| encoder variance removal: 54E - A1 | +0.0 (+0.0, +0.0) [+0.0] | +2.0 (+1.3, +2.8) [+0.9] * | +6.5 (+5.8, +7.2) [+6.9] * | +2.9 (+2.5, +3.2) [+2.6] * | shape 0 %, deformation 24 %, texture 76 % |
| encoder instead of head removal: 54E - C1 | +0.0 (+0.0, +0.0) [+0.0] | +3.6 (+2.8, +4.4) [+1.6] * | +5.0 (+4.4, +5.7) [+3.9] * | +2.9 (+2.6, +3.2) [+1.8] * | shape 0 %, deformation 42 %, texture 58 % |
| adding head removal: 54B - 54E | -0.2 (-0.2, -0.1) [-0.1] | -1.7 (-2.3, -1.2) [+1.4] | -0.8 (-1.3, -0.3) [-0.4] | -0.9 (-1.1, -0.6) [+0.3] | shape 6 %, deformation 65 %, texture 30 % |
| 54E: intended vertex - centroid | +0.2 (+0.1, +0.3) [+0.0] | +3.6 (+2.8, +4.4) [+0.6] * | +9.5 (+8.7, +10.3) [+8.4] * | +4.4 (+4.1, +4.8) [+3.0] * | shape 1 %, deformation 27 %, texture 71 % |
| 54E: selected - intended | +0.0 (+0.0, +0.0) [+0.0] | +0.0 (+0.0, +0.0) [+0.0] | -0.7 (-0.9, -0.5) [-0.4] | -0.2 (-0.3, -0.2) [-0.1] | - |
| A1: intended vertex - centroid | +0.0 (+0.0, +0.0) [+0.0] | +0.2 (-0.1, +0.6) [+0.6] | +1.3 (+0.9, +1.8) [+1.7] * | +0.5 (+0.3, +0.7) [+0.8] | shape 0 %, deformation 14 %, texture 86 % |
| 54E - P, both at the centroid | -0.2 (-0.3, -0.1) [+0.0] | -0.5 (-1.5, +0.4) [+0.2] | +2.5 (+1.7, +3.2) [+4.1] * | +0.6 (+0.2, +1.0) [+1.4] | shape -11 %, deformation -31 %, texture 142 % |
| total: 54E - P | +0.0 (+0.0, +0.0) [+0.0] | +3.1 (+2.2, +4.0) [+0.8] * | +11.3 (+10.4, +12.1) [+12.1] * | +4.8 (+4.4, +5.2) [+4.3] * | shape 0 %, deformation 21 %, texture 79 % |
| P: concatenated - best single | -0.0 (-0.1, -0.0) [+0.0] | -11.3 (-12.0, -10.5) [-10.9] | -6.9 (-7.6, -6.2) [-5.1] | -6.1 (-6.4, -5.7) [-5.3] | shape 0 %, deformation 62 %, texture 38 % |
| A1: concatenated - best single | -0.0 (-0.0, +0.0) [+0.0] | -9.7 (-10.3, -9.0) [-7.3] | -7.6 (-8.2, -6.9) [-7.3] | -5.7 (-6.1, -5.4) [-4.9] | shape 0 %, deformation 56 %, texture 44 % |
| C1: concatenated - best single | -0.1 (-0.2, -0.1) [-0.2] | -9.3 (-10.0, -8.7) [-8.2] | -7.1 (-7.9, -6.4) [-8.8] | -5.5 (-5.9, -5.2) [-5.7] | shape 1 %, deformation 56 %, texture 43 % |
| 54E: concatenated - best single | +0.0 (+0.0, +0.0) [+0.0] | -7.9 (-8.6, -7.3) [-6.2] | -7.5 (-8.2, -6.8) [-4.7] | -5.2 (-5.5, -4.8) [-3.6] | shape -0 %, deformation 51 %, texture 49 % |
| concatenated: 54E - P | +0.0 (+0.0, +0.1) [+0.0] | +6.4 (+5.6, +7.2) [+5.5] * | +10.6 (+9.7, +11.5) [+12.6] * | +5.7 (+5.3, +6.1) [+6.0] * | shape 0 %, deformation 38 %, texture 62 % |

Origin of the difference = share of each task in the sum of the three held-out differences.

Reports: `EXP55EXT_STRICT_BUDGET.md`, `EXP55EXT_POOLED_PROBES.md`, `EXP55EXT_SEARCH_FAIRNESS.md`. Code: `run55.py` (stages cvrep, cvrepmore), `pooled55.py`, `ext55.py`. Figure data: `tables_ext/`.
