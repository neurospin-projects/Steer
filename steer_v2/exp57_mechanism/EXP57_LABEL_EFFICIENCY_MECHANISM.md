# EXP57: does the geometry explain the label efficiency?

Trifeature V2, seed 42. Strict budget: the classifier is chosen by 5-fold cross-validation inside the labelled images. Mean of 5 and 10 % labels, held-out [test]; intervals: paired bootstrap over images. A1 and 54E at the vertex of the factor, P at the centroid.

## The prespecified test: whitening

| encoder, factor | representation | P (centroid) | A1 | 54E | 54E - A1 | 54E - P | 54E - A1, both at the centroid |
|---|---|---|---|---|---|---|---|
| h1, deformation | original | 51.6 [53.3] | 53.2 [55.3] | 55.4 [55.8] | +2.2 (+1.4, +2.9) [+0.4] | +3.8 (+3.0, +4.5) [+2.4] | +1.7 (+1.0, +2.4) [+0.7] |
| h1, deformation | standardised | 51.2 [53.7] | 53.2 [55.0] | 55.0 [55.8] | +1.8 (+1.0, +2.5) [+0.8] | +3.8 (+3.0, +4.6) [+2.1] | +1.1 (+0.4, +1.8) [-0.1] |
| h1, deformation | whitened | 46.6 [49.9] | 47.3 [50.0] | 47.3 [47.3] | -0.1 (-0.7, +0.6) [-2.8] | +0.6 (-0.1, +1.4) [-2.6] | +0.1 (-0.6, +0.8) [-2.1] |
| h2, texture | original | 51.3 [50.0] | 56.0 [53.6] | 63.2 [61.8] | +7.2 (+6.5, +7.9) [+8.2] | +11.9 (+11.1, +12.8) [+11.8] | -1.2 (-2.0, -0.5) [+1.7] |
| h2, texture | standardised | 50.7 [49.0] | 55.4 [53.3] | 62.3 [61.1] | +6.9 (+6.1, +7.6) [+7.8] | +11.6 (+10.6, +12.4) [+12.0] | -1.3 (-2.0, -0.6) [+0.3] |
| h2, texture | whitened | 48.7 [47.0] | 50.5 [49.5] | 57.7 [56.5] | +7.2 (+6.5, +7.9) [+7.1] | +9.0 (+8.2, +9.9) [+9.6] | +2.0 (+1.3, +2.7) [+3.2] |

| prespecified condition | deformation (h1) | texture (h2) |
|---|---|---|
| 1. larger share of variance for the requested factor | yes (19 to 25 %) | yes (34 to 65 %) |
| 2. readable from fewer components | yes, small | yes, small |
| 3. advantage over A1 less than half after whitening | **yes** (+2.2 to -0.1) | **no** (+7.2 to +7.2) |
| against: same advantage with all labels | no (about +2 or less) | no (0) |
| against: as large at the centroid as at the vertex | **mostly yes** (+1.7 of +2.2) | no (-1.2) |

## After the result (post hoc): was the whitening too weak?

The prespecified whitening has a ridge of 0.1 times the mean variance, so it equalises only partly: in h2 shape still holds 10 % of the variance in 54E against 24 % in A1. With weaker ridges:

| encoder, factor | ridge | P: accuracy; variance between classes, shape / requested | A1: accuracy; variance between classes, shape / requested | 54E: accuracy; variance between classes, shape / requested | 54E - A1 |
|---|---|---|---|---|---|
| h1, deformation | 0.1 | 46.8 [50.0]; 12.1 / 3.9 % | 47.5 [50.2]; 10.9 / 3.8 % | 47.4 [47.7]; 6.8 / 4.2 % | -0.1 [-2.5] |
| h1, deformation | 0.01 | 41.5 [43.4]; 6.6 / 2.3 % | 41.8 [43.8]; 6.2 / 2.3 % | 41.7 [42.6]; 4.8 / 2.4 % | -0.1 [-1.1] |
| h1, deformation | 0.001 | 37.1 [37.8]; 4.8 / 1.7 % | 37.9 [39.2]; 4.6 / 1.7 % | 37.3 [37.5]; 3.7 / 1.7 % | -0.6 [-1.7] |
| h1, deformation | 1e-05 | 35.8 [36.8]; 4.4 / 1.6 % | 36.5 [38.0]; 4.2 / 1.6 % | 35.7 [36.2]; 3.4 / 1.6 % | -0.8 [-1.7] |
| h2, texture | 0.1 | 48.9 [47.4]; 27.3 / 7.0 % | 50.6 [49.6]; 23.9 / 6.8 % | 57.7 [56.5]; 10.2 / 10.5 % | +7.1 [+6.9] |
| h2, texture | 0.01 | 44.7 [44.0]; 14.7 / 3.8 % | 46.9 [44.7]; 13.4 / 3.7 % | 53.0 [51.8]; 9.5 / 5.1 % | +6.1 [+7.1] |
| h2, texture | 0.001 | 38.7 [37.6]; 7.9 / 2.2 % | 40.6 [39.1]; 7.5 / 2.2 % | 46.2 [44.7]; 6.1 / 2.7 % | +5.6 [+5.6] |
| h2, texture | 1e-05 | 33.0 [33.4]; 5.7 / 1.7 % | 35.9 [33.8]; 5.6 / 1.7 % | 38.3 [37.6]; 4.2 / 1.8 % | +2.4 [+3.8] |

The texture advantage shrinks slowly and reaches about a third (+2.4 [+3.8]) only when the whitening is almost complete. At that point every model has lost 15 to 25 points, because noise directions are amplified as well. This does not overturn the prespecified answer.

## Reading

- **Deformation, supported:** the small advantage is a matter of variance scaling, and most of it is not due to the preference.
- **Texture, observed:** the advantage needs the preference, disappears with all labels, and survives whitening.
- **Texture, hypothesis:** shape is pushed so low that even a regularised whitening does not bring it back, so a classifier with few labels is not distracted by it. The post hoc table is compatible with this but does not prove it; an alternative is that 54E learned better texture directions.

Figure: `figures/fig3_label_efficiency_by_transform`.
