# Spans and reproducibility of the preference

Four heads, linear probe, mean of three seeds. Span: best and worst preference chosen on two seeds, difference on the third, 95 % interval. Verdict rules of Exp69/78.

| Task | Model | Reproducible span | Rise | Fall | Selected - centroid | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | Rank corr. | Steering | Reproducible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature, shape | A1, 100 % | 0.0 [0.0, 0.0] | -0.0 | -0.0 | -0.0 | U2 | U2 | U2 | U2 | centroid (flat) | 1.00 | no | inconclusive |
| TriFeature, shape | A1-PrefStd, 100 % | 0.0 [0.0, 0.0] | -0.0 | -0.0 | -0.0 | U2 | U2 | U2 | U2 | centroid (flat) | 1.00 | no | inconclusive |
| TriFeature, shape | 54E, 100 % | 5.3 [4.8, 6.0] | -0.0 | -5.4 | -0.0 | 25/50/25 | 25/25/50 | 25/25/50 | 25/50/25 | 50/25/25 | 0.99 | yes | yes |
| TriFeature, shape | 54E-FixedStd, 100 % | 3.8 [3.3, 4.2] | +2.2 | -1.5 | +2.2 | 0/75/25 | 0/25/75 | 0/25/75 | 0/75/25 | 0/75/25 | 0.44 | yes | no |
| TriFeature, shape | 54E-PrefStd, 100 % | 2.8 [2.4, 3.2] | -0.2 | -2.9 | -0.2 | U1 | U1 | 25/25/50 | 25/25/50 | centroid (flat) | 1.00 | yes | inconclusive |
| TriFeature, shape | A1, 5 % | 0.5 [0.4, 0.6] | +0.0 | -0.5 | +0.0 | 50/25/25 | R | 75/0/25 | 75/0/25 | R | 0.99 | yes | yes |
| TriFeature, shape | A1-PrefStd, 5 % | 1.0 [0.9, 1.2] | +0.1 | -1.0 | +0.1 | 50/50/0 | 75/0/25 | 75/0/25 | 75/0/25 | 75/0/25 | 0.97 | yes | yes |
| TriFeature, shape | 54E, 5 % | 13.4 [12.7, 14.2] | +1.7 | -11.8 | +1.7 | R | R | R | R | R | 0.96 | yes | yes |
| TriFeature, shape | 54E-FixedStd, 5 % | 7.6 [7.1, 8.1] | +7.0 | -0.6 | +6.0 | 25/0/75 | 25/0/75 | 0/25/75 | 0/25/75 | 25/0/75 | 0.60 | yes | yes |
| TriFeature, shape | 54E-PrefStd, 5 % | 10.6 [9.9, 11.2] | +1.7 | -8.9 | +1.6 | 25/75/0 | 50/50/0 | R | R | 50/50/0 | 0.98 | yes | yes |
| TriFeature, deformation | A1, 100 % | 1.6 [0.8, 2.3] | -0.5 | -2.1 | -0.8 | U2 | 25/0/75 | 50/50/0 | 50/50/0 | 0/50/50 | 0.03 | yes | no |
| TriFeature, deformation | A1-PrefStd, 100 % | 3.3 [2.6, 4.0] | +0.2 | -3.1 | +0.2 | 0/25/75 | 25/25/50 | U1 | 25/25/50 | centroid (flat) | 0.64 | yes | inconclusive |
| TriFeature, deformation | 54E, 100 % | 41.9 [40.5, 43.3] | +3.4 | -38.5 | +3.4 | 25/75/0 | U1 | 25/50/25 | 25/75/0 | 25/75/0 | 0.91 | yes | yes |
| TriFeature, deformation | 54E-FixedStd, 100 % | 3.8 [2.7, 4.9] | +3.3 | -0.5 | +3.3 | 0/75/25 | R | 25/25/50 | 50/25/25 | centroid (flat) | 0.08 | yes | no |
| TriFeature, deformation | 54E-PrefStd, 100 % | 32.9 [31.6, 34.3] | +3.5 | -29.3 | +3.5 | U1 | 25/75/0 | U1 | U1 | U1 | 0.89 | yes | yes |
| TriFeature, deformation | A1, 5 % | 5.2 [4.8, 5.6] | +0.4 | -4.7 | +0.6 | 0/25/75 | 0/50/50 | 25/0/75 | U1 | centroid (flat) | 0.39 | yes | no |
| TriFeature, deformation | A1-PrefStd, 5 % | 5.0 [4.6, 5.4] | +0.2 | -4.8 | +0.2 | 0/25/75 | 0/75/25 | U2 | 0/25/75 | centroid (flat) | 0.60 | yes | inconclusive |
| TriFeature, deformation | 54E, 5 % | 43.5 [42.5, 44.5] | +5.3 | -38.2 | +5.1 | 0/50/50 | 25/75/0 | 0/75/25 | 25/75/0 | 25/75/0 | 0.93 | yes | yes |
| TriFeature, deformation | 54E-FixedStd, 5 % | -3.8 [-4.2, -3.4] | -1.3 | +2.5 | -1.3 | 25/50/25 | R | 25/50/25 | 50/50/0 | centroid (flat) | 0.16 | no | no |
| TriFeature, deformation | 54E-PrefStd, 5 % | 31.4 [30.4, 32.4] | +6.1 | -25.3 | +5.9 | 0/50/50 | 0/50/50 | 0/75/25 | 0/50/50 | 0/75/25 | 0.97 | yes | yes |
| TriFeature, texture | A1, 100 % | 7.5 [6.6, 8.4] | +2.8 | -4.7 | +3.4 | U2 | 0/50/50 | 0/50/50 | 0/50/50 | centroid (flat) | 0.80 | yes | inconclusive |
| TriFeature, texture | A1-PrefStd, 100 % | 5.7 [4.8, 6.6] | +0.9 | -4.8 | +0.9 | U2 | U2 | 25/0/75 | U2 | U2 | 0.32 | yes | inconclusive |
| TriFeature, texture | 54E, 100 % | 39.0 [37.5, 40.5] | +7.6 | -31.4 | +8.3 | 25/0/75 | U2 | 0/25/75 | 25/0/75 | 25/0/75 | 0.95 | yes | yes |
| TriFeature, texture | 54E-FixedStd, 100 % | 4.4 [3.5, 5.4] | -0.1 | -4.5 | -1.2 | 25/0/75 | 0/50/50 | 0/75/25 | 25/25/50 | centroid (disagreement) | 0.32 | yes | no |
| TriFeature, texture | 54E-PrefStd, 100 % | 37.9 [36.4, 39.3] | +10.2 | -27.6 | +10.2 | U2 | 0/25/75 | U2 | U2 | U2 | 0.95 | yes | yes |
| TriFeature, texture | A1, 5 % | 3.5 [3.1, 3.9] | +2.4 | -1.1 | +2.5 | 0/75/25 | U1 | U1 | U1 | U1 | 0.91 | yes | yes |
| TriFeature, texture | A1-PrefStd, 5 % | 4.6 [4.2, 5.0] | +2.6 | -2.0 | +2.6 | U2 | U2 | U2 | U2 | 0/25/75 | 0.78 | yes | yes |
| TriFeature, texture | 54E, 5 % | 31.9 [31.0, 32.7] | +14.9 | -17.0 | +14.9 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 0.91 | yes | yes |
| TriFeature, texture | 54E-FixedStd, 5 % | 1.0 [0.6, 1.4] | +0.4 | -0.6 | +0.2 | 0/25/75 | U2 | centroid | centroid | centroid | 0.24 | inconclusive | no |
| TriFeature, texture | 54E-PrefStd, 5 % | 28.0 [27.2, 28.8] | +18.5 | -9.5 | +18.5 | U2 | U2 | U2 | U2 | U2 | 0.95 | yes | yes |
| MM-IMDb, weighted F1 | A1, 100 % | 1.5 [1.3, 1.8] | +0.9 | -0.7 | +0.9 | U2 | 0/25/75 | U2 | U2 | U2 | 0.75 | yes | yes |
| MM-IMDb, weighted F1 | A1-PrefStd, 100 % | 0.3 [0.1, 0.5] | +0.0 | -0.3 | -0.1 | 25/0/75 | 50/25/25 | 25/0/75 | 50/25/25 | 0/25/75 | 0.19 | inconclusive | no |
| MM-IMDb, weighted F1 | 54E, 100 % | 2.6 [2.3, 2.9] | +0.2 | -2.4 | +0.2 | 50/0/50 | 25/0/75 | 50/0/50 | 50/0/50 | 50/0/50 | 0.92 | yes | yes |
| MM-IMDb, weighted F1 | 54E-FixedStd, 100 % | 0.8 [0.5, 1.0] | +0.2 | -0.6 | +0.2 | 50/25/25 | 25/25/50 | 50/0/50 | 50/25/25 | centroid (disagreement) | 0.34 | yes | inconclusive |
| MM-IMDb, weighted F1 | 54E-PrefStd, 100 % | 0.8 [0.6, 1.1] | +0.0 | -0.8 | +0.0 | 0/25/75 | 75/25/0 | centroid | centroid | centroid | 0.09 | yes | no |
| MM-IMDb, macro F1 | A1, 100 % | 2.0 [1.6, 2.5] | +1.0 | -1.0 | +1.0 | 0/25/75 | 0/25/75 | U2 | U2 | U2 | 0.76 | yes | yes |
| MM-IMDb, macro F1 | A1-PrefStd, 100 % | -0.0 [-0.4, 0.3] | -0.0 | +0.0 | -0.0 | 25/50/25 | U2 | 25/0/75 | 25/25/50 | 25/0/75 | -0.11 | no | no |
| MM-IMDb, macro F1 | 54E, 100 % | 2.9 [2.3, 3.4] | +0.3 | -2.6 | +0.3 | 25/0/75 | 25/0/75 | 0/25/75 | 25/0/75 | 25/0/75 | 0.85 | yes | yes |
| MM-IMDb, macro F1 | 54E-FixedStd, 100 % | -0.3 [-0.7, 0.2] | -0.4 | -0.1 | -0.4 | 75/25/0 | 25/25/50 | 50/0/50 | 25/50/25 | 25/50/25 | 0.14 | no | no |
| MM-IMDb, macro F1 | 54E-PrefStd, 100 % | -0.2 [-0.6, 0.2] | +0.1 | +0.2 | +0.2 | 50/0/50 | centroid | 75/0/25 | 50/50/0 | 50/50/0 | -0.25 | no | no |
| MM-IMDb, mean AP | A1, 100 % | 1.9 [1.5, 2.4] | +1.0 | -0.8 | +1.0 | U2 | 0/25/75 | 25/0/75 | 25/0/75 | centroid (disagreement) | 0.94 | yes | yes |
| MM-IMDb, mean AP | A1-PrefStd, 100 % | 0.4 [0.3, 0.6] | +0.0 | -0.4 | +0.0 | 50/0/50 | U1 | 25/25/50 | 25/25/50 | 25/25/50 | 0.05 | yes | no |
| MM-IMDb, mean AP | 54E, 100 % | 3.3 [2.9, 3.7] | +0.3 | -3.0 | +0.4 | U2 | 25/0/75 | 25/25/50 | 25/25/50 | 25/25/50 | 0.93 | yes | yes |
| MM-IMDb, mean AP | 54E-FixedStd, 100 % | 0.6 [0.3, 1.0] | -0.0 | -0.6 | -0.0 | centroid | centroid | 25/50/25 | centroid | centroid | 0.80 | inconclusive | yes |
| MM-IMDb, mean AP | 54E-PrefStd, 100 % | 1.6 [1.2, 1.9] | -0.2 | -1.7 | -0.2 | 50/0/50 | 0/75/25 | 25/50/25 | centroid | centroid | 0.01 | yes | no |
| MM-IMDb, mean AP | A1, 5 % | 2.1 [1.4, 2.8] | +1.2 | -0.8 | +1.2 | 25/0/75 | 0/25/75 | 25/0/75 | U2 | 25/0/75 | 0.98 | yes | yes |
| MM-IMDb, mean AP | A1-PrefStd, 5 % | 0.3 [0.1, 0.5] | -0.0 | -0.3 | -0.0 | 75/0/25 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | 0.82 | yes | yes |
| MM-IMDb, mean AP | 54E, 5 % | 4.1 [3.4, 4.9] | +0.7 | -3.4 | +0.7 | 25/25/50 | 25/25/50 | 50/0/50 | 25/25/50 | 25/25/50 | 0.96 | yes | yes |
| MM-IMDb, mean AP | 54E-FixedStd, 5 % | 0.5 [0.3, 0.8] | -0.3 | -0.8 | -0.3 | centroid | centroid | R | 50/0/50 | centroid | 0.52 | inconclusive | yes |
| MM-IMDb, mean AP | 54E-PrefStd, 5 % | 2.8 [1.8, 3.7] | +0.0 | -2.8 | +0.0 | 75/0/25 | 25/50/25 | 75/0/25 | 75/0/25 | 75/0/25 | 0.79 | yes | yes |
| AV-MNIST, digit | A1, 100 % | 0.3 [-0.0, 0.5] | -0.1 | -0.3 | -0.1 | 75/0/25 | 75/25/0 | 50/0/50 | 75/0/25 | 75/25/0 | 0.64 | inconclusive | yes |
| AV-MNIST, digit | A1-PrefStd, 100 % | 0.0 [-0.3, 0.3] | -0.1 | -0.1 | -0.1 | 50/50/0 | R | 75/0/25 | R | 75/25/0 | 0.50 | inconclusive | no |
| AV-MNIST, digit | 54E, 100 % | 2.0 [1.5, 2.4] | +0.0 | -2.0 | -0.1 | centroid | 25/25/50 | 75/25/0 | centroid | centroid | 0.67 | yes | yes |
| AV-MNIST, digit | 54E-FixedStd, 100 % | 1.2 [0.8, 1.6] | +0.3 | -0.9 | -0.1 | R | R | 50/0/50 | R | R | 0.60 | yes | yes |
| AV-MNIST, digit | 54E-PrefStd, 100 % | 2.1 [1.6, 2.5] | +0.3 | -1.8 | +0.3 | centroid | 50/25/25 | 50/25/25 | 50/25/25 | 50/25/25 | 0.90 | yes | yes |
| AV-MNIST, digit | A1, 5 % | 0.3 [0.1, 0.4] | -0.0 | -0.3 | +0.0 | 50/0/50 | 25/0/75 | R | 50/0/50 | centroid (disagreement) | 0.50 | yes | no |
| AV-MNIST, digit | A1-PrefStd, 5 % | 0.7 [0.4, 0.9] | +0.2 | -0.5 | +0.2 | R | 50/25/25 | R | R | R | 0.68 | yes | yes |
| AV-MNIST, digit | 54E, 5 % | 3.5 [3.1, 4.0] | +0.1 | -3.4 | +0.4 | 50/50/0 | R | 50/50/0 | 75/25/0 | 75/25/0 | 0.88 | yes | yes |
| AV-MNIST, digit | 54E-FixedStd, 5 % | 3.5 [3.1, 3.9] | +1.0 | -2.6 | +1.0 | R | R | R | R | R | 0.95 | yes | yes |
| AV-MNIST, digit | 54E-PrefStd, 5 % | 4.5 [4.1, 4.9] | +0.7 | -3.8 | +0.7 | 75/25/0 | 75/25/0 | 50/0/50 | 75/0/25 | R | 0.91 | yes | yes |
