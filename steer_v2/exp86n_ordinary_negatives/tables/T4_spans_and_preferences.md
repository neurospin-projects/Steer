# Spans and reproducibility

Four heads, linear probe, mean of three seeds. Span: best minus worst preference chosen on validation scores of two seeds, scored on the third. Rank correlation of the 16 preferences between seeds. Weights of R / U1 / U2 in per cent.

| Task and labels | Model | Span | Rank corr. | Best, 42 | Best, 43 | Best, 44 | V1 | Regional |
|---|---|---|---|---|---|---|---|---|
| TriFeature, shape, 100 % | A1-standard | 0.0 | 1.00 | U2 | U2 | U2 | U2 | centroid |
| TriFeature, shape, 100 % | A1 | 0.0 | 1.00 | U2 | U2 | U2 | U2 | centroid |
| TriFeature, shape, 100 % | 54E-standard | -0.2 | 0.94 | U1 | U2 | U2 | 25/25/50 | centroid |
| TriFeature, shape, 100 % | 54E | 5.3 | 0.99 | 25/50/25 | 25/25/50 | 25/25/50 | 25/50/25 | 50/25/25 |
| TriFeature, shape, 5 % | A1-standard | 0.0 | 0.91 | 50/0/50 | R | 25/0/75 | R | R |
| TriFeature, shape, 5 % | A1 | 0.5 | 0.99 | 50/25/25 | R | 75/0/25 | 75/0/25 | R |
| TriFeature, shape, 5 % | 54E-standard | 3.4 | 0.95 | R | 50/0/50 | 50/50/0 | R | R |
| TriFeature, shape, 5 % | 54E | 13.4 | 0.96 | R | R | R | R | R |
| TriFeature, deformation, 100 % | A1-standard | 1.9 | -0.02 | U2 | 0/50/50 | 50/25/25 | 0/50/50 | centroid |
| TriFeature, deformation, 100 % | A1 | 1.6 | 0.03 | U2 | 25/0/75 | 50/50/0 | 50/50/0 | 0/50/50 |
| TriFeature, deformation, 100 % | 54E-standard | 40.0 | 0.89 | U1 | 0/25/75 | U1 | U1 | U1 |
| TriFeature, deformation, 100 % | 54E | 41.9 | 0.91 | 25/75/0 | U1 | 25/50/25 | 25/75/0 | 25/75/0 |
| TriFeature, deformation, 5 % | A1-standard | 5.0 | 0.68 | U2 | U1 | 0/25/75 | 0/25/75 | centroid |
| TriFeature, deformation, 5 % | A1 | 5.2 | 0.39 | 0/25/75 | 0/50/50 | 25/0/75 | U1 | centroid |
| TriFeature, deformation, 5 % | 54E-standard | 44.6 | 0.98 | 25/75/0 | 25/75/0 | 25/75/0 | 25/75/0 | 25/75/0 |
| TriFeature, deformation, 5 % | 54E | 43.5 | 0.93 | 0/50/50 | 25/75/0 | 0/75/25 | 25/75/0 | 25/75/0 |
| TriFeature, texture, 100 % | A1-standard | 5.7 | 0.73 | 0/50/50 | 0/50/50 | 0/25/75 | 0/50/50 | 0/50/50 |
| TriFeature, texture, 100 % | A1 | 7.5 | 0.80 | U2 | 0/50/50 | 0/50/50 | 0/50/50 | centroid |
| TriFeature, texture, 100 % | 54E-standard | 42.6 | 0.96 | U2 | 25/0/75 | U2 | U2 | U2 |
| TriFeature, texture, 100 % | 54E | 39.0 | 0.95 | 25/0/75 | U2 | 0/25/75 | 25/0/75 | 25/0/75 |
| TriFeature, texture, 5 % | A1-standard | 2.5 | 0.65 | 0/25/75 | 0/75/25 | U2 | U2 | 0/50/50 |
| TriFeature, texture, 5 % | A1 | 3.5 | 0.91 | 0/75/25 | U1 | U1 | U1 | U1 |
| TriFeature, texture, 5 % | 54E-standard | 31.1 | 0.94 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 |
| TriFeature, texture, 5 % | 54E | 31.9 | 0.91 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 |
| MM-IMDb, weighted F1, 100 % | A1-standard | 1.5 | 0.68 | U2 | 0/25/75 | 25/0/75 | 25/0/75 | 25/0/75 |
| MM-IMDb, weighted F1, 100 % | A1 | 1.5 | 0.75 | U2 | 0/25/75 | U2 | U2 | U2 |
| MM-IMDb, weighted F1, 100 % | 54E-standard | 2.0 | 0.83 | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 |
| MM-IMDb, weighted F1, 100 % | 54E | 2.6 | 0.92 | 50/0/50 | 25/0/75 | 50/0/50 | 50/0/50 | 50/0/50 |
| MM-IMDb, macro F1, 100 % | A1-standard | 1.7 | 0.52 | 25/50/25 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 |
| MM-IMDb, macro F1, 100 % | A1 | 2.0 | 0.76 | 0/25/75 | 0/25/75 | U2 | U2 | U2 |
| MM-IMDb, macro F1, 100 % | 54E-standard | 2.5 | 0.85 | U2 | 0/50/50 | 0/25/75 | 25/0/75 | 0/25/75 |
| MM-IMDb, macro F1, 100 % | 54E | 2.9 | 0.85 | 25/0/75 | 25/0/75 | 0/25/75 | 25/0/75 | 25/0/75 |
| MM-IMDb, mean AP, 100 % | A1-standard | 1.6 | 0.91 | 25/25/50 | 0/25/75 | U2 | 0/25/75 | 0/25/75 |
| MM-IMDb, mean AP, 100 % | A1 | 1.9 | 0.94 | U2 | 0/25/75 | 25/0/75 | 25/0/75 | centroid |
| MM-IMDb, mean AP, 100 % | 54E-standard | 2.4 | 0.92 | U2 | 0/25/75 | 0/25/75 | 25/25/50 | 25/25/50 |
| MM-IMDb, mean AP, 100 % | 54E | 3.3 | 0.93 | U2 | 25/0/75 | 25/25/50 | 25/25/50 | 25/25/50 |
| MM-IMDb, mean AP, 5 % | A1-standard | 1.8 | 0.98 | U2 | 0/25/75 | 25/0/75 | 25/0/75 | 25/0/75 |
| MM-IMDb, mean AP, 5 % | A1 | 2.1 | 0.98 | 25/0/75 | 0/25/75 | 25/0/75 | U2 | 25/0/75 |
| MM-IMDb, mean AP, 5 % | 54E-standard | 3.1 | 0.99 | 25/25/50 | 25/25/50 | 25/25/50 | 25/25/50 | 25/25/50 |
| MM-IMDb, mean AP, 5 % | 54E | 4.1 | 0.96 | 25/25/50 | 25/25/50 | 50/0/50 | 25/25/50 | 25/25/50 |
| AV-MNIST, digit, 100 % | A1-standard | 0.1 | 0.29 | 75/0/25 | 25/75/0 | R | 50/0/50 | 75/25/0 |
| AV-MNIST, digit, 100 % | A1 | 0.3 | 0.64 | 75/0/25 | 75/25/0 | 50/0/50 | 75/0/25 | 75/25/0 |
| AV-MNIST, digit, 100 % | 54E-standard | 2.0 | 0.73 | centroid | 25/50/25 | 25/50/25 | 25/50/25 | 25/50/25 |
| AV-MNIST, digit, 100 % | 54E | 2.0 | 0.67 | centroid | 25/25/50 | 75/25/0 | centroid | centroid |
| AV-MNIST, digit, 5 % | A1-standard | 0.5 | 0.48 | 50/0/50 | 50/50/0 | 75/0/25 | 75/0/25 | centroid |
| AV-MNIST, digit, 5 % | A1 | 0.3 | 0.50 | 50/0/50 | 25/0/75 | R | 50/0/50 | centroid |
| AV-MNIST, digit, 5 % | 54E-standard | 2.7 | 0.88 | 50/25/25 | 50/50/0 | 50/50/0 | 75/25/0 | 75/25/0 |
| AV-MNIST, digit, 5 % | 54E | 3.5 | 0.88 | 50/50/0 | R | 50/50/0 | 75/25/0 | 75/25/0 |
