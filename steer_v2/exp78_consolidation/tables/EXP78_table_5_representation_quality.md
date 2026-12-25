# Table 5: representation quality

Mean of the seeds. Effective rank: exponential of the entropy of the singular values; total variance of the normalised representation (0 = all samples equal). Both at the centroid on test samples; other preferences in the figure.

| Dataset | Score | Labels | Model | Encoders | Four heads | Encoders + heads | Rank, encoders | Rank, heads | Variance, encoders | Variance, heads |
|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | mean of the three factors | 100 % | P (plain) | 78.0 | 78.7 | – | 140 | 285 | 0.72 | 0.99 |
| TriFeature | mean of the three factors | 100 % | A1, centroid | 79.7 | 79.6 | – | 148 | 288 | 0.72 | 0.98 |
| TriFeature | mean of the three factors | 100 % | A1, selected | 80.0 | 80.4 | – |  |  |  |  |
| TriFeature | mean of the three factors | 100 % | 54E, centroid | 78.2 | 78.4 | – | 141 | 248 | 0.68 | 0.96 |
| TriFeature | mean of the three factors | 100 % | 54E, selected | 81.3 | 82.3 | – |  |  |  |  |
| MM-IMDb | weighted F1 | 100 % | P (plain) | 60.4 | 60.4 | 61.3 |  |  |  |  |
| MM-IMDb | weighted F1 | 100 % | A1, centroid | 60.7 | 60.3 | 61.4 | 1109 | 350 | 0.91 | 0.99 |
| MM-IMDb | weighted F1 | 100 % | A1, selected | 61.1 | 61.2 | 60.6 |  |  |  |  |
| MM-IMDb | weighted F1 | 100 % | 54E, centroid | 60.3 | 61.2 | 61.0 | 862 | 324 | 0.48 | 0.98 |
| MM-IMDb | weighted F1 | 100 % | 54E, selected | 60.9 | 61.4 | 61.6 |  |  |  |  |
| MM-IMDb | mean AP | 100 % | P (plain) | 61.0 | 59.0 | 61.3 |  |  |  |  |
| MM-IMDb | mean AP | 100 % | A1, centroid | 61.4 | 59.1 | 61.6 | 1109 | 350 | 0.91 | 0.99 |
| MM-IMDb | mean AP | 100 % | A1, selected | 61.8 | 60.2 | 62.1 |  |  |  |  |
| MM-IMDb | mean AP | 100 % | 54E, centroid | 59.1 | 59.6 | 60.7 | 862 | 324 | 0.48 | 0.98 |
| MM-IMDb | mean AP | 100 % | 54E, selected | 60.5 | 60.0 | 61.2 |  |  |  |  |
| AV-MNIST | digit | 100 % | P (plain) | 69.5 | 71.3 | nan |  |  |  |  |
| AV-MNIST | digit | 100 % | A1, centroid | 70.0 | 71.5 | – | 48 | 119 | 0.86 | 0.74 |
| AV-MNIST | digit | 100 % | A1, selected | 70.3 | 71.4 | – |  |  |  |  |
| TriFeature | mean of the three factors | 5-10 % | P (plain) | 59.5 | 61.6 | – | 140 | 285 | 0.72 | 0.99 |
| TriFeature | mean of the three factors | 5-10 % | A1, centroid | 60.2 | 62.7 | – | 148 | 288 | 0.72 | 0.98 |
| TriFeature | mean of the three factors | 5-10 % | A1, selected | 62.0 | 63.7 | – |  |  |  |  |
| TriFeature | mean of the three factors | 5-10 % | 54E, centroid | 58.2 | 62.8 | – | 141 | 248 | 0.68 | 0.96 |
| TriFeature | mean of the three factors | 5-10 % | 54E, selected | 68.2 | 70.0 | – |  |  |  |  |
| MM-IMDb | mean AP | 5-10 % | P (plain) | 55.4 | 53.9 | 55.6 |  |  |  |  |
| MM-IMDb | mean AP | 5-10 % | A1, centroid | 55.6 | 54.2 | 55.9 | 1109 | 350 | 0.91 | 0.99 |
| MM-IMDb | mean AP | 5-10 % | A1, selected | 56.2 | 55.3 | 56.7 |  |  |  |  |
| MM-IMDb | mean AP | 5-10 % | 54E, centroid | 51.1 | 54.5 | 53.4 | 862 | 324 | 0.48 | 0.98 |
| MM-IMDb | mean AP | 5-10 % | 54E, selected | 54.1 | 55.1 | 54.9 |  |  |  |  |
| AV-MNIST | digit | 5-10 % | P (plain) | 65.5 | 68.2 | nan |  |  |  |  |
| AV-MNIST | digit | 5-10 % | A1, centroid | 65.8 | 68.3 | – | 48 | 119 | 0.86 | 0.74 |
| AV-MNIST | digit | 5-10 % | A1, selected | 66.3 | 68.5 | – |  |  |  |  |
