# Table 5: representation quality

Mean of the seeds. Effective rank: exponential of the entropy of the singular values; total variance of the normalised representation (0 = all samples equal). Both at the centroid on test samples; other preferences in the figure.

| Dataset | Score | Labels | Model | Encoders | Four heads | Encoders + heads | Rank, encoders | Rank, heads | Variance, encoders | Variance, heads |
|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | mean of the three factors | 100 % | P (plain) | 78.0 | 78.7 | 80.5 | 140 | 285 | 0.72 | 0.99 |
| TriFeature | mean of the three factors | 100 % | A1, centroid | 79.7 | 79.6 | 81.9 | 148 | 288 | 0.72 | 0.98 |
| TriFeature | mean of the three factors | 100 % | A1, selected | 80.0 | 80.4 | 81.6 |  |  |  |  |
| TriFeature | mean of the three factors | 100 % | 54E, centroid | 78.2 | 78.4 | 79.9 | 141 | 248 | 0.68 | 0.96 |
| TriFeature | mean of the three factors | 100 % | 54E, selected | 81.3 | 82.3 | 83.3 |  |  |  |  |
| TriFeature | mean of the three factors | 100 % | Exp70, centroid | 71.8 | 69.9 | 72.4 | 84 | 175 | 0.02 | 0.83 |
| TriFeature | mean of the three factors | 100 % | Exp70, selected | 78.1 | 80.7 | 80.5 |  |  |  |  |
| TriFeature | mean of the three factors | 100 % | Exp71, centroid | 79.1 | 76.3 | 79.8 | 118 | 203 | 0.43 | 0.92 |
| TriFeature | mean of the three factors | 100 % | Exp71, selected | 79.3 | 77.3 | 81.1 |  |  |  |  |
| MM-IMDb | weighted F1 | 100 % | P (plain) | 60.4 | 60.4 | 61.3 |  |  |  |  |
| MM-IMDb | weighted F1 | 100 % | A1, centroid | 60.7 | 60.3 | 61.4 | 1109 | 350 | 0.91 | 0.99 |
| MM-IMDb | weighted F1 | 100 % | A1, selected | 61.1 | 61.2 | 60.6 |  |  |  |  |
| MM-IMDb | weighted F1 | 100 % | 54E, centroid | 60.3 | 61.2 | 61.0 | 862 | 324 | 0.48 | 0.98 |
| MM-IMDb | weighted F1 | 100 % | 54E, selected | 60.9 | 61.4 | 61.6 |  |  |  |  |
| MM-IMDb | weighted F1 | 100 % | Exp70, centroid | 57.5 | 60.4 | 60.9 | 621 | 261 | 0.44 | 0.68 |
| MM-IMDb | weighted F1 | 100 % | Exp70, selected | 60.0 | 61.0 | 61.1 |  |  |  |  |
| MM-IMDb | weighted F1 | 100 % | Exp71, centroid | 61.1 | 60.0 | 61.2 | 771 | 307 | 0.25 | 0.85 |
| MM-IMDb | weighted F1 | 100 % | Exp71, selected | 61.5 | 60.7 | 61.3 |  |  |  |  |
| MM-IMDb | mean AP | 100 % | P (plain) | 61.0 | 59.0 | 61.3 |  |  |  |  |
| MM-IMDb | mean AP | 100 % | A1, centroid | 61.4 | 59.1 | 61.6 | 1109 | 350 | 0.91 | 0.99 |
| MM-IMDb | mean AP | 100 % | A1, selected | 61.8 | 60.2 | 62.1 |  |  |  |  |
| MM-IMDb | mean AP | 100 % | 54E, centroid | 59.1 | 59.6 | 60.7 | 862 | 324 | 0.48 | 0.98 |
| MM-IMDb | mean AP | 100 % | 54E, selected | 60.5 | 60.0 | 61.2 |  |  |  |  |
| MM-IMDb | mean AP | 100 % | Exp70, centroid | 59.7 | 58.4 | 60.1 | 621 | 261 | 0.44 | 0.68 |
| MM-IMDb | mean AP | 100 % | Exp70, selected | 60.0 | 59.3 | 60.7 |  |  |  |  |
| MM-IMDb | mean AP | 100 % | Exp71, centroid | 60.9 | 58.5 | 61.1 | 771 | 307 | 0.25 | 0.85 |
| MM-IMDb | mean AP | 100 % | Exp71, selected | 61.0 | 59.3 | 61.3 |  |  |  |  |
| AV-MNIST | digit | 100 % | P (plain) | 69.5 | 71.3 | 71.4 |  |  |  |  |
| AV-MNIST | digit | 100 % | A1, centroid | 70.0 | 71.5 | 71.8 | 48 | 119 | 0.86 | 0.74 |
| AV-MNIST | digit | 100 % | A1, selected | 70.3 | 71.4 | 71.7 |  |  |  |  |
| AV-MNIST | digit | 100 % | 54E, centroid | 70.0 | 71.5 | 71.8 | 39 | 100 | 0.01 | 0.65 |
| AV-MNIST | digit | 100 % | 54E, selected | 70.0 | 71.4 | 71.8 |  |  |  |  |
| TriFeature | mean of the three factors | 5-10 % | P (plain) | 59.5 | 61.6 | 65.2 | 140 | 285 | 0.72 | 0.99 |
| TriFeature | mean of the three factors | 5-10 % | A1, centroid | 60.2 | 62.7 | 66.2 | 148 | 288 | 0.72 | 0.98 |
| TriFeature | mean of the three factors | 5-10 % | A1, selected | 62.0 | 63.7 | 67.0 |  |  |  |  |
| TriFeature | mean of the three factors | 5-10 % | 54E, centroid | 58.2 | 62.8 | 64.7 | 141 | 248 | 0.68 | 0.96 |
| TriFeature | mean of the three factors | 5-10 % | 54E, selected | 68.2 | 70.0 | 71.4 |  |  |  |  |
| TriFeature | mean of the three factors | 5-10 % | Exp70, centroid | 53.6 | 53.4 | 54.9 | 84 | 175 | 0.02 | 0.83 |
| TriFeature | mean of the three factors | 5-10 % | Exp70, selected | 64.2 | 68.4 | 69.1 |  |  |  |  |
| TriFeature | mean of the three factors | 5-10 % | Exp71, centroid | 59.4 | 60.3 | 64.5 | 118 | 203 | 0.43 | 0.92 |
| TriFeature | mean of the three factors | 5-10 % | Exp71, selected | 60.9 | 62.1 | 66.0 |  |  |  |  |
| MM-IMDb | mean AP | 5-10 % | P (plain) | 55.4 | 53.9 | 55.6 |  |  |  |  |
| MM-IMDb | mean AP | 5-10 % | A1, centroid | 55.6 | 54.2 | 55.9 | 1109 | 350 | 0.91 | 0.99 |
| MM-IMDb | mean AP | 5-10 % | A1, selected | 56.2 | 55.3 | 56.7 |  |  |  |  |
| MM-IMDb | mean AP | 5-10 % | 54E, centroid | 51.1 | 54.5 | 53.4 | 862 | 324 | 0.48 | 0.98 |
| MM-IMDb | mean AP | 5-10 % | 54E, selected | 54.1 | 55.1 | 54.9 |  |  |  |  |
| MM-IMDb | mean AP | 5-10 % | Exp70, centroid | 53.7 | 53.1 | 54.1 | 621 | 261 | 0.44 | 0.68 |
| MM-IMDb | mean AP | 5-10 % | Exp70, selected | 54.5 | 54.0 | 54.9 |  |  |  |  |
| MM-IMDb | mean AP | 5-10 % | Exp71, centroid | 53.9 | 52.5 | 55.2 | 771 | 307 | 0.25 | 0.85 |
| MM-IMDb | mean AP | 5-10 % | Exp71, selected | 54.0 | 53.3 | 55.5 |  |  |  |  |
| AV-MNIST | digit | 5-10 % | P (plain) | 65.5 | 68.2 | 68.1 |  |  |  |  |
| AV-MNIST | digit | 5-10 % | A1, centroid | 65.8 | 68.3 | 68.2 | 48 | 119 | 0.86 | 0.74 |
| AV-MNIST | digit | 5-10 % | A1, selected | 66.3 | 68.5 | 68.3 |  |  |  |  |
| AV-MNIST | digit | 5-10 % | 54E, centroid | 66.0 | 68.0 | 68.0 | 39 | 100 | 0.01 | 0.65 |
| AV-MNIST | digit | 5-10 % | 54E, selected | 67.5 | 68.3 | 68.4 |  |  |  |  |
