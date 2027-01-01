# Strength of the penalty and training time

gamma for seeds 42, 43, 44; its rule is the same for all models, its value depends on the gradients. Minutes of one training on one H100, mean of the seeds. On TriFeature, 54E models also need the first 30 epochs of their A1 run, not counted.

| Dataset | Model | Last gamma, encoder 1 | Last gamma, encoder 2 | Minutes |
|---|---|---|---|---|
| TriFeature | A1 | – | – | 48 |
| TriFeature | A1-delayed | – | – | 45 |
| TriFeature | 54E | 37.7, 34.7, 30.9 | 7.4, 6.1, 9.5 | 68 |
| TriFeature | 54E-delayed | 34.5, 37.4, 29.8 | 8.5, 8.5, 8.3 | 64 |
| MM-IMDb | A1 | – | – | 63 |
| MM-IMDb | A1-delayed | – | – | 60 |
| MM-IMDb | 54E | 9.4, 7.1, 7.6 | 2.8, 1.7, 1.7 | 74 |
| MM-IMDb | 54E-delayed | 14.2, 10.5, 13.3 | 2.0, 1.0, 1.3 | 70 |
