# Strength of the penalty and training time

gamma for seeds 42, 43, 44; its rule is the same for all models, its value depends on the gradients. Minutes of one training on one H100, mean of the seeds. On TriFeature, 54E models also need the first 30 epochs of their A1 run, not counted.

| Dataset | Model | Last gamma, encoder 1 | Last gamma, encoder 2 | Minutes |
|---|---|---|---|---|
| TriFeature | A1-standard | – | – | 49 |
| TriFeature | A1 | – | – | 48 |
| TriFeature | 54E-standard | 36.1, 29.8, 31.9 | 4.6, 4.7, 6.5 | 69 |
| TriFeature | 54E | 37.7, 34.7, 30.9 | 7.4, 6.1, 9.5 | 68 |
| MM-IMDb | A1-standard | – | – | 61 |
| MM-IMDb | A1 | – | – | 63 |
| MM-IMDb | 54E-standard | 11.2, 5.8, 6.2 | 2.8, 1.5, 1.8 | 72 |
| MM-IMDb | 54E | 9.4, 7.1, 7.6 | 2.8, 1.7, 1.7 | 74 |
| AV-MNIST | A1-standard | – | – | 84 |
| AV-MNIST | A1 | – | – | 84 |
| AV-MNIST | 54E-standard | 3.3, 3.3, 4.1 | 2.0, 2.3, 2.1 | 115 |
| AV-MNIST | 54E | 3.8, 4.0, 3.6 | 2.2, 4.9, 2.5 | 116 |
