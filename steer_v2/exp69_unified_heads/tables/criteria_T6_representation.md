# Exp69: four heads or encoder outputs

Mean over tasks. Arrow: centroid → preference chosen per task on the two other seeds. The four heads are the representation fixed in advance; the encoder columns are the ablation and are not used for any verdict.

| Dataset | Labels | P, heads | A1, heads | 54E, heads | P, encoders | A1, encoders | 54E, encoders | Strongest baseline |
|---|---|---|---|---|---|---|---|---|
| TriFeature | 5-10 % | 61.6 | 62.7 → 63.7 | 62.8 → 70.0 | 59.5 | 60.2 → 62.0 | 58.2 → 68.2 | P 61.6 |
| TriFeature | 100 % | 78.7 | 79.6 → 80.4 | 78.4 → 82.3 | 78.0 | 79.7 → 80.0 | 78.2 → 81.3 | P 78.7 |
| MM-IMDb | 5-10 % | 53.9 | 54.2 → 55.4 | 54.5 → 55.1 | 55.4 | 55.6 → 56.2 | 51.1 → 54.4 | CLIP-style 55.6 |
| MM-IMDb | 100 % | 59.0 | 59.1 → 59.9 | 59.6 → 59.6 | 61.0 | 61.4 → 61.7 | 59.1 → 60.2 | SimCLR 61.4 |
| MOSEI non-neutral sentiment, own pipeline | 5-10 % | 72.1 | 72.3 → 72.2 | 72.6 → 72.3 | 74.1 | 73.7 → 73.7 | 71.1 → 70.0 | input features 74.8 |
| MOSEI non-neutral sentiment, own pipeline | 100 % | 76.9 | 76.7 → 77.1 | 76.7 → 77.1 | 77.4 | 77.4 → 77.5 | 75.6 → 76.7 | input features 79.0 |
| MOSEI non-neutral sentiment, FactorCL pipeline | 5-10 % | 68.3 | 67.7 → 67.4 | 66.6 → 67.8 | 70.8 | 70.4 → 70.6 | 68.5 → 68.2 | input features 74.8 |
| MOSEI non-neutral sentiment, FactorCL pipeline | 100 % | 72.3 | 72.0 → 71.7 | 70.4 → 70.0 | 72.7 | 72.0 → 71.2 | 70.5 → 70.0 | input features 79.1 |
| MOSEI non-neutral sentiment, CoMM pipeline | 5-10 % | 71.9 | 72.0 → 72.2 | 72.0 → 72.5 | 73.8 | 73.9 → 74.3 | 73.3 → 74.2 | input features 74.8 |
| MOSEI non-neutral sentiment, CoMM pipeline | 100 % | 74.9 | 76.1 → 76.2 | 76.2 → 76.2 | 76.1 | 76.4 → 76.5 | 76.2 → 76.0 | input features 79.1 |
| MOSEI multitask, own pipeline | 5-10 % | 60.2 | 60.4 → 60.4 | 60.6 → 60.1 | 62.4 | 62.2 → 62.3 | 60.7 → 60.0 | P 62.4 |
| MOSEI multitask, own pipeline | 100 % | 65.6 | 65.6 → 66.0 | 65.6 → 66.0 | 66.6 | 66.4 → 66.4 | 65.3 → 65.8 | SimCLR 66.9 |
| MOSEI multitask, FactorCL pipeline | 5-10 % | 59.0 | 58.9 → 59.3 | 58.7 → 59.8 | 61.4 | 61.7 → 61.9 | 60.7 → 61.0 | P 61.4 |
| MOSEI multitask, FactorCL pipeline | 100 % | 64.3 | 64.6 → 64.6 | 63.9 → 63.7 | 64.6 | 64.8 → 65.2 | 64.1 → 63.9 | input features 65.6 |
| MOSEI multitask, CoMM pipeline | 5-10 % | 59.9 | 60.5 → 60.4 | 60.7 → 61.3 | 62.2 | 62.7 → 62.9 | 62.2 → 62.7 | SimCLR 62.6 |
| MOSEI multitask, CoMM pipeline | 100 % | 64.9 | 65.7 → 65.6 | 65.8 → 65.6 | 65.7 | 66.1 → 65.9 | 65.5 → 65.3 | P 65.7 |
