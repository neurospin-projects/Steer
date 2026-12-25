# Exp69: mean over tasks, every task with its own preference

Preferences are written R/U1/U2. 54E and A1 use the four heads; the selected score is measured on the seed left out, with the preference chosen on the selection scores of the two other seeds. Baselines use their own best representation by the selection score. Values in brackets: 95 % interval over test units; in parentheses: the three seeds.

| Dataset | Labels | Model | Centroid | Selected | Strongest baseline | Difference | Verdict |
|---|---|---|---|---|---|---|---|
| TriFeature | 5-10 % | 54E | 62.8 | 70.0 | P 61.6 | +8.3 (+8.6, +9.2, +7.2) [+8.0, +8.6] | outperforming |
| TriFeature | 5-10 % | A1 | 62.7 | 63.7 | P 61.6 | +2.1 (+2.5, +1.9, +1.8) [+1.9, +2.3] | outperforming |
| TriFeature | 100 % | 54E | 78.4 | 82.3 | P 78.7 | +3.6 (+2.7, +3.4, +4.7) [+3.1, +4.1] | outperforming |
| TriFeature | 100 % | A1 | 79.6 | 80.4 | P 78.7 | +1.8 (+0.4, +1.8, +3.0) [+1.3, +2.2] | outperforming |
| MM-IMDb | 5-10 % | 54E | 54.5 | 55.1 | CLIP-style 55.6 | -0.5 (-0.6, -0.6, -0.2) [-1.0, +0.0] | inconclusive |
| MM-IMDb | 5-10 % | A1 | 54.2 | 55.4 | CLIP-style 55.6 | -0.3 (-0.4, -0.4, +0.0) [-0.9, +0.4] | inconclusive |
| MM-IMDb | 100 % | 54E | 59.6 | 59.6 | SimCLR 61.4 | -1.7 (-1.9, -1.4, -1.9) [-2.6, -1.0] | underperforming |
| MM-IMDb | 100 % | A1 | 59.1 | 59.9 | SimCLR 61.4 | -1.5 (-1.6, -1.2, -1.6) [-2.2, -0.8] | underperforming |
| MOSEI multitask, own pipeline | 5-10 % | 54E | 60.6 | 60.1 | P 62.4 | -2.3 (-2.3, -2.4, -2.1) [-2.7, -1.7] | underperforming |
| MOSEI multitask, own pipeline | 5-10 % | A1 | 60.4 | 60.4 | P 62.4 | -2.0 (-1.8, -2.3, -1.8) [-2.4, -1.5] | underperforming |
| MOSEI multitask, own pipeline | 100 % | 54E | 65.6 | 66.0 | SimCLR 66.9 | -1.0 (-1.2, -0.6, -1.0) [-1.4, -0.5] | underperforming |
| MOSEI multitask, own pipeline | 100 % | A1 | 65.6 | 66.0 | SimCLR 66.9 | -1.0 (-1.7, -0.4, -0.8) [-1.5, -0.4] | underperforming |
| MOSEI multitask, FactorCL pipeline | 5-10 % | 54E | 58.7 | 59.8 | P 61.4 | -1.6 (-1.6, -1.6, -1.5) [-2.0, -1.1] | underperforming |
| MOSEI multitask, FactorCL pipeline | 5-10 % | A1 | 58.9 | 59.3 | P 61.4 | -2.1 (-2.1, -2.1, -2.0) [-2.5, -1.7] | underperforming |
| MOSEI multitask, FactorCL pipeline | 100 % | 54E | 63.9 | 63.7 | input features 65.6 | -1.9 (-1.7, -2.3, -1.7) [-2.9, -0.9] | underperforming |
| MOSEI multitask, FactorCL pipeline | 100 % | A1 | 64.6 | 64.6 | input features 65.6 | -1.0 (-0.9, -1.5, -0.7) [-2.0, -0.0] | underperforming |
| MOSEI multitask, CoMM pipeline | 5-10 % | 54E | 60.7 | 61.3 | SimCLR 62.6 | -1.3 (-1.5, -1.0, -1.4) [-1.7, -0.9] | underperforming |
| MOSEI multitask, CoMM pipeline | 5-10 % | A1 | 60.5 | 60.4 | SimCLR 62.6 | -2.3 (-2.5, -2.2, -2.0) [-2.8, -1.8] | underperforming |
| MOSEI multitask, CoMM pipeline | 100 % | 54E | 65.8 | 65.6 | P 65.7 | -0.1 (-0.1, -0.1, -0.1) [-0.7, +0.5] | inconclusive |
| MOSEI multitask, CoMM pipeline | 100 % | A1 | 65.7 | 65.6 | P 65.7 | -0.1 (+0.3, -0.3, -0.3) [-0.7, +0.4] | inconclusive |
