# EXP79: CLIP and GMC beside the other methods

A baseline uses the representation with the best selection score. A1, 54E: four heads, selected preference. Word: 54E against that baseline (54E better, level or worse).

## 100 % of the labels

| Dataset | Task | CLIP | GMC | SimCLR | FactorCL | CoMM | P (plain) | Input features | A1 | 54E |
|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | shape | 100.0 (level) | 99.6 (better) | 98.9 | 99.7 | 99.6 | 100.0 | – | 100.0 | 100.0 |
| TriFeature | deformation | 42.0 (better) | 28.9 (better) | 46.5 | 52.8 | 52.2 | 76.6 | – | 76.0 | 79.1 |
| TriFeature | texture | 11.4 (better) | 28.3 (better) | 70.5 | 63.5 | 65.3 | 59.4 | – | 65.4 | 67.8 |
| MM-IMDb | weighted F1, 23 genres | 60.3 (better) | 60.2 (better) | 61.9 | 61.0 | 60.8 | 60.4 | 60.8 | 61.2 | 61.4 |
| MM-IMDb | macro F1, 23 genres | 54.0 (level) | 52.8 (better) | 55.5 | 53.1 | 53.3 | 53.4 | 54.0 | 54.0 | 54.3 |
| AV-MNIST | digit | 70.9 (better) | 67.7 (better) | 68.0 | 71.2 | 66.0 | 71.3 | 64.5 | 71.4 | 71.4 |
| MOSEI, own | non-neutral sentiment | 74.3 (better) | 74.1 (better) | 78.5 | 76.1 | 72.7 | 77.4 | 79.0 | 77.1 | 77.1 |
| MOSEI, CoMM pipeline | non-neutral sentiment | 61.9 (better) | 67.7 (better) | 76.3 | – | 75.4 | 76.1 | 79.1 | 76.2 | 76.2 |
| MOSEI, FactorCL pipeline | non-neutral sentiment | 62.2 (better) | 72.3 (worse) | 73.2 | 69.4 | – | 72.7 | 79.1 | 71.7 | 70.0 |
| MOSEI, own | sentiment | 68.3 (better) | 68.4 (better) | 71.2 | 69.8 | 66.7 | 70.7 | 72.0 | 69.6 | 69.7 |
| MOSEI, own | happy | 67.2 (better) | 65.7 (better) | 70.7 | 67.8 | 66.3 | 69.8 | 69.5 | 69.6 | 69.1 |
| MOSEI, own | sad | 61.7 (better) | 61.4 (better) | 64.5 | 62.9 | 61.9 | 63.9 | 63.6 | 63.3 | 63.6 |
| MOSEI, own | anger | 62.6 (level) | 62.1 (better) | 64.8 | 63.8 | 63.4 | 64.8 | 64.6 | 63.6 | 64.2 |
| MOSEI, own | surprise | 62.6 (worse) | 61.6 (level) | 63.4 | 61.6 | 61.6 | 63.7 | 60.4 | 61.4 | 61.1 |
| MOSEI, own | disgust | 70.3 (better) | 69.6 (better) | 71.9 | 71.1 | 70.0 | 71.6 | 70.9 | 71.4 | 72.0 |
| MOSEI, own | fear | 60.6 (level) | 58.1 (better) | 62.0 | 59.8 | 58.7 | 61.4 | 57.6 | 62.7 | 62.0 |
| MOSEI, CoMM pipeline | sentiment | 58.9 (better) | 64.5 (better) | 69.6 | – | 68.8 | 69.4 | 72.0 | 69.6 | 69.8 |
| MOSEI, CoMM pipeline | happy | 56.4 (better) | 64.4 (better) | 66.8 | – | 67.3 | 68.3 | 69.4 | 68.3 | 67.9 |
| MOSEI, CoMM pipeline | sad | 56.0 (better) | 60.1 (better) | 63.3 | – | 61.9 | 63.1 | 63.7 | 63.0 | 63.6 |
| MOSEI, CoMM pipeline | anger | 56.6 (better) | 60.6 (better) | 64.3 | – | 63.9 | 63.9 | 64.8 | 64.1 | 64.4 |
| MOSEI, CoMM pipeline | surprise | 56.1 (better) | 58.5 (level) | 62.3 | – | 62.6 | 63.2 | 60.9 | 61.3 | 60.3 |
| MOSEI, CoMM pipeline | disgust | 62.4 (better) | 66.6 (better) | 71.2 | – | 71.3 | 70.8 | 71.1 | 70.8 | 71.0 |
| MOSEI, CoMM pipeline | fear | 61.7 (level) | 61.4 (level) | 61.9 | – | 62.9 | 61.2 | 57.6 | 61.9 | 62.0 |
| MOSEI, FactorCL pipeline | sentiment | 59.8 (better) | 67.1 (worse) | 66.5 | 65.7 | – | 67.1 | 72.0 | 66.5 | 65.4 |
| MOSEI, FactorCL pipeline | happy | 59.4 (better) | 65.9 (level) | 67.3 | 65.2 | – | 67.1 | 69.4 | 67.6 | 66.2 |
| MOSEI, FactorCL pipeline | sad | 55.5 (better) | 61.0 (level) | 61.9 | 60.8 | – | 62.4 | 63.7 | 62.1 | 60.7 |
| MOSEI, FactorCL pipeline | anger | 57.7 (better) | 62.2 (level) | 62.6 | 61.5 | – | 62.5 | 64.8 | 63.1 | 61.6 |
| MOSEI, FactorCL pipeline | surprise | 55.2 (better) | 59.8 (level) | 62.2 | 59.5 | – | 62.0 | 60.9 | 61.3 | 60.5 |
| MOSEI, FactorCL pipeline | disgust | 61.6 (better) | 69.6 (level) | 70.1 | 68.3 | – | 69.7 | 71.1 | 69.2 | 69.3 |
| MOSEI, FactorCL pipeline | fear | 62.2 (level) | 61.4 (level) | 61.4 | 63.4 | – | 61.3 | 57.6 | 62.7 | 62.3 |
| UR-FUNNY, own | humor | 60.2 (better) | 59.9 (better) | 63.2 | 62.9 | 62.9 | 63.1 | 62.1 | 63.9 | 64.0 |
| UR-FUNNY, CoMM pipeline | humor | 59.8 (better) | 58.7 (better) | 62.8 | – | 63.9 | 62.8 | 61.4 | 63.3 | 63.0 |
| UR-FUNNY, FactorCL pipeline | humor | 55.8 (better) | 59.2 (level) | 60.6 | 61.2 | – | 60.2 | 61.4 | 60.2 | 60.5 |
| MOSI, CoMM pipeline | sentiment | 53.3 (better) | 59.0 (level) | 61.6 | – | 65.5 | 58.9 | 72.0 | 62.9 | 61.1 |
| MOSI, FactorCL pipeline | sentiment | 55.5 (level) | 61.0 (level) | 59.1 | 66.3 | – | 56.7 | 72.0 | 57.4 | 56.2 |
| MUsTARD, CoMM pipeline | sarcasm | 60.0 (level) | 58.7 (level) | 57.0 | – | 63.0 | 62.5 | 64.9 | 57.4 | 56.3 |
| MUsTARD, FactorCL pipeline | sarcasm | 56.7 (level) | 60.6 (worse) | 53.4 | 58.7 | – | 53.4 | 64.9 | 54.2 | 52.2 |

## 5-10 % of the labels

| Dataset | Task | CLIP | GMC | SimCLR | FactorCL | CoMM | P (plain) | Input features | A1 | 54E |
|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | shape | 100.0 (level) | 95.9 (better) | 79.0 | 99.1 | 90.4 | 100.0 | – | 100.0 | 100.0 |
| TriFeature | deformation | 20.3 (better) | 14.7 (better) | 25.5 | 23.1 | 25.4 | 55.8 | – | 57.8 | 62.5 |
| TriFeature | texture | 10.0 (better) | 17.6 (better) | 45.9 | 45.0 | 39.6 | 29.2 | – | 33.3 | 47.3 |
| AV-MNIST | digit | 69.2 (worse) | 63.0 (better) | 61.7 | 68.0 | 63.2 | 68.2 | 60.6 | 68.5 | 68.3 |
| MOSEI, own | non-neutral sentiment | 71.1 (better) | 69.7 (better) | 74.6 | 72.3 | 70.0 | 72.1 | 74.8 | 72.2 | 72.3 |
| MOSEI, CoMM pipeline | non-neutral sentiment | 57.6 (better) | 65.8 (better) | 74.2 | – | 73.0 | 73.8 | 74.8 | 72.2 | 72.5 |
| MOSEI, FactorCL pipeline | non-neutral sentiment | 58.6 (better) | 69.2 (worse) | 71.0 | 67.7 | – | 70.8 | 74.8 | 67.4 | 67.8 |
| MOSEI, own | sentiment | 66.1 (level) | 65.0 (level) | 68.9 | 67.7 | 65.8 | 68.6 | 68.8 | 67.3 | 65.7 |
| MOSEI, own | happy | 64.1 (level) | 61.1 (better) | 66.6 | 65.2 | 64.1 | 66.1 | 66.3 | 63.9 | 63.5 |
| MOSEI, own | sad | 59.6 (worse) | 57.9 (level) | 60.6 | 60.6 | 59.6 | 60.9 | 59.7 | 58.6 | 57.8 |
| MOSEI, own | anger | 58.2 (level) | 56.8 (level) | 57.6 | 58.4 | 58.8 | 59.2 | 56.6 | 57.5 | 57.3 |
| MOSEI, own | surprise | 56.5 (level) | 55.4 (better) | 57.5 | 57.1 | 56.3 | 57.8 | 55.7 | 56.0 | 56.9 |
| MOSEI, own | disgust | 67.7 (worse) | 64.8 (better) | 69.1 | 67.4 | 66.8 | 69.1 | 66.7 | 66.4 | 66.4 |
| MOSEI, own | fear | 55.2 (worse) | 52.3 (level) | 55.9 | 55.2 | 53.3 | 55.1 | 54.2 | 53.5 | 53.4 |
| MOSEI, CoMM pipeline | sentiment | 55.3 (better) | 62.7 (better) | 68.3 | – | 67.6 | 68.1 | 68.9 | 66.1 | 67.4 |
| MOSEI, CoMM pipeline | happy | 52.9 (better) | 62.1 (level) | 64.7 | – | 65.1 | 65.1 | 66.3 | 63.5 | 63.4 |
| MOSEI, CoMM pipeline | sad | 52.5 (better) | 57.2 (level) | 61.1 | – | 60.3 | 60.4 | 59.5 | 57.9 | 58.8 |
| MOSEI, CoMM pipeline | anger | 52.5 (better) | 56.7 (level) | 60.3 | – | 59.0 | 59.4 | 57.2 | 57.4 | 57.9 |
| MOSEI, CoMM pipeline | surprise | 51.3 (better) | 53.1 (better) | 58.1 | – | 58.5 | 57.9 | 55.7 | 56.3 | 55.9 |
| MOSEI, CoMM pipeline | disgust | 56.8 (better) | 64.4 (better) | 69.0 | – | 68.9 | 67.9 | 67.1 | 65.7 | 67.8 |
| MOSEI, CoMM pipeline | fear | 58.7 (level) | 58.3 (level) | 56.8 | – | 58.6 | 56.9 | 54.0 | 55.5 | 58.0 |
| MOSEI, FactorCL pipeline | sentiment | 56.4 (better) | 65.0 (worse) | 64.8 | 63.4 | – | 65.6 | 68.9 | 63.3 | 62.7 |
| MOSEI, FactorCL pipeline | happy | 55.5 (better) | 62.6 (level) | 64.1 | 61.9 | – | 64.6 | 66.3 | 62.8 | 61.9 |
| MOSEI, FactorCL pipeline | sad | 52.7 (better) | 58.3 (worse) | 59.2 | 58.2 | – | 59.7 | 59.5 | 57.4 | 57.1 |
| MOSEI, FactorCL pipeline | anger | 52.2 (better) | 57.6 (level) | 57.9 | 57.1 | – | 58.4 | 57.2 | 56.2 | 56.7 |
| MOSEI, FactorCL pipeline | surprise | 51.8 (better) | 55.5 (level) | 58.4 | 56.8 | – | 57.4 | 55.7 | 55.5 | 55.4 |
| MOSEI, FactorCL pipeline | disgust | 57.5 (better) | 65.3 (level) | 66.9 | 66.1 | – | 67.4 | 67.1 | 64.6 | 65.8 |
| MOSEI, FactorCL pipeline | fear | 57.5 (better) | 55.9 (better) | 56.9 | 61.5 | – | 56.5 | 54.0 | 55.1 | 58.7 |
| UR-FUNNY, own | humor | 58.5 (better) | 57.0 (better) | 60.8 | 61.0 | 60.9 | 61.2 | 59.4 | 60.8 | 61.1 |
| UR-FUNNY, CoMM pipeline | humor | 57.9 (better) | 56.8 (better) | 61.2 | – | 61.7 | 61.1 | 59.1 | 61.1 | 60.1 |
| UR-FUNNY, FactorCL pipeline | humor | 54.8 (better) | 56.2 (better) | 59.0 | 58.8 | – | 58.0 | 59.1 | 57.4 | 58.5 |
| MOSI, CoMM pipeline | sentiment | 51.5 (better) | 51.8 (level) | 53.4 | – | 56.6 | 51.7 | 60.9 | 53.9 | 53.8 |
| MOSI, FactorCL pipeline | sentiment | 51.6 (level) | 54.4 (worse) | 52.1 | 54.3 | – | 50.9 | 60.9 | 52.3 | 52.2 |
| MUsTARD, CoMM pipeline | sarcasm | 56.8 (level) | 54.1 (better) | 53.7 | – | 57.2 | 56.5 | 55.5 | 55.2 | 56.7 |
| MUsTARD, FactorCL pipeline | sarcasm | 54.3 (level) | 53.9 (level) | 50.8 | 57.3 | – | 54.3 | 55.5 | 53.2 | 55.2 |
