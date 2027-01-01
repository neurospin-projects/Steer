# Ablation: seven models

Four heads, linear probe, mean of three seeds. 100 % of the labels: score of the selected preference (reproducible span). Minutes: training time of one run written by the trainer, one H100; on TriFeature, 54E models also need the first 30 epochs of their A1 run, which are not counted. Peak memory was not recorded on TriFeature.

| Model | Standardisation | Adapters | Penalty | Deformation | Texture | Weighted F1 | Mean AP | Digit | Min., TriFeature | Min., MM-IMDb | Min., AV-MNIST | GB, MM-IMDb | GB, AV-MNIST |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P (plain) | no | no | no | 76.6 (–) | 59.4 (–) | 60.4 (–) | 59.0 (–) | 71.3 (–) | – | 56 | 25 | 9.3 | 2.1 |
| P-Std | one | no | no | 78.0 (–) | 61.6 (–) | 61.3 (–) | 60.4 (–) | 71.0 (–) | – | 54 | 27 | 9.3 | 2.1 |
| A1 | no | yes | no | 76.0 (1.6) | 65.4 (7.5) | 61.2 (1.5) | 60.2 (1.9) | 71.4 (0.3) | – | 63 | 84 | 10.9 | 10.9 |
| A1-PrefStd | per preference | yes | no | 77.1 (3.3) | 63.8 (5.7) | 61.2 (0.3) | 60.8 (0.4) | 71.2 (0.0) | 50 | 62 | 84 | 10.9 | 10.9 |
| 54E | no | yes | yes | 79.1 (41.9) | 67.8 (39.0) | 61.4 (2.6) | 60.0 (3.3) | 71.4 (2.0) | 68 | 74 | 116 | 11.1 | 11.0 |
| 54E-FixedStd | centroid, no gradient | yes | yes | 29.4 (3.8) | 15.6 (4.4) | 62.2 (0.8) | 61.1 (0.6) | 71.3 (1.2) | 70 | 72 | 129 | 11.1 | 11.7 |
| 54E-PrefStd | per preference | yes | yes | 77.0 (32.9) | 67.1 (37.9) | 61.5 (0.8) | 60.5 (1.6) | 71.7 (2.1) | 69 | 71 | 117 | 11.1 | 11.0 |
