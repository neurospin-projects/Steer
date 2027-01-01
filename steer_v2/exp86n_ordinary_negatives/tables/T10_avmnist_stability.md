# AV-MNIST: unique losses at the centroid

New recordings, centroid. The logged loss uses the negatives the model was trained with, so levels are comparable only between models with the same negatives; the rule compares each model with itself.

| Model | Seed | L_U1, first to last validation | L_U2, first to last validation | Rule of Exp72 |
|---|---|---|---|---|
| A1-standard | 42 | 0.360 to 0.235 | 0.167 to 0.132 | healthy |
| A1-standard | 43 | 0.361 to 0.225 | 0.173 to 0.147 | healthy |
| A1-standard | 44 | 0.374 to 0.228 | 0.167 to 0.137 | healthy |
| A1 | 42 | 0.360 to 0.245 | 0.162 to 0.134 | healthy |
| A1 | 43 | 0.364 to 0.240 | 0.176 to 0.150 | healthy |
| A1 | 44 | 0.373 to 0.243 | 0.189 to 0.140 | healthy |
| 54E-standard | 42 | 0.360 to 0.509 | 0.162 to 0.172 | not healthy |
| 54E-standard | 43 | 0.361 to 0.622 | 0.173 to 0.185 | not healthy |
| 54E-standard | 44 | 0.372 to 0.496 | 0.170 to 0.189 | not healthy |
| 54E | 42 | 0.360 to 0.570 | 0.165 to 0.155 | not healthy |
| 54E | 43 | 0.363 to 0.741 | 0.172 to 0.228 | not healthy |
| 54E | 44 | 0.378 to 0.512 | 0.186 to 0.193 | not healthy |
