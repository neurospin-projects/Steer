# AV-MNIST: unique losses at the centroid

New recordings. The rule of Exp72 asks that both unique losses are lower at the end than at the first validation.

| Model | Seed | L_U1, first to last validation | L_U2, first to last validation | Rule of Exp72 | Held-out L_U1, centroid | minus A1 |
|---|---|---|---|---|---|---|
| P (plain) | 42 | 0.359 to 0.245 | 0.177 to 0.139 | healthy | 0.249 | +0.003 |
| P (plain) | 43 | 0.371 to 0.234 | 0.183 to 0.135 | healthy | 0.237 | +0.002 |
| P (plain) | 44 | 0.379 to 0.232 | 0.173 to 0.139 | healthy | 0.240 | -0.004 |
| P-Std | 42 | 0.355 to 0.238 | 0.174 to 0.134 | healthy | 0.233 | -0.013 |
| P-Std | 43 | 0.354 to 0.230 | 0.157 to 0.131 | healthy | 0.230 | -0.005 |
| P-Std | 44 | 0.382 to 0.244 | 0.162 to 0.137 | healthy | 0.243 | -0.002 |
| A1 | 42 | 0.360 to 0.245 | 0.162 to 0.134 | healthy | 0.246 | +0.000 |
| A1 | 43 | 0.364 to 0.240 | 0.176 to 0.150 | healthy | 0.235 | +0.000 |
| A1 | 44 | 0.373 to 0.243 | 0.189 to 0.140 | healthy | 0.245 | +0.000 |
| A1-PrefStd | 42 | 0.357 to 0.234 | 0.170 to 0.152 | healthy | 0.237 | -0.009 |
| A1-PrefStd | 43 | 0.353 to 0.235 | 0.154 to 0.133 | healthy | 0.238 | +0.002 |
| A1-PrefStd | 44 | 0.374 to 0.246 | 0.161 to 0.141 | healthy | 0.249 | +0.005 |
| 54E | 42 | 0.360 to 0.570 | 0.165 to 0.155 | not healthy | 0.595 | +0.349 |
| 54E | 43 | 0.363 to 0.741 | 0.172 to 0.228 | not healthy | 0.769 | +0.533 |
| 54E | 44 | 0.378 to 0.512 | 0.186 to 0.193 | not healthy | 0.525 | +0.280 |
| 54E-FixedStd | 42 | 0.349 to 0.425 | 0.173 to 0.170 | not healthy | 0.445 | +0.199 |
| 54E-FixedStd | 43 | 0.376 to 0.480 | 0.168 to 0.135 | not healthy | 0.500 | +0.264 |
| 54E-FixedStd | 44 | 0.400 to 0.445 | 0.156 to 0.143 | not healthy | 0.457 | +0.213 |
| 54E-PrefStd | 42 | 0.359 to 0.329 | 0.158 to 0.148 | healthy | 0.330 | +0.084 |
| 54E-PrefStd | 43 | 0.352 to 0.324 | 0.153 to 0.149 | healthy | 0.332 | +0.096 |
| 54E-PrefStd | 44 | 0.376 to 0.352 | 0.153 to 0.150 | healthy | 0.356 | +0.112 |
