# Exp83: purity, and the effect of the neighbourhood size

Centroid. Purity: weight on neighbours with the same shape (chance 0.067). Predicted: exact share x (1 - 15/14 x contamination), equation of random contamination, no free parameter. All images: 2,944 held-out images at once, with the same fraction (1/16) or with 16 effective neighbours.

| Model | Encoder | Purity, batch | Purity, all images, 16 neighbours | Purity, random | Same own private factor (chance 0.1) | Same private factor of the other modality | Effective neighbours | Exact B/V | Learned, batch | Predicted from purity | Learned, all images, 1/16 | Learned, all images, 16 neighbours |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P | 1 | 0.887 | 0.999 | 0.067 | 0.093 | 0.127 | 15.9 | 0.204 | 0.182 | 0.179 | 0.189 | 0.200 |
| P | 2 | 0.848 | 0.971 | 0.067 | 0.096 | 0.128 | 15.9 | 0.131 | 0.117 | 0.110 | 0.119 | 0.126 |
| A1 | 1 | 0.882 | 0.997 | 0.067 | 0.093 | 0.130 | 15.9 | 0.191 | 0.170 | 0.167 | 0.177 | 0.187 |
| A1 | 2 | 0.841 | 0.970 | 0.067 | 0.096 | 0.130 | 15.9 | 0.125 | 0.111 | 0.104 | 0.113 | 0.120 |
| 54E | 1 | 0.911 | 0.990 | 0.067 | 0.095 | 0.115 | 15.9 | 0.035 | 0.032 | 0.031 | 0.034 | 0.033 |
| 54E | 2 | 0.794 | 0.930 | 0.066 | 0.096 | 0.131 | 15.9 | 0.095 | 0.089 | 0.074 | 0.088 | 0.090 |
| Exp70 | 1 | 0.877 | 0.971 | 0.068 | 0.096 | 0.100 | 15.9 | 0.300 | 0.282 | 0.260 | 0.295 | 0.298 |
| Exp70 | 2 | 0.755 | 0.895 | 0.066 | 0.096 | 0.124 | 15.9 | 0.369 | 0.319 | 0.272 | 0.328 | 0.355 |
| Exp71 | 1 | 0.937 | 0.998 | 0.067 | 0.095 | 0.099 | 15.9 | 0.367 | 0.352 | 0.342 | 0.366 | 0.366 |
| Exp71 | 2 | 0.894 | 0.969 | 0.066 | 0.097 | 0.102 | 15.9 | 0.541 | 0.500 | 0.479 | 0.525 | 0.529 |
