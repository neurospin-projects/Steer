# Exp83: what the within share contains

Percent of V, exact shares on all held-out images. V = shape + own private factor + interaction + rest; W/V = everything but shape. Rest: image-specific variation (nuisances of the rendering, augmentation).

| Model | Encoder | Preference | Kernel | Shape | Own private factor | Interaction | Rest | W/V |
|---|---|---|---|---|---|---|---|---|
| P | 1 | centroid | Linear | 38.8 | 14.9 | 5.5 | 40.9 | 61.2 |
| P | 1 | centroid | Composite (54E) | 20.4 | 8.2 | 9.5 | 61.9 | 79.6 |
| P | 2 | centroid | Linear | 25.5 | 29.9 | 1.8 | 42.9 | 74.5 |
| P | 2 | centroid | Composite (54E) | 13.1 | 13.3 | 8.2 | 65.4 | 86.9 |
| A1 | 1 | centroid | Linear | 36.8 | 15.0 | 5.6 | 42.5 | 63.2 |
| A1 | 1 | centroid | Composite (54E) | 19.1 | 8.3 | 9.4 | 63.2 | 80.9 |
| A1 | 1 | R | Linear | 46.2 | 11.8 | 4.7 | 37.3 | 53.8 |
| A1 | 1 | R | Composite (54E) | 25.8 | 6.5 | 9.1 | 58.6 | 74.2 |
| A1 | 1 | U1 | Linear | 33.5 | 16.0 | 6.0 | 44.5 | 66.5 |
| A1 | 1 | U1 | Composite (54E) | 17.0 | 9.0 | 9.2 | 64.8 | 83.0 |
| A1 | 1 | U2 | Linear | 32.6 | 16.7 | 6.0 | 44.7 | 67.4 |
| A1 | 1 | U2 | Composite (54E) | 16.5 | 9.5 | 9.2 | 64.7 | 83.5 |
| A1 | 2 | centroid | Linear | 24.9 | 30.4 | 1.9 | 42.8 | 75.1 |
| A1 | 2 | centroid | Composite (54E) | 12.5 | 13.5 | 8.1 | 65.9 | 87.5 |
| A1 | 2 | R | Linear | 31.9 | 23.7 | 2.0 | 42.4 | 68.1 |
| A1 | 2 | R | Composite (54E) | 16.5 | 10.0 | 8.2 | 65.3 | 83.5 |
| A1 | 2 | U1 | Linear | 20.7 | 35.3 | 1.9 | 42.1 | 79.3 |
| A1 | 2 | U1 | Composite (54E) | 10.7 | 16.7 | 7.7 | 64.9 | 89.3 |
| A1 | 2 | U2 | Linear | 20.1 | 34.6 | 2.0 | 43.2 | 79.9 |
| A1 | 2 | U2 | Composite (54E) | 10.2 | 16.1 | 7.5 | 66.2 | 89.8 |
| 54E | 1 | centroid | Linear | 9.4 | 21.5 | 4.4 | 64.7 | 90.6 |
| 54E | 1 | centroid | Composite (54E) | 3.5 | 10.5 | 4.7 | 81.3 | 96.5 |
| 54E | 1 | R | Linear | 99.9 | -0.3 | 0.3 | 0.1 | 0.1 |
| 54E | 1 | R | Composite (54E) | 99.8 | -0.3 | 0.3 | 0.1 | 0.2 |
| 54E | 1 | U1 | Linear | 1.3 | 20.2 | 4.1 | 74.4 | 98.7 |
| 54E | 1 | U1 | Composite (54E) | 0.4 | 10.3 | 2.4 | 87.0 | 99.6 |
| 54E | 1 | U2 | Linear | 64.6 | 3.4 | 1.9 | 30.2 | 35.4 |
| 54E | 1 | U2 | Composite (54E) | 53.2 | 3.1 | 2.8 | 40.9 | 46.8 |
| 54E | 2 | centroid | Linear | 16.5 | 44.7 | 1.8 | 37.0 | 83.5 |
| 54E | 2 | centroid | Composite (54E) | 9.5 | 23.4 | 6.8 | 60.3 | 90.5 |
| 54E | 2 | R | Linear | 99.8 | -0.3 | 0.3 | 0.2 | 0.2 |
| 54E | 2 | R | Composite (54E) | 99.8 | -0.3 | 0.3 | 0.2 | 0.2 |
| 54E | 2 | U1 | Linear | 55.2 | 13.5 | 1.2 | 30.1 | 44.8 |
| 54E | 2 | U1 | Composite (54E) | 46.5 | 10.8 | 3.6 | 39.1 | 53.5 |
| 54E | 2 | U2 | Linear | -0.0 | 62.6 | 0.7 | 36.7 | 100.0 |
| 54E | 2 | U2 | Composite (54E) | 0.1 | 28.3 | 0.9 | 70.8 | 99.9 |
| Exp70 | 1 | centroid | Linear | 64.2 | 8.1 | 3.7 | 24.0 | 35.8 |
| Exp70 | 1 | centroid | Composite (54E) | 30.0 | 4.0 | 8.5 | 57.5 | 70.0 |
| Exp70 | 1 | R | Linear | 99.4 | -0.3 | 0.3 | 0.5 | 0.6 |
| Exp70 | 1 | R | Composite (54E) | 98.5 | -0.3 | 0.4 | 1.4 | 1.5 |
| Exp70 | 1 | U1 | Linear | 5.5 | 21.8 | 7.0 | 65.7 | 94.5 |
| Exp70 | 1 | U1 | Composite (54E) | 0.7 | 5.5 | 3.3 | 90.6 | 99.3 |
| Exp70 | 1 | U2 | Linear | 67.5 | 6.5 | 3.1 | 22.9 | 32.5 |
| Exp70 | 1 | U2 | Composite (54E) | 23.0 | 2.6 | 5.0 | 69.3 | 77.0 |
| Exp70 | 2 | centroid | Linear | 70.4 | 7.2 | 1.2 | 21.2 | 29.6 |
| Exp70 | 2 | centroid | Composite (54E) | 36.9 | 3.2 | 6.8 | 53.0 | 63.1 |
| Exp70 | 2 | R | Linear | 99.1 | -0.3 | 0.3 | 0.9 | 0.9 |
| Exp70 | 2 | R | Composite (54E) | 98.7 | -0.3 | 0.3 | 1.3 | 1.3 |
| Exp70 | 2 | U1 | Linear | 72.6 | 5.7 | 1.5 | 20.2 | 27.4 |
| Exp70 | 2 | U1 | Composite (54E) | 26.2 | 1.9 | 2.1 | 69.9 | 73.8 |
| Exp70 | 2 | U2 | Linear | 0.5 | 62.8 | 1.1 | 35.6 | 99.5 |
| Exp70 | 2 | U2 | Composite (54E) | 0.2 | 18.4 | 0.9 | 80.5 | 99.8 |
| Exp71 | 1 | centroid | Linear | 56.6 | 11.7 | 6.5 | 25.2 | 43.4 |
| Exp71 | 1 | centroid | Composite (54E) | 36.7 | 7.1 | 9.9 | 46.3 | 63.3 |
| Exp71 | 1 | R | Linear | 62.5 | 7.2 | 5.4 | 24.9 | 37.5 |
| Exp71 | 1 | R | Composite (54E) | 41.4 | 4.4 | 8.0 | 46.2 | 58.6 |
| Exp71 | 1 | U1 | Linear | 56.9 | 12.4 | 6.5 | 24.2 | 43.1 |
| Exp71 | 1 | U1 | Composite (54E) | 37.1 | 7.8 | 10.2 | 44.9 | 62.9 |
| Exp71 | 1 | U2 | Linear | 53.2 | 13.6 | 6.7 | 26.5 | 46.8 |
| Exp71 | 1 | U2 | Composite (54E) | 34.8 | 8.6 | 10.1 | 46.5 | 65.2 |
| Exp71 | 2 | centroid | Linear | 73.8 | 6.6 | 1.2 | 18.4 | 26.2 |
| Exp71 | 2 | centroid | Composite (54E) | 54.1 | 3.8 | 6.4 | 35.7 | 45.9 |
| Exp71 | 2 | R | Linear | 82.2 | 2.5 | 0.7 | 14.6 | 17.8 |
| Exp71 | 2 | R | Composite (54E) | 68.2 | 1.5 | 3.2 | 27.1 | 31.8 |
| Exp71 | 2 | U1 | Linear | 65.9 | 10.1 | 1.2 | 22.8 | 34.1 |
| Exp71 | 2 | U1 | Composite (54E) | 47.5 | 6.6 | 6.6 | 39.3 | 52.5 |
| Exp71 | 2 | U2 | Linear | 76.0 | 6.2 | 1.2 | 16.6 | 24.0 |
| Exp71 | 2 | U2 | Composite (54E) | 55.4 | 4.0 | 6.8 | 33.8 | 44.6 |
