# Exp76: one classifier fitted at the centroid, applied at the 16 preferences

Held-out accuracy. Favours the centroid by construction.

| Model | Representation | Labels | Task | R | U1 | U2 | Centroid | Best validation | Best on held-out | Expected vertex regret |
|---|---|---|---|---|---|---|---|---|---|---|
| 54E | heads | 10 % | shape | 99.8 | 92.3 | 87.0 | 99.5 | 75/25/0 | 75/25/0 | 0.1 |
| 54E | heads | 10 % | deformation | 16.7 | 60.2 | 26.0 | 60.9 | 0/50/50 | centroid | 0.6 |
| 54E | heads | 10 % | texture | 10.7 | 20.1 | 24.5 | 36.9 | centroid | centroid | 12.4 |
| 54E | heads | 100 % | shape | 100.0 | 92.8 | 85.9 | 100.0 | 25/50/25 | 50/25/25 | 0.0 |
| 54E | heads | 100 % | deformation | 17.6 | 72.7 | 29.1 | 75.7 | centroid | centroid | 2.9 |
| 54E | heads | 100 % | texture | 10.6 | 27.6 | 38.4 | 59.5 | 25/50/25 | centroid | 21.1 |
| 54E | enc | 10 % | shape | 12.0 | 34.5 | 14.1 | 92.5 | centroid | centroid | 80.5 |
| 54E | enc | 10 % | deformation | 10.0 | 42.9 | 13.4 | 50.4 | centroid | centroid | 7.5 |
| 54E | enc | 10 % | texture | 10.0 | 17.4 | 44.4 | 45.2 | 25/25/50 | 25/25/50 | 2.3 |
| 54E | enc | 100 % | shape | 13.3 | 40.4 | 10.7 | 99.9 | 25/50/25 | centroid | 86.6 |
| 54E | enc | 100 % | deformation | 9.9 | 58.6 | 16.7 | 70.6 | centroid | centroid | 11.9 |
| 54E | enc | 100 % | texture | 10.0 | 22.0 | 53.9 | 64.0 | centroid | centroid | 10.1 |
| A1 | heads | 10 % | shape | 100.0 | 99.9 | 99.8 | 100.0 | 25/50/25 | 50/50/0 | 0.0 |
| A1 | heads | 10 % | deformation | 57.1 | 61.8 | 61.1 | 61.4 | U1 | 0/75/25 | 0.0 |
| A1 | heads | 10 % | texture | 32.8 | 37.3 | 37.4 | 36.3 | 0/50/50 | 0/50/50 | 0.4 |
| A1 | heads | 100 % | shape | 100.0 | 100.0 | 100.0 | 100.0 | 0/25/75 | 0/50/50 | 0.0 |
| A1 | heads | 100 % | deformation | 71.3 | 76.7 | 75.7 | 76.8 | 25/25/50 | 25/50/25 | 0.4 |
| A1 | heads | 100 % | texture | 54.5 | 61.3 | 62.1 | 62.0 | 50/25/25 | 0/50/50 | 0.3 |
| A1 | enc | 10 % | shape | 98.9 | 94.7 | 93.6 | 97.3 | R | R | 0.0 |
| A1 | enc | 10 % | deformation | 43.4 | 49.1 | 48.4 | 48.6 | 0/75/25 | U1 | 0.0 |
| A1 | enc | 10 % | texture | 41.6 | 46.9 | 47.2 | 46.0 | 0/25/75 | 0/25/75 | 0.1 |
| A1 | enc | 100 % | shape | 100.0 | 99.6 | 99.1 | 100.0 | 25/25/50 | 75/0/25 | 0.0 |
| A1 | enc | 100 % | deformation | 63.0 | 70.7 | 69.8 | 72.1 | 25/25/50 | 25/50/25 | 1.6 |
| A1 | enc | 100 % | texture | 57.8 | 65.9 | 66.9 | 66.9 | 0/50/50 | 25/50/25 | 0.3 |
| 54B | heads | 10 % | shape | 84.3 | 58.5 | 68.6 | 86.5 | centroid | centroid | 2.2 |
| 54B | heads | 10 % | deformation | 17.3 | 52.1 | 34.6 | 59.9 | 25/25/50 | centroid | 7.8 |
| 54B | heads | 10 % | texture | 9.9 | 18.9 | 22.6 | 40.4 | 25/50/25 | centroid | 17.7 |
| 54B | heads | 100 % | shape | 92.1 | 52.6 | 65.1 | 96.5 | 25/50/25 | centroid | 4.4 |
| 54B | heads | 100 % | deformation | 15.4 | 55.2 | 36.6 | 73.6 | centroid | centroid | 18.4 |
| 54B | heads | 100 % | texture | 11.0 | 25.3 | 27.5 | 61.6 | centroid | centroid | 34.0 |
| 54B | enc | 10 % | shape | 15.9 | 14.1 | 10.7 | 85.9 | centroid | centroid | 70.0 |
| 54B | enc | 10 % | deformation | 10.0 | 33.3 | 14.5 | 49.2 | centroid | centroid | 15.9 |
| 54B | enc | 10 % | texture | 10.2 | 16.2 | 45.8 | 45.9 | centroid | 25/25/50 | 1.1 |
| 54B | enc | 100 % | shape | 20.0 | 30.1 | 7.5 | 98.8 | centroid | centroid | 78.8 |
| 54B | enc | 100 % | deformation | 10.0 | 39.2 | 18.9 | 69.6 | centroid | centroid | 30.3 |
| 54B | enc | 100 % | texture | 10.1 | 14.8 | 49.2 | 67.7 | centroid | centroid | 18.4 |
