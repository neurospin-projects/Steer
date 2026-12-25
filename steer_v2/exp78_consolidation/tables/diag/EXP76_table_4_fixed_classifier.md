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
| E70 | heads | 10 % | shape | 95.0 | 89.0 | 65.4 | 97.7 | 50/25/25 | 50/25/25 | 3.1 |
| E70 | heads | 10 % | deformation | 12.8 | 38.2 | 31.0 | 43.3 | 25/50/25 | 25/50/25 | 5.7 |
| E70 | heads | 10 % | texture | 10.4 | 13.8 | 12.0 | 26.6 | centroid | 25/25/50 | 15.1 |
| E70 | heads | 100 % | shape | 93.9 | 88.6 | 55.9 | 99.7 | 50/25/25 | 50/25/25 | 5.9 |
| E70 | heads | 100 % | deformation | 12.6 | 38.9 | 28.3 | 64.7 | centroid | centroid | 25.8 |
| E70 | heads | 100 % | texture | 10.3 | 15.1 | 13.6 | 45.4 | centroid | centroid | 31.8 |
| E70 | enc | 10 % | shape | 16.7 | 62.1 | 15.7 | 96.7 | centroid | centroid | 80.0 |
| E70 | enc | 10 % | deformation | 10.0 | 26.0 | 14.6 | 39.4 | centroid | centroid | 13.4 |
| E70 | enc | 10 % | texture | 10.0 | 18.1 | 36.8 | 34.2 | U2 | U2 | 0.0 |
| E70 | enc | 100 % | shape | 11.1 | 59.9 | 13.0 | 99.9 | centroid | centroid | 88.8 |
| E70 | enc | 100 % | deformation | 10.6 | 23.2 | 12.0 | 60.9 | centroid | centroid | 37.7 |
| E70 | enc | 100 % | texture | 10.0 | 16.2 | 31.6 | 54.7 | centroid | centroid | 23.1 |
| E71 | heads | 10 % | shape | 99.9 | 96.3 | 93.4 | 99.8 | 75/0/25 | 75/25/0 | 0.0 |
| E71 | heads | 10 % | deformation | 49.8 | 58.9 | 57.8 | 59.2 | 25/25/50 | 25/25/50 | 0.4 |
| E71 | heads | 10 % | texture | 21.4 | 27.9 | 24.2 | 29.9 | 50/50/0 | 50/50/0 | 7.6 |
| E71 | heads | 100 % | shape | 100.0 | 98.0 | 95.1 | 100.0 | 25/0/75 | 25/25/50 | 0.0 |
| E71 | heads | 100 % | deformation | 59.2 | 72.7 | 70.2 | 75.3 | 25/50/25 | 25/50/25 | 2.6 |
| E71 | heads | 100 % | texture | 32.1 | 47.8 | 37.6 | 53.7 | centroid | 25/50/25 | 16.5 |
| E71 | enc | 10 % | shape | 96.7 | 92.3 | 87.6 | 99.9 | 50/0/50 | 50/0/50 | 3.3 |
| E71 | enc | 10 % | deformation | 35.3 | 44.3 | 42.8 | 48.5 | centroid | centroid | 4.3 |
| E71 | enc | 10 % | texture | 22.6 | 38.6 | 37.6 | 39.4 | 0/75/25 | 25/50/25 | 2.6 |
| E71 | enc | 100 % | shape | 96.2 | 93.4 | 88.0 | 100.0 | 25/25/50 | 50/0/50 | 3.8 |
| E71 | enc | 100 % | deformation | 45.2 | 61.5 | 58.7 | 73.1 | centroid | centroid | 11.6 |
| E71 | enc | 100 % | texture | 28.4 | 53.3 | 53.5 | 64.2 | centroid | centroid | 10.7 |
