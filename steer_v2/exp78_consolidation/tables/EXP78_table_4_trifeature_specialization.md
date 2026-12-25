# Table 4: TriFeature specialization

Four heads, 3,000 held-out images, mean of the seeds. Selected performance: V1 consensus. Three values: shape / deformation / texture.

| Model | Labels | Shape at R | Deformation at U1 | Texture at U2 | Selected performance | Expected vertex regret | The expected vertex is | Preferences at 100 % for shape |
|---|---|---|---|---|---|---|---|---|
| A1 | 100 % | 100.0 | 76.8 | 64.5 | 100.0 / 76.6 / 64.8 | 0.0 / 0.2 / 0.7 | tied with the best / within uncertainty / significantly worse | 16 |
| 54B (seed 42) | 100 % | 100.0 | 80.5 | 69.0 | 99.6 / 77.9 / 68.5 | 0.0 / 0.0 / 0.7 | best / best / within uncertainty | 2 |
| 54E | 100 % | 100.0 | 79.0 | 69.5 | 100.0 / 79.1 / 67.0 | 0.0 / 0.2 / 0.0 | tied with the best / within uncertainty / best | 8 |
| A1 | 5-10 % | 100.0 | 58.0 | 33.0 | 100.0 / 57.4 / 33.5 | 0.0 / 0.0 / 0.5 | best / best / within uncertainty | 9 |
| 54B (seed 42) | 5-10 % | 99.4 | 64.6 | 35.7 | 99.4 / 64.6 / 46.9 | 0.0 / 0.0 / 11.1 | best / best / significantly worse | 0 |
| 54E | 5-10 % | 100.0 | 62.1 | 46.1 | 100.0 / 62.5 / 47.3 | 0.0 / 0.4 / 1.2 | best / within uncertainty / within uncertainty | 1 |
| A1 | 5 % | 100.0 | 53.8 | 27.2 | 100.0 / 53.8 / 27.5 | 0.0 / 0.0 / 0.6 | best / best / within uncertainty | 6 |
| 54B (seed 42) | 5 % | 99.0 | 60.4 | 30.2 | 99.0 / 60.3 / 42.3 | 0.0 / 0.0 / 12.0 | best / best / significantly worse | 0 |
| 54E | 5 % | 100.0 | 58.5 | 40.5 | 100.0 / 59.1 / 42.7 | 0.0 / 0.6 / 2.2 | best / within uncertainty / significantly worse | 1 |
| A1 | 10 % | 100.0 | 62.2 | 38.8 | 100.0 / 62.0 / 39.2 | 0.0 / 0.0 / 0.6 | tied with the best / best / within uncertainty | 11 |
| 54B (seed 42) | 10 % | 99.9 | 68.8 | 41.2 | 99.9 / 68.8 / 51.4 | 0.0 / 0.0 / 10.2 | best / best / significantly worse | 0 |
| 54E | 10 % | 100.0 | 65.7 | 51.7 | 100.0 / 65.9 / 51.9 | 0.0 / 0.2 / 0.3 | best / within uncertainty / within uncertainty | 3 |
| A1 | 25 % | 100.0 | 70.5 | 52.5 | 100.0 / 70.2 / 52.7 | 0.0 / 0.0 / 0.3 | tied with the best / best / within uncertainty | 14 |
| 54B (seed 42) | 25 % | 100.0 | 74.9 | 56.9 | 100.0 / 74.9 / 61.5 | 0.0 / 0.0 / 4.6 | best / best / significantly worse | 1 |
| 54E | 25 % | 100.0 | 73.5 | 62.6 | 100.0 / 73.5 / 62.6 | 0.0 / 0.0 / 0.0 | tied with the best / tied with the best / best | 5 |

## Per task

| Model | Labels | Task | R | U1 | U2 | Centroid | Selected preference | Selected accuracy | Expected vertex regret | Expected vertex is | Selected minus vertex | Regret, 200 test images | Best preference on held-out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 100 % | shape | 100.0 | 100.0 | 100.0 | 100.0 | U2 | 100.0 | 0.0 [0.0, 0.0] | tied with the best | -0.0 | 0.0 | 0/25/75 |
| A1 | 100 % | deformation | 73.9 | 76.8 | 76.1 | 76.8 | 50/50/0 | 76.6 | 0.2 [-0.2, 0.7] | within uncertainty | -0.1 | 2.0 | 25/75/0 |
| A1 | 100 % | texture | 57.3 | 64.9 | 64.5 | 62.0 | 0/50/50 | 64.8 | 0.7 [0.3, 1.2] | significantly worse | +0.4 | 1.5 | 0/25/75 |
| 54B | 100 % | shape | 100.0 | 94.1 | 88.4 | 96.3 | 75/0/25 | 99.6 | 0.0 [0.0, 0.0] | best | -0.4 | 0.0 | R |
| 54B | 100 % | deformation | 43.1 | 80.5 | 54.1 | 73.6 | 25/75/0 | 77.9 | 0.0 [0.0, 0.0] | best | -2.6 | 0.0 | U1 |
| 54B | 100 % | texture | 28.5 | 53.8 | 69.0 | 61.6 | 25/0/75 | 68.5 | 0.7 [-0.9, 2.2] | within uncertainty | -0.5 | 1.5 | 0/50/50 |
| 54E | 100 % | shape | 100.0 | 98.5 | 94.6 | 100.0 | 25/50/25 | 100.0 | 0.0 [0.0, 0.0] | tied with the best | -0.0 | 0.0 | 50/25/25 |
| 54E | 100 % | deformation | 43.8 | 79.0 | 49.4 | 75.7 | 25/75/0 | 79.1 | 0.2 [-0.6, 0.9] | within uncertainty | +0.2 | 1.8 | 25/75/0 |
| 54E | 100 % | texture | 27.3 | 49.0 | 69.5 | 59.5 | 25/0/75 | 67.0 | 0.0 [0.0, 0.0] | best | -2.4 | 0.0 | U2 |
| A1 | 5-10 % | shape | 100.0 | 99.8 | 99.6 | 100.0 | 75/0/25 | 100.0 | 0.0 [0.0, 0.0] | best | -0.0 | 0.0 | R |
| A1 | 5-10 % | deformation | 52.7 | 58.0 | 57.5 | 57.3 | 25/0/75 | 57.4 | 0.0 [0.0, 0.0] | best | -0.6 | 0.4 | U1 |
| A1 | 5-10 % | texture | 27.6 | 33.2 | 33.0 | 30.7 | 0/50/50 | 33.5 | 0.5 [0.4, 0.7] | within uncertainty | +0.5 | 1.4 | 0/50/50 |
| 54B | 5-10 % | shape | 99.4 | 80.8 | 75.8 | 84.1 | R | 99.4 | 0.0 [0.0, 0.0] | best | +0.0 | 0.0 | R |
| 54B | 5-10 % | deformation | 29.2 | 64.6 | 34.4 | 56.5 | U1 | 64.6 | 0.0 [0.0, 0.0] | best | +0.0 | 0.0 | U1 |
| 54B | 5-10 % | texture | 18.4 | 33.3 | 35.7 | 35.9 | 25/0/75 | 46.9 | 11.1 [10.2, 12.0] | significantly worse | +11.1 | 9.8 | 25/0/75 |
| 54E | 5-10 % | shape | 100.0 | 94.0 | 87.1 | 98.9 | R | 100.0 | 0.0 [0.0, 0.0] | best | +0.0 | 0.0 | R |
| 54E | 5-10 % | deformation | 27.8 | 62.1 | 28.9 | 57.0 | 25/75/0 | 62.5 | 0.4 [0.0, 0.8] | within uncertainty | +0.4 | 0.0 | 25/75/0 |
| 54E | 5-10 % | texture | 17.0 | 29.2 | 46.1 | 32.4 | 25/0/75 | 47.3 | 1.2 [0.7, 1.7] | within uncertainty | +1.2 | 2.4 | 25/0/75 |
| A1 | 5 % | shape | 100.0 | 99.6 | 99.4 | 99.9 | 75/0/25 | 100.0 | 0.0 [0.0, 0.0] | best | -0.0 | 0.0 | R |
| A1 | 5 % | deformation | 48.4 | 53.8 | 53.4 | 53.1 | U1 | 53.8 | 0.0 [0.0, 0.0] | best | +0.0 | 0.7 | U1 |
| A1 | 5 % | texture | 23.5 | 27.5 | 27.2 | 25.1 | U1 | 27.5 | 0.6 [0.4, 0.8] | within uncertainty | +0.3 | 1.6 | 0/50/50 |
| 54B | 5 % | shape | 99.0 | 78.8 | 74.0 | 81.6 | R | 99.0 | 0.0 [0.0, 0.0] | best | +0.0 | 0.0 | R |
| 54B | 5 % | deformation | 26.4 | 60.4 | 31.7 | 53.2 | 25/75/0 | 60.3 | 0.0 [0.0, 0.0] | best | -0.1 | 0.0 | U1 |
| 54B | 5 % | texture | 17.0 | 29.6 | 30.2 | 31.5 | 25/0/75 | 42.3 | 12.0 [11.0, 13.0] | significantly worse | +12.0 | 8.8 | 25/0/75 |
| 54E | 5 % | shape | 100.0 | 92.9 | 85.6 | 98.3 | R | 100.0 | 0.0 [0.0, 0.0] | best | +0.0 | 0.0 | R |
| 54E | 5 % | deformation | 25.3 | 58.5 | 26.5 | 53.2 | 25/75/0 | 59.1 | 0.6 [0.2, 1.1] | within uncertainty | +0.6 | 0.0 | 25/75/0 |
| 54E | 5 % | texture | 15.4 | 26.4 | 40.5 | 27.9 | 25/0/75 | 42.7 | 2.2 [1.6, 2.8] | significantly worse | +2.2 | 3.2 | 25/0/75 |
| A1 | 10 % | shape | 100.0 | 99.9 | 99.8 | 100.0 | 25/0/75 | 100.0 | 0.0 [0.0, 0.0] | tied with the best | -0.0 | 0.0 | 50/50/0 |
| A1 | 10 % | deformation | 57.0 | 62.2 | 61.6 | 61.4 | 0/75/25 | 62.0 | 0.0 [0.0, 0.0] | best | -0.2 | 0.3 | U1 |
| A1 | 10 % | texture | 31.8 | 38.9 | 38.8 | 36.3 | 0/50/50 | 39.2 | 0.6 [0.3, 0.8] | within uncertainty | +0.5 | 1.1 | 0/75/25 |
| 54B | 10 % | shape | 99.9 | 82.8 | 77.6 | 86.5 | R | 99.9 | 0.0 [0.0, 0.0] | best | +0.0 | 0.0 | R |
| 54B | 10 % | deformation | 31.9 | 68.8 | 37.0 | 59.9 | U1 | 68.8 | 0.0 [0.0, 0.0] | best | +0.0 | 0.0 | U1 |
| 54B | 10 % | texture | 19.8 | 36.9 | 41.2 | 40.4 | 25/0/75 | 51.4 | 10.2 [9.1, 11.3] | significantly worse | +10.2 | 10.8 | 25/0/75 |
| 54E | 10 % | shape | 100.0 | 95.2 | 88.7 | 99.5 | 50/50/0 | 100.0 | 0.0 [0.0, 0.0] | best | -0.0 | 0.0 | R |
| 54E | 10 % | deformation | 30.4 | 65.7 | 31.4 | 60.9 | 25/75/0 | 65.9 | 0.2 [-0.3, 0.7] | within uncertainty | +0.2 | 0.0 | 25/75/0 |
| 54E | 10 % | texture | 18.6 | 31.9 | 51.7 | 36.9 | 25/0/75 | 51.9 | 0.3 [-0.3, 0.9] | within uncertainty | +0.3 | 1.6 | 25/0/75 |
| A1 | 25 % | shape | 100.0 | 100.0 | 99.9 | 100.0 | 25/50/25 | 100.0 | 0.0 [0.0, 0.0] | tied with the best | +0.0 | 0.0 | 25/25/50 |
| A1 | 25 % | deformation | 66.1 | 70.5 | 70.0 | 70.2 | 0/75/25 | 70.2 | 0.0 [0.0, 0.0] | best | -0.2 | 0.6 | U1 |
| A1 | 25 % | texture | 44.3 | 52.0 | 52.5 | 50.0 | 0/50/50 | 52.7 | 0.3 [0.0, 0.6] | within uncertainty | +0.3 | 0.9 | 0/75/25 |
| 54B | 25 % | shape | 100.0 | 87.6 | 82.2 | 91.4 | R | 100.0 | 0.0 [0.0, 0.0] | best | +0.0 | 0.0 | R |
| 54B | 25 % | deformation | 37.9 | 74.9 | 45.7 | 68.0 | U1 | 74.9 | 0.0 [0.0, 0.0] | best | +0.0 | 0.0 | U1 |
| 54B | 25 % | texture | 23.2 | 44.9 | 56.9 | 51.2 | 25/0/75 | 61.5 | 4.6 [3.6, 5.7] | significantly worse | +4.6 | 7.1 | 25/0/75 |
| 54E | 25 % | shape | 100.0 | 96.9 | 91.3 | 99.9 | 50/50/0 | 100.0 | 0.0 [0.0, 0.0] | tied with the best | -0.0 | 0.0 | 75/25/0 |
| 54E | 25 % | deformation | 36.6 | 73.5 | 38.7 | 69.2 | U1 | 73.5 | 0.0 [-0.4, 0.5] | tied with the best | +0.0 | 0.3 | 25/75/0 |
| 54E | 25 % | texture | 22.6 | 38.9 | 62.6 | 47.9 | U2 | 62.6 | 0.0 [0.0, 0.0] | best | +0.0 | 0.0 | U2 |
