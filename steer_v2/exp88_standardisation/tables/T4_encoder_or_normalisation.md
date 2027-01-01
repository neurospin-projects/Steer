# Encoder or normalisation: 54E-PrefStd

Each cell: range of the test score over the 16 preferences (mean over the 16), mean of three seeds. B keeps only the encoder's dependence on the preference, C only that of the statistics. B to E are inputs the heads never saw. The range is a raw maximum minus minimum, not the reproducible span.

| Dataset | Score | A matching | B centroid statistics | C centroid encoder | D none | E rotated statistics |
|---|---|---|---|---|---|---|
| TriFeature | deformation, four heads, probe refitted | 34.1 (67.2) | 33.2 (67.5) | 7.3 (72.2) | 33.7 (67.4) | 30.5 (66.5) |
| TriFeature | deformation, four heads, probe of the centroid | 56.9 (57.2) | 62.2 (51.9) | 33.5 (62.1) | 56.2 (47.6) | 61.3 (46.5) |
| TriFeature | shape, four heads, probe refitted | 2.8 (99.4) | 3.3 (99.3) | 0.5 (99.8) | 3.5 (99.3) | 4.0 (99.3) |
| TriFeature | shape, four heads, probe of the centroid | 4.6 (98.8) | 53.4 (88.8) | 29.3 (95.6) | 52.8 (87.4) | 72.9 (81.3) |
| TriFeature | texture, four heads, probe refitted | 39.9 (51.8) | 40.3 (51.4) | 8.6 (58.2) | 42.9 (51.6) | 38.7 (52.3) |
| TriFeature | texture, four heads, probe of the centroid | 45.6 (37.4) | 47.8 (36.2) | 35.7 (39.6) | 46.6 (36.0) | 48.2 (32.0) |
| TriFeature | deformation, encoders, probe refitted | 30.6 (63.8) | 29.5 (63.9) | 6.7 (68.0) | 27.6 (63.8) | 29.9 (63.7) |
| TriFeature | deformation, encoders, probe of the centroid | 58.0 (42.6) | 57.9 (41.9) | 55.8 (39.4) | 46.0 (36.9) | 57.9 (31.1) |
| TriFeature | shape, encoders, probe refitted | 2.3 (99.3) | 2.1 (99.4) | 1.0 (99.7) | 2.4 (99.4) | 6.3 (99.0) |
| TriFeature | shape, encoders, probe of the centroid | 75.2 (67.0) | 64.4 (66.2) | 90.9 (72.5) | 64.5 (68.0) | 92.4 (51.6) |
| TriFeature | texture, encoders, probe refitted | 38.0 (54.8) | 38.2 (54.3) | 12.5 (62.1) | 37.8 (54.8) | 37.7 (54.0) |
| TriFeature | texture, encoders, probe of the centroid | 53.7 (40.3) | 53.0 (38.4) | 52.9 (39.2) | 48.5 (37.9) | 53.0 (32.5) |
| MM-IMDb | mean AP, four heads, probe refitted | 1.3 (61.8) | 1.9 (61.6) | 0.9 (61.8) | 1.4 (60.8) | 2.1 (61.3) |
| MM-IMDb | mean AP, four heads, probe of the centroid | 3.5 (61.2) | 10.5 (58.4) | 5.2 (59.8) | 5.7 (53.3) | 20.8 (56.4) |
| MM-IMDb | mean AP, encoders, probe refitted | 4.8 (61.6) | 4.9 (61.1) | 1.3 (61.4) | 2.9 (60.7) | 4.7 (60.8) |
| MM-IMDb | mean AP, encoders, probe of the centroid | 10.5 (58.6) | 14.4 (56.8) | 6.4 (59.1) | 9.0 (53.2) | 13.6 (55.7) |
| AV-MNIST | digit, four heads, probe refitted | 2.3 (71.0) | 3.7 (70.4) | 1.5 (71.0) | 2.7 (69.4) | 3.3 (70.2) |
| AV-MNIST | digit, four heads, probe of the centroid | 28.0 (63.7) | 45.0 (50.9) | 44.9 (52.1) | 23.8 (27.4) | 54.6 (40.6) |
| AV-MNIST | digit, encoders, probe refitted | 1.5 (69.4) | 2.1 (69.1) | 1.0 (69.7) | 2.0 (69.0) | 2.0 (69.3) |
| AV-MNIST | digit, encoders, probe of the centroid | 58.8 (27.1) | 57.1 (30.1) | 59.1 (26.0) | 9.0 (15.7) | 64.4 (20.2) |
