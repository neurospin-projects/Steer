# Table 1: overall performance

Mean of the seeds on test data. STEER models: four heads, preference chosen by V1 on two seeds, scored on the third. Baselines: their best representation by the selection score (SimCLR: only trained heads or encoders). Bold: largest value of the row, not a significant difference; for that see Table 6.

| Dataset | Task | Labels | P (plain), four heads | A1 | 54E | Exp70 | Exp71 | SimCLR | FactorCL | CoMM | CLIP-style | Frozen features |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | shape | 100 % | **100.0** | **100.0** | **100.0** | – | – | 98.9 | 99.7 | 99.6 | **100.0** | – |
| TriFeature | deformation | 100 % | 76.6 | 76.0 | **79.1** | – | – | 46.5 | 52.8 | 52.2 | 42.0 | – |
| TriFeature | texture | 100 % | 59.4 | 65.4 | 67.8 | – | – | **70.5** | 63.5 | 65.3 | 11.4 | – |
| MM-IMDb | weighted F1, 23 genres | 100 % | 60.4 | 61.2 | 61.4 | – | – | **61.9** | 61.0 | 60.8 | 60.3 | 60.8 |
| MM-IMDb | macro F1, 23 genres | 100 % | 53.4 | 54.0 | 54.3 | – | – | **55.5** | 53.1 | 53.3 | 54.0 | 54.0 |
| MM-IMDb | mean over genres, AP | 100 % | 59.0 | 60.2 | 60.0 | – | – | **61.4** | 61.0 | 60.1 | 61.0 | 59.9 |
| AV-MNIST | digit | 100 % | 71.3 | **71.4** | – | – | – | 68.0 | 71.2 | 66.0 | 70.9 | 64.5 |
| TriFeature | shape | 5-10 % | **100.0** | **100.0** | **100.0** | – | – | 79.0 | 99.1 | 90.4 | **100.0** | – |
| TriFeature | deformation | 5-10 % | 55.8 | 57.8 | **62.5** | – | – | 25.5 | 23.1 | 25.4 | 20.3 | – |
| TriFeature | texture | 5-10 % | 29.2 | 33.3 | **47.3** | – | – | 45.9 | 45.0 | 39.6 | 10.0 | – |
| MM-IMDb | mean over genres, AP | 5-10 % | 53.9 | 55.3 | 55.1 | – | – | 55.2 | 55.4 | 55.3 | **55.6** | 53.4 |
| AV-MNIST | digit | 5-10 % | 68.2 | 68.5 | – | – | – | 61.7 | 68.0 | 63.2 | **69.2** | 60.6 |

## Other real datasets (Exp70 and Exp71 were not trained there)

| Dataset | Task | Labels | P (plain), four heads | A1 | 54E | Exp70 | Exp71 | SimCLR | FactorCL | CoMM | CLIP-style | Frozen features |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MOSEI, own pipeline | sentiment, no neutral | 100 % | 76.9 | 77.1 | 77.1 | – | – | 78.5 | 76.1 | 72.7 | – | **79.0** |
| MOSEI, CoMM pipeline | sentiment, no neutral | 100 % | 74.9 | 76.2 | 76.2 | – | – | 76.3 | – | 75.4 | – | **79.1** |
| MOSEI emotions, own pipeline | mean of the emotions | 100 % | 64.9 | 65.4 | 65.3 | – | – | **66.2** | 64.5 | 63.6 | – | 64.4 |
| MOSEI emotions, CoMM pipeline | mean of the emotions | 100 % | 64.5 | 64.9 | 64.9 | – | – | **65.0** | – | **65.0** | – | 64.6 |
| UR-FUNNY, own pipeline | humor | 100 % | 63.1 | 63.9 | **64.0** | – | – | 63.2 | 62.9 | 62.9 | – | 62.1 |
| UR-FUNNY, CoMM pipeline | humor | 100 % | 62.5 | 63.3 | 63.0 | – | – | 62.8 | – | **63.9** | – | 61.4 |
| MOSEI, own pipeline | sentiment, no neutral | 5-10 % | 72.1 | 72.2 | 72.3 | – | – | 74.6 | 72.3 | 70.0 | – | **74.8** |
| MOSEI, CoMM pipeline | sentiment, no neutral | 5-10 % | 71.9 | 72.2 | 72.5 | – | – | 74.2 | – | 73.0 | – | **74.8** |
| MOSEI emotions, own pipeline | mean of the emotions | 5-10 % | 59.1 | 59.3 | 59.2 | – | – | **61.2** | 60.6 | 59.8 | – | 59.8 |
| MOSEI emotions, CoMM pipeline | mean of the emotions | 5-10 % | 59.0 | 59.4 | 60.3 | – | – | **61.7** | – | **61.7** | – | 60.0 |
| UR-FUNNY, own pipeline | humor | 5-10 % | 60.8 | 60.8 | **61.1** | – | – | 60.8 | 61.0 | 60.9 | – | 59.4 |
| UR-FUNNY, CoMM pipeline | humor | 5-10 % | 60.9 | 61.1 | 60.1 | – | – | 61.2 | – | **61.7** | – | 59.1 |

## MM-IMDb, average precision per genre

| Dataset | Task | Labels | P (plain), four heads | A1 | 54E | Exp70 | Exp71 | SimCLR | FactorCL | CoMM | CLIP-style | Frozen features |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MM-IMDb | action, AP | 100 % | 67.1 | 68.1 | 67.7 | – | – | 68.2 | **70.1** | 68.4 | 68.9 | 66.8 |
| MM-IMDb | adventure, AP | 100 % | 57.7 | 57.3 | 58.3 | – | – | 59.1 | **59.2** | 58.4 | 58.7 | 58.9 |
| MM-IMDb | animation, AP | 100 % | 79.2 | 80.5 | 79.8 | – | – | 82.1 | 82.5 | 79.1 | 81.7 | **82.6** |
| MM-IMDb | biography, AP | 100 % | 35.5 | 37.2 | 36.2 | – | – | **41.8** | 39.5 | 35.7 | 36.2 | 37.9 |
| MM-IMDb | comedy, AP | 100 % | 79.3 | 80.0 | 79.5 | – | – | 80.1 | **80.3** | 79.3 | 80.0 | 80.1 |
| MM-IMDb | crime, AP | 100 % | 62.4 | 64.2 | 63.6 | – | – | **65.2** | 64.6 | 63.6 | 62.6 | 62.7 |
| MM-IMDb | documentary, AP | 100 % | 76.0 | 78.5 | 78.5 | – | – | **81.0** | 78.6 | 76.4 | 78.4 | 77.4 |
| MM-IMDb | drama, AP | 100 % | 82.4 | 83.3 | 83.0 | – | – | **83.6** | **83.6** | 82.8 | 83.3 | 81.7 |
| MM-IMDb | family, AP | 100 % | 69.1 | 70.2 | 69.7 | – | – | 69.3 | 71.9 | 70.7 | 71.5 | **72.2** |
| MM-IMDb | fantasy, AP | 100 % | 46.3 | 47.7 | 47.1 | – | – | 49.2 | **49.3** | 48.3 | 49.1 | 46.3 |
| MM-IMDb | film-noir, AP | 100 % | 30.7 | 31.5 | 29.3 | – | – | 30.3 | **37.5** | 32.1 | 37.2 | 32.8 |
| MM-IMDb | history, AP | 100 % | 36.9 | 37.1 | 37.2 | – | – | **42.8** | 38.7 | 40.6 | 38.0 | 40.0 |
| MM-IMDb | horror, AP | 100 % | 80.1 | 80.4 | 80.6 | – | – | 80.3 | **81.0** | 80.4 | 80.7 | 78.8 |
| MM-IMDb | music, AP | 100 % | 50.4 | 50.6 | 51.3 | – | – | 53.0 | 51.5 | **53.7** | 53.0 | 53.0 |
| MM-IMDb | musical, AP | 100 % | 32.4 | 31.5 | 33.0 | – | – | 32.4 | 34.2 | 31.8 | **35.3** | 31.5 |
| MM-IMDb | mystery, AP | 100 % | 37.9 | 37.8 | 37.5 | – | – | **39.6** | 35.7 | 38.2 | 37.2 | 35.2 |
| MM-IMDb | romance, AP | 100 % | 56.9 | 58.2 | 58.6 | – | – | **58.8** | 58.7 | 58.4 | 57.8 | 57.2 |
| MM-IMDb | sci-fi, AP | 100 % | 72.2 | 73.9 | 73.5 | – | – | 73.6 | 73.6 | 71.9 | **74.4** | 70.1 |
| MM-IMDb | short, AP | 100 % | 25.9 | 27.6 | 25.4 | – | – | 32.1 | 30.0 | 26.7 | 31.4 | **34.2** |
| MM-IMDb | sport, AP | 100 % | 67.2 | 67.6 | 69.1 | – | – | **70.5** | 67.6 | 68.9 | 69.9 | 66.5 |
| MM-IMDb | thriller, AP | 100 % | 64.5 | 65.9 | 65.8 | – | – | **66.5** | 66.3 | 66.0 | 65.5 | 64.8 |
| MM-IMDb | war, AP | 100 % | 66.0 | 67.1 | 66.1 | – | – | **70.0** | 67.8 | 67.9 | 68.6 | 66.9 |
| MM-IMDb | western, AP | 100 % | 81.5 | 81.3 | 81.0 | – | – | 82.3 | 81.3 | 83.3 | **83.6** | 80.2 |
| MM-IMDb | action, AP | 5-10 % | 64.1 | 65.0 | 64.5 | – | – | 62.7 | **66.2** | 64.0 | 65.5 | 61.2 |
| MM-IMDb | adventure, AP | 5-10 % | 51.2 | 51.3 | 51.6 | – | – | 50.5 | **52.7** | 51.2 | **52.7** | 51.7 |
| MM-IMDb | animation, AP | 5-10 % | 73.5 | 74.4 | 73.9 | – | – | 74.3 | 76.2 | 72.7 | **76.5** | 72.3 |
| MM-IMDb | biography, AP | 5-10 % | 22.4 | 24.0 | 23.6 | – | – | **28.1** | 26.1 | 24.2 | 22.7 | 25.8 |
| MM-IMDb | comedy, AP | 5-10 % | 74.6 | 76.0 | 76.3 | – | – | 75.6 | 76.3 | 75.9 | **76.4** | **76.4** |
| MM-IMDb | crime, AP | 5-10 % | 56.3 | 58.8 | 58.0 | – | – | 59.5 | 58.0 | **60.1** | 56.9 | 55.6 |
| MM-IMDb | documentary, AP | 5-10 % | 67.5 | 70.9 | 70.0 | – | – | **73.5** | 72.6 | 69.2 | 69.2 | 68.4 |
| MM-IMDb | drama, AP | 5-10 % | 79.1 | 79.8 | **80.0** | – | – | 79.9 | 79.7 | **80.0** | 79.9 | 77.8 |
| MM-IMDb | family, AP | 5-10 % | 65.0 | 66.2 | 65.8 | – | – | 63.3 | **67.5** | 66.1 | **67.5** | 64.6 |
| MM-IMDb | fantasy, AP | 5-10 % | 40.7 | 42.3 | 42.4 | – | – | 40.6 | **43.4** | 41.9 | 43.0 | 38.2 |
| MM-IMDb | history, AP | 5-10 % | 29.0 | 31.3 | 28.7 | – | – | **32.8** | 32.2 | 32.1 | 29.7 | 30.3 |
| MM-IMDb | horror, AP | 5-10 % | **76.4** | **76.4** | **76.4** | – | – | 73.8 | 75.9 | 75.6 | 76.3 | 75.0 |
| MM-IMDb | music, AP | 5-10 % | 33.5 | 36.4 | 37.7 | – | – | 37.3 | 33.9 | 38.2 | **40.4** | 40.0 |
| MM-IMDb | musical, AP | 5-10 % | 26.0 | 25.7 | 25.5 | – | – | 23.3 | 25.4 | 25.8 | **27.1** | 19.9 |
| MM-IMDb | mystery, AP | 5-10 % | 28.3 | 29.0 | 29.3 | – | – | 30.2 | 26.3 | **30.5** | 28.5 | 27.2 |
| MM-IMDb | romance, AP | 5-10 % | 52.8 | 53.9 | **55.1** | – | – | 53.8 | 53.8 | 55.0 | 54.6 | 53.3 |
| MM-IMDb | sci-fi, AP | 5-10 % | 65.0 | 67.4 | 66.4 | – | – | 65.4 | 65.5 | 64.9 | **67.7** | 61.4 |
| MM-IMDb | thriller, AP | 5-10 % | 60.2 | 62.3 | 61.8 | – | – | 62.0 | 62.0 | **62.7** | 62.3 | 59.1 |
| MM-IMDb | war, AP | 5-10 % | 57.6 | 60.8 | 60.4 | – | – | **62.8** | 58.6 | 60.1 | 60.0 | 56.8 |
