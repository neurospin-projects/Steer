# Exp74: over the 16 preferences, does a lower loss go with a better task score?

Rank correlation between -loss and the test score, four heads, 100 % of the labels, mean of three seeds.

| Dataset | Model | Task | L_R | L_U1 | L_U2 |
|---|---|---|---|---|---|
| TriFeature | 54E | shape | +0.88 | -0.47 | -0.61 |
| TriFeature | 54E | deformation | -0.46 | +0.90 | -0.09 |
| TriFeature | 54E | texture | -0.73 | +0.21 | +0.93 |
| TriFeature | A1 | shape | +0.92 | -0.48 | -0.85 |
| TriFeature | A1 | deformation | -0.21 | +0.41 | +0.16 |
| TriFeature | A1 | texture | -0.93 | +0.66 | +0.84 |
| MM-IMDb | 54E | action | +0.74 | -0.32 | +0.75 |
| MM-IMDb | 54E | adventure | +0.79 | -0.05 | +0.65 |
| MM-IMDb | 54E | animation | +0.69 | +0.15 | +0.71 |
| MM-IMDb | 54E | biography | +0.88 | -0.15 | +0.93 |
| MM-IMDb | 54E | comedy | +0.75 | -0.46 | +0.83 |
| MM-IMDb | 54E | crime | +0.87 | -0.17 | +0.81 |
| MM-IMDb | 54E | documentary | +0.83 | -0.27 | +0.86 |
| MM-IMDb | 54E | drama | +0.77 | -0.38 | +0.76 |
| MM-IMDb | 54E | family | +0.57 | -0.15 | +0.48 |
| MM-IMDb | 54E | fantasy | +0.57 | -0.07 | +0.43 |
| MM-IMDb | 54E | film-noir | +0.35 | +0.18 | +0.22 |
| MM-IMDb | 54E | history | +0.83 | +0.04 | +0.82 |
| MM-IMDb | 54E | horror | +0.57 | -0.40 | +0.55 |
| MM-IMDb | 54E | music | +0.84 | +0.08 | +0.74 |
| MM-IMDb | 54E | musical | +0.55 | -0.19 | +0.51 |
| MM-IMDb | 54E | mystery | +0.86 | -0.25 | +0.84 |
| MM-IMDb | 54E | romance | +0.79 | -0.35 | +0.74 |
| MM-IMDb | 54E | sci-fi | +0.93 | -0.02 | +0.78 |
| MM-IMDb | 54E | short | +0.65 | +0.14 | +0.54 |
| MM-IMDb | 54E | sport | +0.86 | +0.21 | +0.84 |
| MM-IMDb | 54E | thriller | +0.77 | -0.06 | +0.78 |
| MM-IMDb | 54E | war | +0.83 | -0.05 | +0.78 |
| MM-IMDb | 54E | western | +0.83 | -0.11 | +0.81 |
| MM-IMDb | A1 | action | +0.94 | -0.30 | +0.93 |
| MM-IMDb | A1 | adventure | +0.27 | +0.13 | +0.25 |
| MM-IMDb | A1 | animation | +0.74 | -0.19 | +0.82 |
| MM-IMDb | A1 | biography | +0.84 | +0.14 | +0.90 |
| MM-IMDb | A1 | comedy | +0.94 | -0.07 | +0.96 |
| MM-IMDb | A1 | crime | +0.94 | -0.01 | +0.96 |
| MM-IMDb | A1 | documentary | +0.92 | -0.05 | +0.96 |
| MM-IMDb | A1 | drama | +0.86 | +0.08 | +0.92 |
| MM-IMDb | A1 | family | +0.38 | +0.62 | +0.39 |
| MM-IMDb | A1 | fantasy | +0.74 | +0.24 | +0.74 |
| MM-IMDb | A1 | film-noir | +0.47 | +0.08 | +0.43 |
| MM-IMDb | A1 | history | +0.83 | +0.08 | +0.85 |
| MM-IMDb | A1 | horror | +0.82 | -0.02 | +0.86 |
| MM-IMDb | A1 | music | +0.65 | +0.43 | +0.62 |
| MM-IMDb | A1 | musical | +0.36 | -0.04 | +0.27 |
| MM-IMDb | A1 | mystery | +0.83 | -0.03 | +0.86 |
| MM-IMDb | A1 | romance | +0.86 | -0.01 | +0.87 |
| MM-IMDb | A1 | sci-fi | +0.89 | +0.10 | +0.90 |
| MM-IMDb | A1 | short | +0.71 | +0.03 | +0.76 |
| MM-IMDb | A1 | sport | +0.75 | +0.19 | +0.76 |
| MM-IMDb | A1 | thriller | +0.81 | +0.20 | +0.84 |
| MM-IMDb | A1 | war | +0.93 | -0.08 | +0.95 |
| MM-IMDb | A1 | western | +0.87 | -0.10 | +0.89 |
| MOSEI, own pipeline | 54E | sentiment | +0.64 | +0.72 | -0.32 |
| MOSEI, own pipeline | 54E | happy | +0.78 | +0.89 | +0.05 |
| MOSEI, own pipeline | 54E | sad | +0.76 | +0.86 | -0.07 |
| MOSEI, own pipeline | 54E | anger | +0.37 | +0.40 | -0.57 |
| MOSEI, own pipeline | 54E | surprise | +0.32 | +0.44 | -0.35 |
| MOSEI, own pipeline | 54E | disgust | +0.50 | +0.57 | -0.45 |
| MOSEI, own pipeline | 54E | fear | +0.65 | +0.77 | -0.12 |
| MOSEI, own pipeline | A1 | sentiment | +0.29 | +0.23 | -0.12 |
| MOSEI, own pipeline | A1 | happy | +0.93 | +0.82 | -0.46 |
| MOSEI, own pipeline | A1 | sad | +0.76 | +0.77 | -0.12 |
| MOSEI, own pipeline | A1 | anger | +0.39 | +0.20 | -0.61 |
| MOSEI, own pipeline | A1 | surprise | +0.17 | +0.18 | +0.01 |
| MOSEI, own pipeline | A1 | disgust | +0.66 | +0.50 | -0.57 |
| MOSEI, own pipeline | A1 | fear | -0.60 | -0.44 | +0.62 |
| MOSEI, CoMM pipeline | 54E | sentiment | -0.26 | +0.16 | +0.61 |
| MOSEI, CoMM pipeline | 54E | happy | -0.31 | +0.52 | +0.64 |
| MOSEI, CoMM pipeline | 54E | sad | -0.24 | +0.30 | +0.61 |
| MOSEI, CoMM pipeline | 54E | anger | -0.09 | +0.34 | +0.42 |
| MOSEI, CoMM pipeline | 54E | surprise | -0.42 | +0.07 | +0.54 |
| MOSEI, CoMM pipeline | 54E | disgust | -0.28 | -0.10 | +0.49 |
| MOSEI, CoMM pipeline | 54E | fear | +0.29 | -0.17 | +0.11 |
| MOSEI, CoMM pipeline | A1 | sentiment | -0.64 | +0.53 | +0.72 |
| MOSEI, CoMM pipeline | A1 | happy | -0.49 | +0.67 | +0.48 |
| MOSEI, CoMM pipeline | A1 | sad | -0.27 | +0.55 | +0.39 |
| MOSEI, CoMM pipeline | A1 | anger | -0.39 | +0.70 | +0.21 |
| MOSEI, CoMM pipeline | A1 | surprise | -0.32 | -0.07 | +0.51 |
| MOSEI, CoMM pipeline | A1 | disgust | -0.21 | +0.11 | +0.41 |
| MOSEI, CoMM pipeline | A1 | fear | +0.16 | +0.07 | +0.04 |
| MOSEI, FactorCL pipeline | 54E | sentiment | -0.13 | +0.27 | +0.14 |
| MOSEI, FactorCL pipeline | 54E | happy | -0.44 | +0.57 | +0.43 |
| MOSEI, FactorCL pipeline | 54E | sad | -0.12 | +0.13 | +0.29 |
| MOSEI, FactorCL pipeline | 54E | anger | -0.07 | +0.27 | +0.12 |
| MOSEI, FactorCL pipeline | 54E | surprise | -0.16 | +0.20 | +0.37 |
| MOSEI, FactorCL pipeline | 54E | disgust | -0.05 | -0.04 | +0.28 |
| MOSEI, FactorCL pipeline | 54E | fear | +0.60 | -0.33 | -0.43 |
| MOSEI, FactorCL pipeline | A1 | sentiment | +0.03 | +0.55 | +0.04 |
| MOSEI, FactorCL pipeline | A1 | happy | -0.32 | +0.76 | +0.30 |
| MOSEI, FactorCL pipeline | A1 | sad | -0.15 | +0.24 | +0.50 |
| MOSEI, FactorCL pipeline | A1 | anger | -0.17 | +0.58 | -0.15 |
| MOSEI, FactorCL pipeline | A1 | surprise | -0.35 | -0.01 | +0.47 |
| MOSEI, FactorCL pipeline | A1 | disgust | -0.02 | +0.44 | +0.32 |
| MOSEI, FactorCL pipeline | A1 | fear | +0.17 | +0.45 | -0.23 |
| UR-FUNNY, own pipeline | 54E | humor | -0.29 | +0.32 | +0.30 |
| UR-FUNNY, own pipeline | A1 | humor | +0.00 | -0.06 | +0.23 |
| UR-FUNNY, CoMM pipeline | 54E | humor | -0.32 | +0.22 | +0.74 |
| UR-FUNNY, CoMM pipeline | A1 | humor | -0.07 | -0.01 | +0.06 |
| UR-FUNNY, FactorCL pipeline | 54E | humor | +0.16 | +0.00 | -0.05 |
| UR-FUNNY, FactorCL pipeline | A1 | humor | +0.22 | -0.34 | -0.44 |
| MOSI, CoMM pipeline | 54E | sentiment | -0.68 | +0.45 | +0.72 |
| MOSI, CoMM pipeline | A1 | sentiment | -0.38 | +0.37 | +0.43 |
| MOSI, FactorCL pipeline | 54E | sentiment | +0.03 | -0.21 | -0.17 |
| MOSI, FactorCL pipeline | A1 | sentiment | +0.25 | -0.26 | -0.12 |
| MUsTARD, CoMM pipeline | 54E | sarcasm | -0.05 | -0.01 | +0.00 |
| MUsTARD, CoMM pipeline | A1 | sarcasm | -0.40 | +0.27 | +0.35 |
| MUsTARD, FactorCL pipeline | 54E | sarcasm | +0.36 | -0.36 | -0.35 |
| MUsTARD, FactorCL pipeline | A1 | sarcasm | -0.31 | +0.24 | +0.25 |
