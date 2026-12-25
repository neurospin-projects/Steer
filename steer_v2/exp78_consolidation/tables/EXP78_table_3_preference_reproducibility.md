# Table 3: preference reproducibility

Preferences: R/U1/U2 in percent. Seed columns: best preference on the selection scores of the seed. Rank correlation: mean over pairs of seeds, 16 preferences. *Yes*: at least 0.5 and the landscape is not flat; *no*: below 0.5 and the seeds choose distant preferences.

| Dataset | Task | Labels | Model | Seed 42 | Seed 43 | Seed 44 | V1 consensus | Regional consensus | Rank correlation | Reproducible |
|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | shape | 100 % | A1 | U2 | U2 | U2 | U2 | none (flat) | 1.00 | inconclusive |
| TriFeature | shape | 100 % | 54E | 25/50/25 | 25/25/50 | 25/25/50 | 25/50/25 | 50/25/25 | 0.99 | yes |
| TriFeature | deformation | 100 % | A1 | U2 | 25/0/75 | 50/50/0 | 50/50/0 | 0/50/50 | 0.03 | no |
| TriFeature | deformation | 100 % | 54E | 25/75/0 | U1 | 25/50/25 | 25/75/0 | 25/75/0 | 0.91 | yes |
| TriFeature | texture | 100 % | A1 | U2 | 0/50/50 | 0/50/50 | 0/50/50 | none (flat) | 0.80 | inconclusive |
| TriFeature | texture | 100 % | 54E | 25/0/75 | U2 | 0/25/75 | 25/0/75 | 25/0/75 | 0.95 | yes |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1 | U2 | 0/25/75 | U2 | U2 | U2 | 0.75 | yes |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54E | 50/0/50 | 25/0/75 | 50/0/50 | 50/0/50 | 50/0/50 | 0.92 | yes |
| MM-IMDb | macro F1, 23 genres | 100 % | A1 | 0/25/75 | 0/25/75 | U2 | U2 | U2 | 0.76 | yes |
| MM-IMDb | macro F1, 23 genres | 100 % | 54E | 25/0/75 | 25/0/75 | 0/25/75 | 25/0/75 | 25/0/75 | 0.85 | yes |
| MM-IMDb | mean over genres, AP | 100 % | A1 | U2 | 0/25/75 | 25/0/75 | 25/0/75 | none (disagreement) | 0.94 | yes |
| MM-IMDb | mean over genres, AP | 100 % | 54E | U2 | 25/0/75 | 25/25/50 | 25/25/50 | 25/25/50 | 0.93 | yes |
| AV-MNIST | digit | 100 % | A1 | 75/0/25 | 75/25/0 | 50/0/50 | 75/0/25 | 75/25/0 | 0.64 | yes |
| TriFeature | shape | 5-10 % | A1 | 50/25/25 | R | 75/0/25 | 75/0/25 | R | 0.99 | yes |
| TriFeature | shape | 5-10 % | 54E | R | R | R | R | R | 0.96 | yes |
| TriFeature | deformation | 5-10 % | A1 | 0/25/75 | 0/50/50 | 0/50/50 | 25/0/75 | none (flat) | 0.66 | inconclusive |
| TriFeature | deformation | 5-10 % | 54E | 25/75/0 | 25/75/0 | U1 | 25/75/0 | 25/75/0 | 0.97 | yes |
| TriFeature | texture | 5-10 % | A1 | U1 | U1 | U2 | 0/50/50 | 0/50/50 | 0.92 | yes |
| TriFeature | texture | 5-10 % | 54E | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 0.94 | yes |
| MM-IMDb | mean over genres, AP | 5-10 % | A1 | 25/0/75 | 0/25/75 | U2 | U2 | U2 | 0.99 | yes |
| MM-IMDb | mean over genres, AP | 5-10 % | 54E | 25/25/50 | 50/0/50 | 50/0/50 | 50/0/50 | 25/25/50 | 0.97 | yes |
| AV-MNIST | digit | 5-10 % | A1 | 50/0/50 | 75/0/25 | R | 75/0/25 | 75/0/25 | 0.81 | yes |

## Genres

| Dataset | Task | Labels | Model | Seed 42 | Seed 43 | Seed 44 | V1 consensus | Regional consensus | Rank correlation | Reproducible |
|---|---|---|---|---|---|---|---|---|---|---|
| MM-IMDb | action, AP | 100 % | A1 | U2 | U2 | U2 | U2 | U2 | 0.69 | yes |
| MM-IMDb | action, AP | 100 % | 54E | U2 | 25/0/75 | U2 | 25/25/50 | 25/25/50 | 0.74 | yes |
| MM-IMDb | adventure, AP | 100 % | A1 | 0/50/50 | 50/25/25 | U2 | 50/0/50 | 25/0/75 | 0.33 | no |
| MM-IMDb | adventure, AP | 100 % | 54E | 75/25/0 | 50/0/50 | 0/50/50 | 25/25/50 | 25/25/50 | 0.02 | no |
| MM-IMDb | animation, AP | 100 % | A1 | U2 | 50/0/50 | U2 | 25/0/75 | 0/25/75 | 0.52 | yes |
| MM-IMDb | animation, AP | 100 % | 54E | 25/25/50 | 50/0/50 | 0/50/50 | 25/25/50 | 25/25/50 | 0.75 | yes |
| MM-IMDb | biography, AP | 100 % | A1 | U2 | 0/25/75 | 50/0/50 | 0/25/75 | 25/0/75 | 0.71 | yes |
| MM-IMDb | biography, AP | 100 % | 54E | 0/25/75 | 25/25/50 | 25/0/75 | 25/0/75 | 25/0/75 | 0.76 | yes |
| MM-IMDb | comedy, AP | 100 % | A1 | 25/0/75 | U2 | U2 | U2 | 25/0/75 | 0.92 | yes |
| MM-IMDb | comedy, AP | 100 % | 54E | 50/25/25 | 0/25/75 | 75/0/25 | centroid | 50/25/25 | 0.40 | no |
| MM-IMDb | crime, AP | 100 % | A1 | U2 | 0/25/75 | 0/25/75 | U2 | U2 | 0.64 | yes |
| MM-IMDb | crime, AP | 100 % | 54E | 75/0/25 | 50/0/50 | 50/0/50 | 75/0/25 | 50/0/50 | 0.83 | yes |
| MM-IMDb | documentary, AP | 100 % | A1 | 25/0/75 | U2 | U2 | 25/0/75 | 25/0/75 | 0.90 | yes |
| MM-IMDb | documentary, AP | 100 % | 54E | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 0.95 | yes |
| MM-IMDb | drama, AP | 100 % | A1 | U2 | U1 | U2 | 0/25/75 | 0/25/75 | 0.18 | no |
| MM-IMDb | drama, AP | 100 % | 54E | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | 0.57 | yes |
| MM-IMDb | family, AP | 100 % | A1 | U2 | U2 | U2 | U2 | U2 | 0.73 | yes |
| MM-IMDb | family, AP | 100 % | 54E | U2 | 25/0/75 | U2 | 25/0/75 | 25/0/75 | 0.65 | yes |
| MM-IMDb | fantasy, AP | 100 % | A1 | 0/25/75 | 0/50/50 | 25/0/75 | 0/50/50 | 0/50/50 | 0.09 | no |
| MM-IMDb | fantasy, AP | 100 % | 54E | 0/50/50 | 0/25/75 | 75/0/25 | 0/25/75 | 25/25/50 | 0.14 | no |
| MM-IMDb | film-noir, AP | 100 % | A1 | U2 | 0/25/75 | 0/25/75 | 0/25/75 | U2 | 0.37 | inconclusive |
| MM-IMDb | film-noir, AP | 100 % | 54E | U2 | U2 | U2 | U2 | U2 | 0.14 | inconclusive |
| MM-IMDb | history, AP | 100 % | A1 | 50/25/25 | 0/50/50 | 25/25/50 | 25/25/50 | centroid | -0.01 | no |
| MM-IMDb | history, AP | 100 % | 54E | 50/25/25 | 0/75/25 | U2 | U2 | U2 | -0.07 | no |
| MM-IMDb | horror, AP | 100 % | A1 | 0/50/50 | 0/50/50 | 25/75/0 | 25/25/50 | none (flat) | 0.08 | no |
| MM-IMDb | horror, AP | 100 % | 54E | 75/0/25 | 0/75/25 | 75/0/25 | 50/0/50 | none (flat) | 0.42 | no |
| MM-IMDb | music, AP | 100 % | A1 | U1 | U2 | U2 | 50/50/0 | none (flat) | 0.15 | no |
| MM-IMDb | music, AP | 100 % | 54E | 25/50/25 | 0/50/50 | 0/50/50 | 0/50/50 | 0/50/50 | 0.52 | yes |
| MM-IMDb | musical, AP | 100 % | A1 | 50/50/0 | 25/75/0 | 25/75/0 | 25/75/0 | 50/50/0 | 0.69 | yes |
| MM-IMDb | musical, AP | 100 % | 54E | 25/0/75 | 0/50/50 | 25/25/50 | 0/50/50 | none (disagreement) | 0.21 | no |
| MM-IMDb | mystery, AP | 100 % | A1 | U2 | U2 | U2 | U2 | U2 | 0.85 | yes |
| MM-IMDb | mystery, AP | 100 % | 54E | 50/0/50 | 25/0/75 | centroid | 25/0/75 | 50/0/50 | 0.73 | yes |
| MM-IMDb | romance, AP | 100 % | A1 | U2 | 0/25/75 | 50/0/50 | 25/0/75 | 25/0/75 | 0.90 | yes |
| MM-IMDb | romance, AP | 100 % | 54E | 75/0/25 | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 0.76 | yes |
| MM-IMDb | sci-fi, AP | 100 % | A1 | 0/25/75 | 0/25/75 | 0/25/75 | 0/25/75 | 0/25/75 | 0.88 | yes |
| MM-IMDb | sci-fi, AP | 100 % | 54E | 50/0/50 | 25/0/75 | 25/0/75 | 50/0/50 | 25/25/50 | 0.64 | yes |
| MM-IMDb | short, AP | 100 % | A1 | centroid | U2 | U2 | 50/0/50 | 50/0/50 | 0.41 | no |
| MM-IMDb | short, AP | 100 % | 54E | U2 | 25/0/75 | centroid | U2 | U2 | 0.06 | no |
| MM-IMDb | sport, AP | 100 % | A1 | 25/0/75 | U2 | U1 | 25/0/75 | none (disagreement) | 0.03 | no |
| MM-IMDb | sport, AP | 100 % | 54E | 0/25/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | 0.71 | yes |
| MM-IMDb | thriller, AP | 100 % | A1 | 25/0/75 | 0/25/75 | 25/0/75 | 25/0/75 | 25/0/75 | 0.78 | yes |
| MM-IMDb | thriller, AP | 100 % | 54E | 25/0/75 | 50/0/50 | 25/0/75 | 25/0/75 | 25/0/75 | 0.85 | yes |
| MM-IMDb | war, AP | 100 % | A1 | 25/0/75 | U2 | 50/0/50 | 25/0/75 | 25/0/75 | 0.90 | yes |
| MM-IMDb | war, AP | 100 % | 54E | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | 50/0/50 | 0.74 | yes |
| MM-IMDb | western, AP | 100 % | A1 | 50/25/25 | 50/0/50 | 25/0/75 | 50/0/50 | 25/25/50 | 0.64 | yes |
| MM-IMDb | western, AP | 100 % | 54E | centroid | 0/25/75 | centroid | centroid | centroid | 0.63 | yes |
| MM-IMDb | action, AP | 5-10 % | A1 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 0.74 | yes |
| MM-IMDb | action, AP | 5-10 % | 54E | 75/0/25 | 75/0/25 | 25/25/50 | 50/0/50 | 50/0/50 | 0.65 | yes |
| MM-IMDb | adventure, AP | 5-10 % | A1 | U2 | 25/0/75 | 0/25/75 | U2 | 0/25/75 | 0.82 | yes |
| MM-IMDb | adventure, AP | 5-10 % | 54E | 75/0/25 | 25/25/50 | 25/25/50 | 25/25/50 | 25/25/50 | 0.74 | yes |
| MM-IMDb | animation, AP | 5-10 % | A1 | 75/0/25 | 25/50/25 | 50/0/50 | 50/0/50 | none (flat) | 0.21 | no |
| MM-IMDb | animation, AP | 5-10 % | 54E | R | U2 | 50/0/50 | 75/0/25 | 75/0/25 | 0.74 | yes |
| MM-IMDb | biography, AP | 5-10 % | A1 | U2 | 0/50/50 | U2 | U2 | U2 | 0.91 | yes |
| MM-IMDb | biography, AP | 5-10 % | 54E | 50/0/50 | U2 | 50/0/50 | 25/0/75 | 25/0/75 | 0.90 | yes |
| MM-IMDb | comedy, AP | 5-10 % | A1 | U2 | 50/0/50 | U2 | 25/0/75 | 25/0/75 | 0.76 | yes |
| MM-IMDb | comedy, AP | 5-10 % | 54E | 25/0/75 | 25/25/50 | 50/0/50 | 50/0/50 | 50/0/50 | 0.63 | yes |
| MM-IMDb | crime, AP | 5-10 % | A1 | U2 | U2 | U2 | U2 | U2 | 0.73 | yes |
| MM-IMDb | crime, AP | 5-10 % | 54E | 75/0/25 | 25/25/50 | 0/25/75 | 0/25/75 | 0/25/75 | 0.69 | yes |
| MM-IMDb | documentary, AP | 5-10 % | A1 | U2 | U2 | U2 | U2 | U2 | 0.75 | yes |
| MM-IMDb | documentary, AP | 5-10 % | 54E | 50/0/50 | 50/0/50 | 25/0/75 | 50/0/50 | 50/0/50 | 0.73 | yes |
| MM-IMDb | drama, AP | 5-10 % | A1 | U2 | 25/0/75 | U2 | U2 | U2 | 0.83 | yes |
| MM-IMDb | drama, AP | 5-10 % | 54E | 25/0/75 | R | 25/25/50 | 50/0/50 | 50/0/50 | 0.39 | no |
| MM-IMDb | family, AP | 5-10 % | A1 | 25/0/75 | U2 | 25/0/75 | 25/0/75 | 25/0/75 | 0.94 | yes |
| MM-IMDb | family, AP | 5-10 % | 54E | 25/0/75 | 25/0/75 | 75/0/25 | 75/0/25 | 50/0/50 | 0.89 | yes |
| MM-IMDb | fantasy, AP | 5-10 % | A1 | 0/25/75 | 25/25/50 | U2 | 25/0/75 | 25/25/50 | 0.81 | yes |
| MM-IMDb | fantasy, AP | 5-10 % | 54E | 0/50/50 | 25/25/50 | 0/50/50 | 25/25/50 | 25/25/50 | 0.57 | yes |
| MM-IMDb | history, AP | 5-10 % | A1 | U2 | 0/25/75 | U2 | U2 | U2 | 0.90 | yes |
| MM-IMDb | history, AP | 5-10 % | 54E | centroid | 0/25/75 | 0/25/75 | 25/0/75 | 25/25/50 | 0.36 | no |
| MM-IMDb | horror, AP | 5-10 % | A1 | U2 | U2 | U2 | U2 | U2 | 0.97 | yes |
| MM-IMDb | horror, AP | 5-10 % | 54E | 25/0/75 | 25/25/50 | 50/0/50 | 25/25/50 | 50/0/50 | 0.70 | yes |
| MM-IMDb | music, AP | 5-10 % | A1 | 0/25/75 | 0/25/75 | 25/0/75 | 25/0/75 | 0/25/75 | 0.93 | yes |
| MM-IMDb | music, AP | 5-10 % | 54E | 0/25/75 | U2 | U2 | 0/25/75 | 25/25/50 | 0.84 | yes |
| MM-IMDb | musical, AP | 5-10 % | A1 | 50/0/50 | R | 25/0/75 | R | 25/25/50 | 0.60 | yes |
| MM-IMDb | musical, AP | 5-10 % | 54E | 75/0/25 | 50/0/50 | 0/50/50 | 75/0/25 | 75/0/25 | 0.33 | no |
| MM-IMDb | mystery, AP | 5-10 % | A1 | U2 | U2 | U2 | U2 | U2 | 0.82 | yes |
| MM-IMDb | mystery, AP | 5-10 % | 54E | 0/50/50 | centroid | 25/0/75 | 50/0/50 | 25/25/50 | 0.28 | no |
| MM-IMDb | romance, AP | 5-10 % | A1 | U2 | 0/25/75 | U2 | U2 | U2 | 0.93 | yes |
| MM-IMDb | romance, AP | 5-10 % | 54E | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 25/0/75 | 0.69 | yes |
| MM-IMDb | sci-fi, AP | 5-10 % | A1 | U2 | U2 | 0/25/75 | U2 | U2 | 0.96 | yes |
| MM-IMDb | sci-fi, AP | 5-10 % | 54E | 25/25/50 | 0/25/75 | 0/25/75 | 0/25/75 | 0/25/75 | 0.80 | yes |
| MM-IMDb | thriller, AP | 5-10 % | A1 | U2 | U2 | 25/0/75 | 25/0/75 | 25/0/75 | 0.83 | yes |
| MM-IMDb | thriller, AP | 5-10 % | 54E | 75/0/25 | 75/0/25 | 25/25/50 | 25/25/50 | 25/25/50 | 0.86 | yes |
| MM-IMDb | war, AP | 5-10 % | A1 | U2 | 0/25/75 | 0/25/75 | 0/25/75 | 25/0/75 | 0.94 | yes |
| MM-IMDb | war, AP | 5-10 % | 54E | U2 | 0/25/75 | 50/0/50 | 0/25/75 | 0/25/75 | 0.80 | yes |
