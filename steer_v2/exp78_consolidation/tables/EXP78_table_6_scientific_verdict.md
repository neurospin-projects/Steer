# Table 6: the three criteria

Better or worse needs the 95 % interval and the three seeds on the same side; otherwise level. *Yes* against FactorCL and CoMM: better than each one that was run.

| Dataset | Task | Labels | Model | Steering exists | Preference reproducible | Beats FactorCL and CoMM | Beats strongest baseline | minus FactorCL | minus CoMM | minus strongest | minus P, four heads | minus A1 | minus 54E |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TriFeature | shape | 100 % | A1 | no | inconclusive | yes | level (P) | +0.3 [+0.1, +0.4] better | +0.4 [+0.3, +0.6] better | -0.0 [-0.1, +0.0] level | -0.0 [-0.1, +0.0] level | – | +0.0 [-0.0, +0.0] level |
| TriFeature | shape | 100 % | 54E | yes | yes | yes | level (P) | +0.3 [+0.1, +0.4] better | +0.4 [+0.3, +0.6] better | -0.0 [-0.1, +0.0] level | -0.0 [-0.1, +0.0] level | +0.0 [-0.0, +0.0] level | – |
| TriFeature | deformation | 100 % | A1 | yes | no | yes | level (P) | +23.2 [+21.9, +24.4] better | +23.8 [+22.5, +25.2] better | -0.6 [-1.4, +0.3] level | -0.6 [-1.4, +0.3] level | – | -3.1 [-4.1, -2.2] worse |
| TriFeature | deformation | 100 % | 54E | yes | yes | yes | yes (P) | +26.3 [+24.9, +27.7] better | +26.9 [+25.6, +28.1] better | +2.5 [+1.6, +3.4] better | +2.5 [+1.6, +3.4] better | +3.1 [+2.2, +4.1] better | – |
| TriFeature | texture | 100 % | A1 | yes | inconclusive | level | no (SimCLR) | +1.9 [+0.7, +3.1] level | +0.1 [-1.2, +1.4] level | -5.1 [-6.3, -4.0] worse | +5.9 [+4.8, +7.0] better | – | -2.4 [-3.4, -1.3] worse |
| TriFeature | texture | 100 % | 54E | yes | yes | level | level (SimCLR) | +4.3 [+3.0, +5.4] better | +2.5 [+1.3, +3.7] level | -2.7 [-4.0, -1.6] level | +8.3 [+7.1, +9.5] better | +2.4 [+1.3, +3.4] better | – |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1 | yes | yes | level | no (SimCLR) | +0.2 [-0.1, +0.5] level | +0.4 [+0.1, +0.7] better | -0.7 [-1.0, -0.4] worse | +0.8 [+0.4, +1.0] better | – | -0.2 [-0.5, +0.1] level |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54E | yes | yes | yes | no (SimCLR) | +0.4 [+0.0, +0.7] better | +0.6 [+0.2, +0.9] better | -0.5 [-0.8, -0.1] worse | +1.0 [+0.6, +1.3] better | +0.2 [-0.1, +0.5] level | – |
| MM-IMDb | macro F1, 23 genres | 100 % | A1 | yes | yes | yes | no (SimCLR) | +0.9 [+0.3, +1.5] better | +0.8 [+0.2, +1.3] better | -1.5 [-2.0, -1.0] worse | +0.7 [+0.2, +1.1] better | – | -0.3 [-0.7, +0.2] level |
| MM-IMDb | macro F1, 23 genres | 100 % | 54E | yes | yes | yes | no (SimCLR) | +1.2 [+0.6, +1.8] better | +1.1 [+0.5, +1.7] better | -1.2 [-1.7, -0.7] worse | +1.0 [+0.4, +1.5] better | +0.3 [-0.2, +0.7] level | – |
| MM-IMDb | mean over genres, AP | 100 % | A1 | yes | yes | no | no (SimCLR) | -0.8 [-1.4, -0.3] worse | +0.1 [-0.4, +0.5] level | -1.2 [-1.8, -0.6] worse | +1.2 [+0.9, +1.5] better | – | +0.2 [-0.1, +0.5] level |
| MM-IMDb | mean over genres, AP | 100 % | 54E | yes | yes | no | no (SimCLR) | -1.0 [-1.7, -0.4] worse | -0.1 [-0.6, +0.3] level | -1.4 [-2.2, -0.7] worse | +0.9 [+0.7, +1.2] better | -0.2 [-0.5, +0.1] level | – |
| AV-MNIST | digit | 100 % | A1 | inconclusive | yes | level | level (P) | +0.2 [-0.2, +0.7] level | +5.4 [+4.7, +6.1] better | +0.1 [-0.3, +0.4] level | +0.1 [-0.3, +0.4] level | – | – |
| TriFeature | shape | 5-10 % | A1 | yes | yes | yes | level (CLIP-style) | +0.9 [+0.7, +1.1] better | +9.6 [+9.1, +10.1] better | +0.0 [-0.0, +0.0] level | +0.0 [+0.0, +0.0] better | – | -0.0 [-0.0, +0.0] level |
| TriFeature | shape | 5-10 % | 54E | yes | yes | yes | level (CLIP-style) | +0.9 [+0.7, +1.1] better | +9.6 [+9.1, +10.2] better | +0.0 [+0.0, +0.0] level | +0.0 [+0.0, +0.1] better | +0.0 [-0.0, +0.0] level | – |
| TriFeature | deformation | 5-10 % | A1 | yes | inconclusive | yes | yes (P) | +34.8 [+33.8, +35.6] better | +32.4 [+31.5, +33.3] better | +2.0 [+1.6, +2.5] better | +2.0 [+1.6, +2.5] better | – | -4.7 [-5.2, -4.2] worse |
| TriFeature | deformation | 5-10 % | 54E | yes | yes | yes | yes (P) | +39.5 [+38.5, +40.4] better | +37.1 [+36.2, +38.0] better | +6.7 [+6.1, +7.3] better | +6.7 [+6.1, +7.3] better | +4.7 [+4.2, +5.2] better | – |
| TriFeature | texture | 5-10 % | A1 | yes | yes | no | no (SimCLR) | -11.8 [-12.4, -11.2] worse | -6.3 [-7.0, -5.6] worse | -12.7 [-13.4, -12.0] worse | +4.1 [+3.7, +4.5] better | – | -14.1 [-14.7, -13.5] worse |
| TriFeature | texture | 5-10 % | 54E | yes | yes | level | level (SimCLR) | +2.3 [+1.6, +2.9] level | +7.8 [+7.1, +8.5] better | +1.4 [+0.6, +2.1] level | +18.2 [+17.5, +18.8] better | +14.1 [+13.5, +14.7] better | – |
| MM-IMDb | mean over genres, AP | 5-10 % | A1 | yes | yes | level | level (CLIP-style) | -0.1 [-0.7, +0.7] level | +0.1 [-0.4, +0.5] level | -0.3 [-0.9, +0.3] level | +1.5 [+1.0, +2.0] better | – | +0.2 [-0.1, +0.6] level |
| MM-IMDb | mean over genres, AP | 5-10 % | 54E | yes | yes | level | no (CLIP-style) | -0.3 [-1.1, +0.6] level | -0.2 [-0.7, +0.3] level | -0.5 [-0.9, -0.0] worse | +1.3 [+0.8, +1.8] better | -0.2 [-0.6, +0.1] level | – |
| AV-MNIST | digit | 5-10 % | A1 | yes | yes | yes | no (CLIP-style) | +0.5 [+0.1, +0.9] better | +5.2 [+4.8, +5.7] better | -0.7 [-1.0, -0.4] worse | +0.3 [+0.0, +0.5] better | – | – |

## Genres

| Dataset | Task | Labels | Model | Steering exists | Preference reproducible | Beats FactorCL and CoMM | Beats strongest baseline | minus FactorCL | minus CoMM | minus strongest | minus P, four heads | minus A1 | minus 54E |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MM-IMDb | action, AP | 100 % | A1 | yes | yes | no | no (FactorCL) | -2.0 [-3.1, -0.9] worse | -0.2 [-1.3, +0.9] level | -2.0 [-3.1, -0.9] worse | +1.0 [+0.3, +1.8] better | – | +0.4 [-0.3, +1.1] level |
| MM-IMDb | action, AP | 100 % | 54E | yes | yes | no | no (FactorCL) | -2.4 [-3.5, -1.4] worse | -0.6 [-1.7, +0.5] level | -2.4 [-3.5, -1.4] worse | +0.7 [-0.2, +1.5] level | -0.4 [-1.1, +0.3] level | – |
| MM-IMDb | adventure, AP | 100 % | A1 | inconclusive | no | no | no (FactorCL) | -1.9 [-3.4, -0.5] worse | -1.1 [-2.5, +0.4] level | -1.9 [-3.4, -0.5] worse | -0.4 [-1.3, +0.5] level | – | -1.0 [-1.8, -0.1] worse |
| MM-IMDb | adventure, AP | 100 % | 54E | yes | no | level | level (FactorCL) | -0.9 [-2.3, +0.4] level | -0.1 [-1.4, +1.3] level | -0.9 [-2.3, +0.4] level | +0.6 [-0.4, +1.5] level | +1.0 [+0.1, +1.8] better | – |
| MM-IMDb | animation, AP | 100 % | A1 | yes | yes | no | level (input features) | -2.0 [-3.5, -0.4] worse | +1.3 [-0.1, +2.9] level | -2.2 [-4.4, +0.1] level | +1.2 [+0.2, +2.3] better | – | +0.7 [-0.2, +1.7] level |
| MM-IMDb | animation, AP | 100 % | 54E | yes | yes | no | no (input features) | -2.7 [-4.5, -1.0] worse | +0.6 [-1.0, +2.3] level | -2.9 [-5.3, -0.5] worse | +0.5 [-0.9, +1.9] level | -0.7 [-1.7, +0.2] level | – |
| MM-IMDb | biography, AP | 100 % | A1 | yes | yes | level | no (SimCLR) | -2.3 [-4.9, +0.3] level | +1.5 [-1.2, +4.3] level | -4.6 [-6.7, -2.3] worse | +1.7 [+0.3, +3.2] better | – | +1.0 [-0.3, +2.3] level |
| MM-IMDb | biography, AP | 100 % | 54E | yes | yes | no | no (SimCLR) | -3.3 [-5.9, -0.7] worse | +0.5 [-2.1, +3.0] level | -5.6 [-7.8, -3.0] worse | +0.7 [-0.6, +2.3] level | -1.0 [-2.3, +0.3] level | – |
| MM-IMDb | comedy, AP | 100 % | A1 | yes | yes | level | level (FactorCL) | -0.3 [-0.8, +0.2] level | +0.7 [+0.1, +1.2] better | -0.3 [-0.8, +0.2] level | +0.7 [+0.3, +1.1] better | – | +0.4 [+0.1, +0.8] better |
| MM-IMDb | comedy, AP | 100 % | 54E | yes | no | no | no (FactorCL) | -0.8 [-1.3, -0.3] worse | +0.2 [-0.4, +0.8] level | -0.8 [-1.3, -0.3] worse | +0.3 [-0.2, +0.7] level | -0.4 [-0.8, -0.1] worse | – |
| MM-IMDb | crime, AP | 100 % | A1 | yes | yes | level | level (SimCLR) | -0.4 [-1.5, +0.6] level | +0.6 [-0.5, +1.6] level | -1.1 [-2.0, -0.2] level | +1.8 [+1.0, +2.6] better | – | +0.6 [-0.1, +1.3] level |
| MM-IMDb | crime, AP | 100 % | 54E | yes | yes | level | no (SimCLR) | -1.0 [-2.1, +0.1] level | -0.0 [-1.0, +1.0] level | -1.6 [-2.6, -0.7] worse | +1.2 [+0.4, +2.0] level | -0.6 [-1.3, +0.1] level | – |
| MM-IMDb | documentary, AP | 100 % | A1 | yes | yes | level | no (SimCLR) | -0.1 [-1.6, +1.5] level | +2.1 [+0.4, +3.8] better | -2.5 [-3.7, -1.3] worse | +2.6 [+1.4, +3.6] better | – | +0.0 [-0.9, +0.9] level |
| MM-IMDb | documentary, AP | 100 % | 54E | yes | yes | level | no (SimCLR) | -0.1 [-1.7, +1.5] level | +2.1 [+0.3, +4.0] better | -2.5 [-3.9, -1.1] worse | +2.5 [+1.3, +3.7] better | -0.0 [-0.9, +0.9] level | – |
| MM-IMDb | drama, AP | 100 % | A1 | yes | no | level | level (FactorCL) | -0.3 [-0.8, +0.2] level | +0.5 [+0.0, +1.0] better | -0.3 [-0.8, +0.2] level | +0.9 [+0.5, +1.2] better | – | +0.3 [+0.0, +0.6] better |
| MM-IMDb | drama, AP | 100 % | 54E | yes | yes | no | no (FactorCL) | -0.6 [-1.1, -0.1] worse | +0.2 [-0.3, +0.7] level | -0.6 [-1.1, -0.1] worse | +0.6 [+0.2, +0.9] better | -0.3 [-0.6, -0.0] worse | – |
| MM-IMDb | family, AP | 100 % | A1 | inconclusive | yes | no | no (input features) | -1.7 [-3.0, -0.2] worse | -0.5 [-2.0, +0.9] level | -2.0 [-3.8, -0.2] worse | +1.1 [+0.1, +2.0] better | – | +0.5 [-0.2, +1.2] level |
| MM-IMDb | family, AP | 100 % | 54E | yes | yes | no | no (input features) | -2.2 [-3.6, -0.6] worse | -1.1 [-2.5, +0.4] level | -2.6 [-4.4, -0.8] worse | +0.5 [-0.5, +1.7] level | -0.5 [-1.2, +0.2] level | – |
| MM-IMDb | fantasy, AP | 100 % | A1 | yes | no | level | level (FactorCL) | -1.5 [-3.1, +0.2] level | -0.6 [-2.2, +1.3] level | -1.5 [-3.1, +0.2] level | +1.4 [+0.3, +2.5] better | – | +0.6 [-0.4, +1.8] level |
| MM-IMDb | fantasy, AP | 100 % | 54E | yes | no | no | no (FactorCL) | -2.2 [-3.7, -0.5] worse | -1.2 [-2.7, +0.3] level | -2.2 [-3.7, -0.5] worse | +0.8 [-0.5, +1.9] level | -0.6 [-1.8, +0.4] level | – |
| MM-IMDb | film-noir, AP | 100 % | A1 | inconclusive | inconclusive | no | no (FactorCL) | -6.1 [-11.1, -0.4] worse | -0.7 [-5.3, +4.2] level | -6.1 [-11.1, -0.4] worse | +0.8 [-2.1, +4.1] level | – | +2.1 [-1.5, +5.9] level |
| MM-IMDb | film-noir, AP | 100 % | 54E | no | inconclusive | no | no (FactorCL) | -8.2 [-12.8, -3.4] worse | -2.8 [-6.8, +1.4] level | -8.2 [-12.8, -3.4] worse | -1.4 [-4.5, +1.9] level | -2.1 [-5.9, +1.5] level | – |
| MM-IMDb | history, AP | 100 % | A1 | inconclusive | no | no | no (SimCLR) | -1.5 [-4.2, +1.5] level | -3.5 [-6.0, -0.4] worse | -5.6 [-8.3, -2.3] worse | +0.2 [-1.0, +1.5] level | – | -0.0 [-1.5, +1.8] level |
| MM-IMDb | history, AP | 100 % | 54E | inconclusive | no | level | no (SimCLR) | -1.5 [-4.0, +1.1] level | -3.5 [-6.0, -1.0] level | -5.6 [-8.1, -3.1] worse | +0.2 [-1.5, +1.7] level | +0.0 [-1.8, +1.5] level | – |
| MM-IMDb | horror, AP | 100 % | A1 | no | no | level | level (FactorCL) | -0.6 [-1.7, +0.4] level | +0.0 [-1.1, +1.2] level | -0.6 [-1.7, +0.4] level | +0.3 [-0.3, +0.8] level | – | -0.2 [-0.9, +0.3] level |
| MM-IMDb | horror, AP | 100 % | 54E | yes | no | level | level (FactorCL) | -0.4 [-1.4, +0.5] level | +0.3 [-0.6, +1.2] level | -0.4 [-1.4, +0.5] level | +0.5 [-0.2, +1.2] level | +0.2 [-0.3, +0.9] level | – |
| MM-IMDb | music, AP | 100 % | A1 | no | no | no | no (P) | -0.8 [-3.7, +2.0] level | -3.1 [-5.6, -0.5] worse | -3.5 [-5.1, -1.7] worse | +0.2 [-1.4, +1.7] level | – | -0.7 [-2.2, +0.8] level |
| MM-IMDb | music, AP | 100 % | 54E | yes | yes | level | no (P) | -0.2 [-3.0, +2.8] level | -2.4 [-4.9, +0.2] level | -2.8 [-4.2, -1.1] worse | +0.9 [-0.5, +2.4] level | +0.7 [-0.8, +2.2] level | – |
| MM-IMDb | musical, AP | 100 % | A1 | no | yes | level | no (CLIP-style) | -2.7 [-5.6, +0.3] level | -0.3 [-2.8, +2.2] level | -3.8 [-6.1, -1.7] worse | -1.0 [-2.6, +0.4] level | – | -1.5 [-3.1, +0.2] level |
| MM-IMDb | musical, AP | 100 % | 54E | inconclusive | no | level | level (CLIP-style) | -1.2 [-3.9, +1.6] level | +1.2 [-1.0, +3.3] level | -2.3 [-4.2, -0.4] level | +0.5 [-1.4, +2.3] level | +1.5 [-0.2, +3.1] level | – |
| MM-IMDb | mystery, AP | 100 % | A1 | yes | yes | level | no (SimCLR) | +2.0 [+0.0, +4.0] better | -0.4 [-2.1, +1.3] level | -1.9 [-3.4, -0.2] worse | -0.1 [-1.4, +1.2] level | – | +0.3 [-0.7, +1.4] level |
| MM-IMDb | mystery, AP | 100 % | 54E | yes | yes | level | no (SimCLR) | +1.8 [-0.4, +3.7] level | -0.7 [-2.4, +1.0] level | -2.2 [-3.8, -0.4] worse | -0.4 [-1.8, +0.9] level | -0.3 [-1.4, +0.7] level | – |
| MM-IMDb | romance, AP | 100 % | A1 | yes | yes | level | level (SimCLR) | -0.5 [-1.4, +0.5] level | -0.3 [-1.3, +0.7] level | -0.6 [-1.4, +0.2] level | +1.3 [+0.7, +2.0] better | – | -0.4 [-0.9, +0.1] level |
| MM-IMDb | romance, AP | 100 % | 54E | yes | yes | level | level (SimCLR) | -0.1 [-0.9, +0.8] level | +0.1 [-0.8, +1.0] level | -0.3 [-1.0, +0.5] level | +1.7 [+1.0, +2.4] better | +0.4 [-0.1, +0.9] level | – |
| MM-IMDb | sci-fi, AP | 100 % | A1 | yes | yes | level | level (CLIP-style) | +0.3 [-1.1, +1.7] level | +2.0 [+0.6, +3.4] better | -0.5 [-1.7, +0.8] level | +1.7 [+0.7, +2.6] better | – | +0.4 [-0.3, +1.1] level |
| MM-IMDb | sci-fi, AP | 100 % | 54E | yes | yes | level | level (CLIP-style) | -0.1 [-1.5, +1.1] level | +1.5 [+0.2, +2.9] level | -0.9 [-2.0, +0.2] level | +1.2 [+0.2, +2.3] better | -0.4 [-1.1, +0.3] level | – |
| MM-IMDb | short, AP | 100 % | A1 | yes | no | level | no (input features) | -2.4 [-6.3, +1.4] level | +0.9 [-2.8, +4.7] level | -6.6 [-12.8, -0.0] worse | +1.7 [-0.5, +3.5] level | – | +2.2 [-0.6, +5.2] level |
| MM-IMDb | short, AP | 100 % | 54E | inconclusive | no | no | no (input features) | -4.6 [-8.7, -0.8] worse | -1.3 [-4.7, +2.0] level | -8.8 [-14.5, -3.1] worse | -0.5 [-4.3, +2.4] level | -2.2 [-5.2, +0.6] level | – |
| MM-IMDb | sport, AP | 100 % | A1 | yes | no | level | no (P) | +0.0 [-2.7, +3.0] level | -1.2 [-3.5, +0.9] level | -4.1 [-6.0, -2.4] worse | +0.4 [-1.1, +1.9] level | – | -1.5 [-2.6, -0.3] level |
| MM-IMDb | sport, AP | 100 % | 54E | yes | yes | level | no (P) | +1.5 [-1.4, +4.3] level | +0.2 [-2.1, +2.4] level | -2.7 [-4.3, -1.0] worse | +1.9 [+0.4, +3.4] better | +1.5 [+0.3, +2.6] level | – |
| MM-IMDb | thriller, AP | 100 % | A1 | yes | yes | level | level (SimCLR) | -0.5 [-1.4, +0.5] level | -0.1 [-1.0, +0.9] level | -0.6 [-1.5, +0.2] level | +1.4 [+0.7, +2.0] better | – | +0.1 [-0.5, +0.7] level |
| MM-IMDb | thriller, AP | 100 % | 54E | yes | yes | level | level (SimCLR) | -0.5 [-1.5, +0.4] level | -0.2 [-1.1, +0.7] level | -0.7 [-1.5, +0.1] level | +1.3 [+0.6, +2.1] better | -0.1 [-0.7, +0.5] level | – |
| MM-IMDb | war, AP | 100 % | A1 | yes | yes | level | no (SimCLR) | -0.7 [-2.7, +1.4] level | -0.8 [-2.7, +1.2] level | -2.9 [-4.4, -1.2] worse | +1.1 [-0.0, +2.4] level | – | +1.0 [-0.2, +2.2] level |
| MM-IMDb | war, AP | 100 % | 54E | yes | yes | level | no (SimCLR) | -1.7 [-3.8, +0.3] level | -1.8 [-3.8, +0.3] level | -3.9 [-5.4, -2.5] worse | +0.1 [-1.4, +1.5] level | -1.0 [-2.2, +0.2] level | – |
| MM-IMDb | western, AP | 100 % | A1 | yes | yes | no | no (P) | -0.1 [-1.9, +1.8] level | -2.0 [-3.9, -0.1] worse | -2.4 [-3.8, -1.1] worse | -0.3 [-1.3, +0.6] level | – | +0.2 [-0.8, +1.3] level |
| MM-IMDb | western, AP | 100 % | 54E | yes | yes | no | no (P) | -0.3 [-2.1, +1.4] level | -2.2 [-4.2, -0.4] worse | -2.6 [-4.0, -1.4] worse | -0.5 [-1.8, +0.7] level | -0.2 [-1.3, +0.8] level | – |
| MM-IMDb | action, AP | 5-10 % | A1 | yes | yes | no | no (FactorCL) | -1.3 [-2.5, -0.1] worse | +1.0 [-0.1, +2.2] level | -1.3 [-2.5, -0.1] worse | +0.8 [+0.2, +1.5] better | – | +0.4 [-0.3, +1.2] level |
| MM-IMDb | action, AP | 5-10 % | 54E | yes | yes | no | no (FactorCL) | -1.7 [-2.8, -0.6] worse | +0.6 [-0.6, +1.7] level | -1.7 [-2.8, -0.6] worse | +0.4 [-0.4, +1.2] level | -0.4 [-1.2, +0.3] level | – |
| MM-IMDb | adventure, AP | 5-10 % | A1 | inconclusive | yes | level | level (FactorCL) | -1.4 [-2.8, +0.1] level | +0.1 [-1.2, +1.5] level | -1.4 [-2.8, +0.1] level | +0.1 [-0.7, +0.8] level | – | -0.3 [-1.1, +0.5] level |
| MM-IMDb | adventure, AP | 5-10 % | 54E | yes | yes | level | level (FactorCL) | -1.1 [-2.5, +0.4] level | +0.4 [-1.0, +2.0] level | -1.1 [-2.5, +0.4] level | +0.4 [-0.4, +1.2] level | +0.3 [-0.5, +1.1] level | – |
| MM-IMDb | animation, AP | 5-10 % | A1 | inconclusive | no | no | no (P) | -1.8 [-3.5, -0.3] worse | +1.7 [+0.1, +3.5] better | -3.0 [-4.2, -1.8] worse | +0.9 [-0.0, +1.8] level | – | +0.4 [-0.6, +1.4] level |
| MM-IMDb | animation, AP | 5-10 % | 54E | yes | yes | no | no (P) | -2.3 [-4.0, -0.6] worse | +1.3 [-0.2, +2.9] level | -3.4 [-4.7, -2.1] worse | +0.4 [-0.7, +1.5] level | -0.4 [-1.4, +0.6] level | – |
| MM-IMDb | biography, AP | 5-10 % | A1 | yes | yes | no | no (SimCLR) | -2.0 [-3.6, -0.5] worse | -0.2 [-1.7, +1.3] level | -4.0 [-5.4, -2.7] worse | +1.6 [+0.6, +2.4] level | – | +0.4 [-0.5, +1.2] level |
| MM-IMDb | biography, AP | 5-10 % | 54E | yes | yes | no | no (SimCLR) | -2.4 [-4.0, -0.8] worse | -0.5 [-2.0, +0.9] level | -4.4 [-5.7, -3.0] worse | +1.2 [+0.2, +2.1] better | -0.4 [-1.2, +0.5] level | – |
| MM-IMDb | comedy, AP | 5-10 % | A1 | yes | yes | level | level (input features) | -0.3 [-0.8, +0.3] level | +0.1 [-0.5, +0.7] level | -0.4 [-1.2, +0.4] level | +1.4 [+1.0, +1.9] better | – | -0.3 [-0.7, +0.1] level |
| MM-IMDb | comedy, AP | 5-10 % | 54E | yes | yes | level | level (input features) | +0.0 [-0.6, +0.6] level | +0.4 [-0.2, +1.0] level | -0.1 [-0.9, +0.8] level | +1.8 [+1.3, +2.2] better | +0.3 [-0.1, +0.7] level | – |
| MM-IMDb | crime, AP | 5-10 % | A1 | yes | yes | no | no (CoMM) | +0.7 [-0.3, +1.7] level | -1.4 [-2.3, -0.3] worse | -1.4 [-2.3, -0.3] worse | +2.4 [+1.8, +3.1] better | – | +0.7 [+0.1, +1.3] level |
| MM-IMDb | crime, AP | 5-10 % | 54E | yes | yes | no | no (CoMM) | -0.0 [-1.1, +1.1] level | -2.1 [-3.2, -1.1] worse | -2.1 [-3.2, -1.1] worse | +1.7 [+1.0, +2.5] better | -0.7 [-1.3, -0.1] level | – |
| MM-IMDb | documentary, AP | 5-10 % | A1 | yes | yes | no | no (SimCLR) | -1.6 [-3.2, -0.1] worse | +1.8 [+0.3, +3.2] level | -2.6 [-4.0, -1.1] worse | +3.5 [+2.4, +4.4] better | – | +1.0 [+0.2, +1.9] better |
| MM-IMDb | documentary, AP | 5-10 % | 54E | yes | yes | no | no (SimCLR) | -2.6 [-4.1, -1.0] worse | +0.8 [-0.8, +2.4] level | -3.5 [-4.9, -2.0] worse | +2.5 [+1.4, +3.6] better | -1.0 [-1.9, -0.2] worse | – |
| MM-IMDb | drama, AP | 5-10 % | A1 | yes | yes | level | level (CoMM) | +0.1 [-0.4, +0.6] level | -0.2 [-0.7, +0.3] level | -0.2 [-0.7, +0.3] level | +0.7 [+0.4, +1.0] better | – | -0.2 [-0.5, +0.1] level |
| MM-IMDb | drama, AP | 5-10 % | 54E | yes | no | level | level (CoMM) | +0.2 [-0.2, +0.7] level | -0.0 [-0.5, +0.4] level | -0.0 [-0.5, +0.4] level | +0.9 [+0.6, +1.2] better | +0.2 [-0.1, +0.5] level | – |
| MM-IMDb | family, AP | 5-10 % | A1 | yes | yes | level | level (FactorCL) | -1.3 [-2.6, +0.2] level | +0.1 [-1.3, +1.4] level | -1.3 [-2.6, +0.2] level | +1.2 [+0.4, +2.2] better | – | +0.4 [-0.4, +1.3] level |
| MM-IMDb | family, AP | 5-10 % | 54E | yes | yes | no | no (FactorCL) | -1.7 [-3.0, -0.4] worse | -0.4 [-1.8, +0.8] level | -1.7 [-3.0, -0.4] worse | +0.8 [-0.1, +1.7] level | -0.4 [-1.3, +0.4] level | – |
| MM-IMDb | fantasy, AP | 5-10 % | A1 | yes | yes | level | level (FactorCL) | -1.1 [-2.8, +0.9] level | +0.4 [-1.2, +2.4] level | -1.1 [-2.8, +0.9] level | +1.6 [+0.8, +2.4] better | – | -0.1 [-0.8, +0.7] level |
| MM-IMDb | fantasy, AP | 5-10 % | 54E | yes | yes | level | level (FactorCL) | -1.0 [-2.7, +0.9] level | +0.5 [-0.9, +2.2] level | -1.0 [-2.7, +0.9] level | +1.7 [+0.7, +2.7] better | +0.1 [-0.7, +0.8] level | – |
| MM-IMDb | history, AP | 5-10 % | A1 | yes | yes | level | level (SimCLR) | -0.9 [-3.0, +1.1] level | -0.9 [-2.4, +1.1] level | -1.5 [-3.3, +0.4] level | +2.3 [+1.3, +3.4] better | – | +2.5 [+1.6, +3.6] better |
| MM-IMDb | history, AP | 5-10 % | 54E | yes | no | no | no (SimCLR) | -3.5 [-5.3, -1.6] worse | -3.4 [-4.9, -1.6] worse | -4.1 [-6.0, -2.2] worse | -0.2 [-1.3, +0.7] level | -2.5 [-3.6, -1.6] worse | – |
| MM-IMDb | horror, AP | 5-10 % | A1 | inconclusive | yes | level | level (CLIP-style) | +0.5 [-0.6, +1.6] level | +0.8 [-0.2, +2.0] level | +0.1 [-0.8, +1.2] level | +0.0 [-0.7, +0.7] level | – | +0.0 [-0.7, +0.7] level |
| MM-IMDb | horror, AP | 5-10 % | 54E | yes | yes | level | level (CLIP-style) | +0.5 [-0.6, +1.6] level | +0.8 [-0.4, +2.0] level | +0.1 [-0.7, +1.0] level | -0.0 [-0.7, +0.8] level | -0.0 [-0.7, +0.7] level | – |
| MM-IMDb | music, AP | 5-10 % | A1 | yes | yes | level | no (CLIP-style) | +2.5 [+0.0, +5.0] better | -1.8 [-4.0, +0.6] level | -3.9 [-6.2, -1.4] worse | +2.9 [+1.5, +4.2] better | – | -1.2 [-2.5, +0.2] level |
| MM-IMDb | music, AP | 5-10 % | 54E | yes | yes | level | level (CLIP-style) | +3.8 [+1.4, +6.2] better | -0.5 [-2.8, +1.7] level | -2.7 [-4.8, -0.6] level | +4.2 [+2.6, +5.6] better | +1.2 [-0.2, +2.5] level | – |
| MM-IMDb | musical, AP | 5-10 % | A1 | inconclusive | yes | level | level (CLIP-style) | +0.2 [-1.9, +2.7] level | -0.1 [-2.2, +2.2] level | -1.5 [-3.2, +0.2] level | -0.3 [-1.4, +0.7] level | – | +0.2 [-0.8, +1.3] level |
| MM-IMDb | musical, AP | 5-10 % | 54E | no | no | level | no (CLIP-style) | +0.0 [-2.2, +2.4] level | -0.3 [-2.3, +1.9] level | -1.7 [-3.2, -0.0] worse | -0.5 [-1.9, +0.7] level | -0.2 [-1.3, +0.8] level | – |
| MM-IMDb | mystery, AP | 5-10 % | A1 | yes | yes | no | no (CoMM) | +2.7 [+1.3, +4.0] better | -1.5 [-2.9, -0.3] worse | -1.5 [-2.9, -0.3] worse | +0.7 [-0.2, +1.6] level | – | -0.3 [-1.0, +0.4] level |
| MM-IMDb | mystery, AP | 5-10 % | 54E | yes | no | no | no (CoMM) | +3.0 [+1.7, +4.3] better | -1.2 [-2.5, -0.0] worse | -1.2 [-2.5, -0.0] worse | +1.0 [+0.0, +1.9] better | +0.3 [-0.4, +1.0] level | – |
| MM-IMDb | romance, AP | 5-10 % | A1 | yes | yes | no | no (CoMM) | +0.1 [-0.8, +1.1] level | -1.1 [-2.0, -0.3] worse | -1.1 [-2.0, -0.3] worse | +1.0 [+0.4, +1.6] better | – | -1.2 [-1.8, -0.6] worse |
| MM-IMDb | romance, AP | 5-10 % | 54E | yes | yes | level | level (CoMM) | +1.3 [+0.4, +2.3] better | +0.1 [-0.8, +1.0] level | +0.1 [-0.8, +1.0] level | +2.2 [+1.5, +3.0] better | +1.2 [+0.6, +1.8] better | – |
| MM-IMDb | sci-fi, AP | 5-10 % | A1 | yes | yes | yes | level (CLIP-style) | +1.9 [+0.3, +3.4] better | +2.5 [+1.3, +3.9] better | -0.3 [-1.4, +0.9] level | +2.4 [+1.4, +3.3] better | – | +1.0 [+0.3, +1.8] better |
| MM-IMDb | sci-fi, AP | 5-10 % | 54E | yes | yes | level | level (CLIP-style) | +0.8 [-0.7, +2.3] level | +1.5 [+0.2, +2.8] better | -1.3 [-2.5, -0.2] level | +1.4 [+0.3, +2.3] better | -1.0 [-1.8, -0.3] worse | – |
| MM-IMDb | thriller, AP | 5-10 % | A1 | yes | yes | level | level (CoMM) | +0.3 [-0.8, +1.3] level | -0.4 [-1.4, +0.6] level | -0.4 [-1.4, +0.6] level | +2.1 [+1.4, +2.7] better | – | +0.5 [-0.1, +1.1] level |
| MM-IMDb | thriller, AP | 5-10 % | 54E | yes | yes | level | level (CoMM) | -0.2 [-1.2, +0.8] level | -0.8 [-1.8, +0.2] level | -0.8 [-1.8, +0.2] level | +1.6 [+1.0, +2.3] better | -0.5 [-1.1, +0.1] level | – |
| MM-IMDb | war, AP | 5-10 % | A1 | yes | yes | level | no (SimCLR) | +2.2 [+0.1, +4.3] better | +0.7 [-1.1, +2.4] level | -2.0 [-3.6, -0.4] worse | +3.2 [+2.1, +4.3] better | – | +0.4 [-0.4, +1.2] level |
| MM-IMDb | war, AP | 5-10 % | 54E | yes | yes | level | no (SimCLR) | +1.8 [-0.2, +3.8] level | +0.3 [-1.3, +2.0] level | -2.4 [-4.0, -0.9] worse | +2.8 [+1.7, +4.0] better | -0.4 [-1.2, +0.4] level | – |
