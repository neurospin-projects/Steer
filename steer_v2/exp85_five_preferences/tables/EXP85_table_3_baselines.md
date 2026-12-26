# Exp85, table 3: against P and the baselines

Selected preference on the four heads minus the baseline on its own best representation.

| Dataset, pipeline | Task | Labels | Model | Baseline | Difference | Verdict |
|---|---|---|---|---|---|---|
| TriFeature | shape | 100 % | A1 | P, four heads | -0.0 [-0.1, +0.0] | level |
| TriFeature | shape | 100 % | A1 | P | -0.0 [-0.1, +0.0] | level |
| TriFeature | shape | 100 % | A1 | SimCLR | +1.1 [+0.9, +1.3] | better |
| TriFeature | shape | 100 % | A1 | CoMM | +0.4 [+0.3, +0.6] | better |
| TriFeature | shape | 100 % | A1 | FactorCL | +0.3 [+0.1, +0.4] | better |
| TriFeature | shape | 100 % | A1 | CLIP-style | -0.0 [-0.1, +0.0] | level |
| TriFeature | shape | 100 % | A1 | GMC | +0.4 [+0.3, +0.6] | better |
| TriFeature | shape | 100 % | A1m5 | P, four heads | +0.0 [+0.0, +0.0] | level |
| TriFeature | shape | 100 % | A1m5 | P | +0.0 [+0.0, +0.0] | level |
| TriFeature | shape | 100 % | A1m5 | SimCLR | +1.1 [+0.9, +1.4] | better |
| TriFeature | shape | 100 % | A1m5 | CoMM | +0.4 [+0.3, +0.6] | better |
| TriFeature | shape | 100 % | A1m5 | FactorCL | +0.3 [+0.1, +0.5] | better |
| TriFeature | shape | 100 % | A1m5 | CLIP-style | +0.0 [+0.0, +0.0] | level |
| TriFeature | shape | 100 % | A1m5 | GMC | +0.4 [+0.3, +0.6] | better |
| TriFeature | shape | 100 % | 54E | P, four heads | -0.0 [-0.1, +0.0] | level |
| TriFeature | shape | 100 % | 54E | P | -0.0 [-0.1, +0.0] | level |
| TriFeature | shape | 100 % | 54E | SimCLR | +1.1 [+0.9, +1.3] | better |
| TriFeature | shape | 100 % | 54E | CoMM | +0.4 [+0.3, +0.6] | better |
| TriFeature | shape | 100 % | 54E | FactorCL | +0.3 [+0.1, +0.4] | better |
| TriFeature | shape | 100 % | 54E | CLIP-style | -0.0 [-0.1, +0.0] | level |
| TriFeature | shape | 100 % | 54E | GMC | +0.4 [+0.3, +0.6] | better |
| TriFeature | shape | 100 % | 54Em5 | P, four heads | -0.2 [-0.3, -0.1] | worse |
| TriFeature | shape | 100 % | 54Em5 | P | -0.2 [-0.3, -0.1] | worse |
| TriFeature | shape | 100 % | 54Em5 | SimCLR | +0.9 [+0.6, +1.1] | better |
| TriFeature | shape | 100 % | 54Em5 | CoMM | +0.2 [+0.0, +0.4] | level |
| TriFeature | shape | 100 % | 54Em5 | FactorCL | +0.1 [-0.1, +0.3] | level |
| TriFeature | shape | 100 % | 54Em5 | CLIP-style | -0.2 [-0.3, -0.1] | worse |
| TriFeature | shape | 100 % | 54Em5 | GMC | +0.2 [+0.0, +0.4] | level |
| TriFeature | deformation | 100 % | A1 | P, four heads | -0.6 [-1.4, +0.3] | level |
| TriFeature | deformation | 100 % | A1 | P | -0.6 [-1.4, +0.3] | level |
| TriFeature | deformation | 100 % | A1 | SimCLR | +29.5 [+28.1, +30.8] | better |
| TriFeature | deformation | 100 % | A1 | CoMM | +23.8 [+22.5, +25.2] | better |
| TriFeature | deformation | 100 % | A1 | FactorCL | +23.2 [+21.9, +24.4] | better |
| TriFeature | deformation | 100 % | A1 | CLIP-style | +34.0 [+32.6, +35.4] | better |
| TriFeature | deformation | 100 % | A1 | GMC | +47.1 [+45.7, +48.5] | better |
| TriFeature | deformation | 100 % | A1m5 | P, four heads | -0.7 [-1.6, +0.2] | level |
| TriFeature | deformation | 100 % | A1m5 | P | -0.7 [-1.6, +0.2] | level |
| TriFeature | deformation | 100 % | A1m5 | SimCLR | +29.4 [+27.9, +30.8] | better |
| TriFeature | deformation | 100 % | A1m5 | CoMM | +23.7 [+22.3, +25.0] | better |
| TriFeature | deformation | 100 % | A1m5 | FactorCL | +23.1 [+21.7, +24.4] | better |
| TriFeature | deformation | 100 % | A1m5 | CLIP-style | +33.8 [+32.4, +35.2] | better |
| TriFeature | deformation | 100 % | A1m5 | GMC | +47.0 [+45.6, +48.5] | better |
| TriFeature | deformation | 100 % | 54E | P, four heads | +2.5 [+1.6, +3.4] | better |
| TriFeature | deformation | 100 % | 54E | P | +2.5 [+1.6, +3.4] | better |
| TriFeature | deformation | 100 % | 54E | SimCLR | +32.6 [+31.2, +34.0] | better |
| TriFeature | deformation | 100 % | 54E | CoMM | +26.9 [+25.6, +28.1] | better |
| TriFeature | deformation | 100 % | 54E | FactorCL | +26.3 [+24.9, +27.7] | better |
| TriFeature | deformation | 100 % | 54E | CLIP-style | +37.1 [+35.7, +38.5] | better |
| TriFeature | deformation | 100 % | 54E | GMC | +50.2 [+48.7, +51.6] | better |
| TriFeature | deformation | 100 % | 54Em5 | P, four heads | +1.4 [+0.5, +2.3] | level |
| TriFeature | deformation | 100 % | 54Em5 | P | +1.4 [+0.5, +2.3] | level |
| TriFeature | deformation | 100 % | 54Em5 | SimCLR | +31.5 [+30.1, +33.0] | better |
| TriFeature | deformation | 100 % | 54Em5 | CoMM | +25.8 [+24.5, +27.1] | better |
| TriFeature | deformation | 100 % | 54Em5 | FactorCL | +25.2 [+23.9, +26.6] | better |
| TriFeature | deformation | 100 % | 54Em5 | CLIP-style | +36.0 [+34.6, +37.3] | better |
| TriFeature | deformation | 100 % | 54Em5 | GMC | +49.1 [+47.7, +50.6] | better |
| TriFeature | texture | 100 % | A1 | P, four heads | +5.9 [+4.8, +7.0] | better |
| TriFeature | texture | 100 % | A1 | P | +5.9 [+4.8, +7.0] | better |
| TriFeature | texture | 100 % | A1 | SimCLR | -5.1 [-6.3, -4.0] | worse |
| TriFeature | texture | 100 % | A1 | CoMM | +0.1 [-1.2, +1.4] | level |
| TriFeature | texture | 100 % | A1 | FactorCL | +1.9 [+0.7, +3.1] | level |
| TriFeature | texture | 100 % | A1 | CLIP-style | +54.0 [+52.7, +55.5] | better |
| TriFeature | texture | 100 % | A1 | GMC | +37.1 [+35.6, +38.7] | better |
| TriFeature | texture | 100 % | A1m5 | P, four heads | +2.8 [+1.6, +3.9] | better |
| TriFeature | texture | 100 % | A1m5 | P | +2.8 [+1.6, +3.9] | better |
| TriFeature | texture | 100 % | A1m5 | SimCLR | -8.3 [-9.6, -7.0] | worse |
| TriFeature | texture | 100 % | A1m5 | CoMM | -3.1 [-4.3, -1.8] | level |
| TriFeature | texture | 100 % | A1m5 | FactorCL | -1.3 [-2.5, -0.1] | level |
| TriFeature | texture | 100 % | A1m5 | CLIP-style | +50.8 [+49.5, +52.3] | better |
| TriFeature | texture | 100 % | A1m5 | GMC | +33.9 [+32.4, +35.5] | better |
| TriFeature | texture | 100 % | 54E | P, four heads | +8.3 [+7.1, +9.5] | better |
| TriFeature | texture | 100 % | 54E | P | +8.3 [+7.1, +9.5] | better |
| TriFeature | texture | 100 % | 54E | SimCLR | -2.7 [-4.0, -1.6] | level |
| TriFeature | texture | 100 % | 54E | CoMM | +2.5 [+1.3, +3.7] | level |
| TriFeature | texture | 100 % | 54E | FactorCL | +4.3 [+3.0, +5.4] | better |
| TriFeature | texture | 100 % | 54E | CLIP-style | +56.4 [+55.0, +57.8] | better |
| TriFeature | texture | 100 % | 54E | GMC | +39.5 [+37.9, +41.2] | better |
| TriFeature | texture | 100 % | 54Em5 | P, four heads | +7.0 [+5.8, +8.2] | better |
| TriFeature | texture | 100 % | 54Em5 | P | +7.0 [+5.8, +8.2] | better |
| TriFeature | texture | 100 % | 54Em5 | SimCLR | -4.0 [-5.4, -2.8] | worse |
| TriFeature | texture | 100 % | 54Em5 | CoMM | +1.2 [-0.1, +2.4] | level |
| TriFeature | texture | 100 % | 54Em5 | FactorCL | +3.0 [+1.6, +4.3] | better |
| TriFeature | texture | 100 % | 54Em5 | CLIP-style | +55.1 [+53.6, +56.5] | better |
| TriFeature | texture | 100 % | 54Em5 | GMC | +38.2 [+36.7, +39.8] | better |
| TriFeature | shape | 5-10 % | A1 | P, four heads | +0.0 [+0.0, +0.0] | better |
| TriFeature | shape | 5-10 % | A1 | P | +0.0 [+0.0, +0.0] | better |
| TriFeature | shape | 5-10 % | A1 | SimCLR | +21.0 [+20.1, +22.0] | better |
| TriFeature | shape | 5-10 % | A1 | CoMM | +9.6 [+9.1, +10.1] | better |
| TriFeature | shape | 5-10 % | A1 | FactorCL | +0.9 [+0.7, +1.1] | better |
| TriFeature | shape | 5-10 % | A1 | CLIP-style | +0.0 [-0.0, +0.0] | level |
| TriFeature | shape | 5-10 % | A1 | GMC | +4.0 [+3.7, +4.4] | better |
| TriFeature | shape | 5-10 % | A1m5 | P, four heads | +0.0 [+0.0, +0.1] | better |
| TriFeature | shape | 5-10 % | A1m5 | P | +0.0 [+0.0, +0.1] | better |
| TriFeature | shape | 5-10 % | A1m5 | SimCLR | +21.0 [+20.1, +22.0] | better |
| TriFeature | shape | 5-10 % | A1m5 | CoMM | +9.6 [+9.1, +10.1] | better |
| TriFeature | shape | 5-10 % | A1m5 | FactorCL | +0.9 [+0.7, +1.1] | better |
| TriFeature | shape | 5-10 % | A1m5 | CLIP-style | +0.0 [-0.0, +0.0] | level |
| TriFeature | shape | 5-10 % | A1m5 | GMC | +4.0 [+3.7, +4.4] | better |
| TriFeature | shape | 5-10 % | 54E | P, four heads | +0.0 [+0.0, +0.1] | better |
| TriFeature | shape | 5-10 % | 54E | P | +0.0 [+0.0, +0.1] | better |
| TriFeature | shape | 5-10 % | 54E | SimCLR | +21.0 [+20.1, +22.0] | better |
| TriFeature | shape | 5-10 % | 54E | CoMM | +9.6 [+9.1, +10.2] | better |
| TriFeature | shape | 5-10 % | 54E | FactorCL | +0.9 [+0.7, +1.1] | better |
| TriFeature | shape | 5-10 % | 54E | CLIP-style | +0.0 [+0.0, +0.0] | level |
| TriFeature | shape | 5-10 % | 54E | GMC | +4.1 [+3.7, +4.4] | better |
| TriFeature | shape | 5-10 % | 54Em5 | P, four heads | -0.1 [-0.1, -0.0] | level |
| TriFeature | shape | 5-10 % | 54Em5 | P | -0.1 [-0.1, -0.0] | level |
| TriFeature | shape | 5-10 % | 54Em5 | SimCLR | +20.9 [+20.0, +21.9] | better |
| TriFeature | shape | 5-10 % | 54Em5 | CoMM | +9.5 [+9.0, +10.0] | better |
| TriFeature | shape | 5-10 % | 54Em5 | FactorCL | +0.8 [+0.6, +1.0] | better |
| TriFeature | shape | 5-10 % | 54Em5 | CLIP-style | -0.1 [-0.1, -0.1] | level |
| TriFeature | shape | 5-10 % | 54Em5 | GMC | +3.9 [+3.6, +4.3] | better |
| TriFeature | deformation | 5-10 % | A1 | P, four heads | +2.0 [+1.6, +2.5] | better |
| TriFeature | deformation | 5-10 % | A1 | P | +2.0 [+1.6, +2.5] | better |
| TriFeature | deformation | 5-10 % | A1 | SimCLR | +32.3 [+31.4, +33.2] | better |
| TriFeature | deformation | 5-10 % | A1 | CoMM | +32.4 [+31.5, +33.3] | better |
| TriFeature | deformation | 5-10 % | A1 | FactorCL | +34.8 [+33.8, +35.6] | better |
| TriFeature | deformation | 5-10 % | A1 | CLIP-style | +37.6 [+36.5, +38.6] | better |
| TriFeature | deformation | 5-10 % | A1 | GMC | +43.2 [+42.1, +44.1] | better |
| TriFeature | deformation | 5-10 % | A1m5 | P, four heads | +1.5 [+1.1, +1.9] | better |
| TriFeature | deformation | 5-10 % | A1m5 | P | +1.5 [+1.1, +1.9] | better |
| TriFeature | deformation | 5-10 % | A1m5 | SimCLR | +31.8 [+30.9, +32.7] | better |
| TriFeature | deformation | 5-10 % | A1m5 | CoMM | +31.9 [+31.0, +32.7] | better |
| TriFeature | deformation | 5-10 % | A1m5 | FactorCL | +34.3 [+33.4, +35.0] | better |
| TriFeature | deformation | 5-10 % | A1m5 | CLIP-style | +37.1 [+36.0, +38.0] | better |
| TriFeature | deformation | 5-10 % | A1m5 | GMC | +42.7 [+41.7, +43.6] | better |
| TriFeature | deformation | 5-10 % | 54E | P, four heads | +6.7 [+6.1, +7.3] | better |
| TriFeature | deformation | 5-10 % | 54E | P | +6.7 [+6.1, +7.3] | better |
| TriFeature | deformation | 5-10 % | 54E | SimCLR | +37.0 [+36.1, +38.0] | better |
| TriFeature | deformation | 5-10 % | 54E | CoMM | +37.1 [+36.2, +38.0] | better |
| TriFeature | deformation | 5-10 % | 54E | FactorCL | +39.5 [+38.5, +40.4] | better |
| TriFeature | deformation | 5-10 % | 54E | CLIP-style | +42.3 [+41.3, +43.2] | better |
| TriFeature | deformation | 5-10 % | 54E | GMC | +47.9 [+46.9, +48.9] | better |
| TriFeature | deformation | 5-10 % | 54Em5 | P, four heads | +4.5 [+3.9, +5.0] | better |
| TriFeature | deformation | 5-10 % | 54Em5 | P | +4.5 [+3.9, +5.0] | better |
| TriFeature | deformation | 5-10 % | 54Em5 | SimCLR | +34.8 [+33.9, +35.7] | better |
| TriFeature | deformation | 5-10 % | 54Em5 | CoMM | +34.9 [+34.0, +35.8] | better |
| TriFeature | deformation | 5-10 % | 54Em5 | FactorCL | +37.2 [+36.3, +38.1] | better |
| TriFeature | deformation | 5-10 % | 54Em5 | CLIP-style | +40.0 [+39.0, +41.0] | better |
| TriFeature | deformation | 5-10 % | 54Em5 | GMC | +45.6 [+44.6, +46.6] | better |
| TriFeature | texture | 5-10 % | A1 | P, four heads | +4.1 [+3.7, +4.5] | better |
| TriFeature | texture | 5-10 % | A1 | P | +4.1 [+3.7, +4.5] | better |
| TriFeature | texture | 5-10 % | A1 | SimCLR | -12.7 [-13.4, -12.0] | worse |
| TriFeature | texture | 5-10 % | A1 | CoMM | -6.3 [-7.0, -5.6] | worse |
| TriFeature | texture | 5-10 % | A1 | FactorCL | -11.8 [-12.4, -11.2] | worse |
| TriFeature | texture | 5-10 % | A1 | CLIP-style | +23.3 [+22.6, +23.9] | better |
| TriFeature | texture | 5-10 % | A1 | GMC | +15.7 [+15.0, +16.4] | better |
| TriFeature | texture | 5-10 % | A1m5 | P, four heads | +3.9 [+3.5, +4.4] | better |
| TriFeature | texture | 5-10 % | A1m5 | P | +3.9 [+3.5, +4.4] | better |
| TriFeature | texture | 5-10 % | A1m5 | SimCLR | -12.9 [-13.6, -12.2] | worse |
| TriFeature | texture | 5-10 % | A1m5 | CoMM | -6.5 [-7.1, -5.8] | worse |
| TriFeature | texture | 5-10 % | A1m5 | FactorCL | -12.0 [-12.6, -11.4] | worse |
| TriFeature | texture | 5-10 % | A1m5 | CLIP-style | +23.1 [+22.4, +23.8] | better |
| TriFeature | texture | 5-10 % | A1m5 | GMC | +15.5 [+14.8, +16.2] | better |
| TriFeature | texture | 5-10 % | 54E | P, four heads | +18.2 [+17.5, +18.8] | better |
| TriFeature | texture | 5-10 % | 54E | P | +18.2 [+17.5, +18.8] | better |
| TriFeature | texture | 5-10 % | 54E | SimCLR | +1.4 [+0.6, +2.1] | level |
| TriFeature | texture | 5-10 % | 54E | CoMM | +7.8 [+7.1, +8.5] | better |
| TriFeature | texture | 5-10 % | 54E | FactorCL | +2.3 [+1.6, +2.9] | level |
| TriFeature | texture | 5-10 % | 54E | CLIP-style | +37.3 [+36.5, +38.2] | better |
| TriFeature | texture | 5-10 % | 54E | GMC | +29.7 [+28.8, +30.7] | better |
| TriFeature | texture | 5-10 % | 54Em5 | P, four heads | +17.9 [+17.2, +18.6] | better |
| TriFeature | texture | 5-10 % | 54Em5 | P | +17.9 [+17.2, +18.6] | better |
| TriFeature | texture | 5-10 % | 54Em5 | SimCLR | +1.1 [+0.3, +1.8] | level |
| TriFeature | texture | 5-10 % | 54Em5 | CoMM | +7.5 [+6.8, +8.2] | better |
| TriFeature | texture | 5-10 % | 54Em5 | FactorCL | +2.0 [+1.3, +2.6] | level |
| TriFeature | texture | 5-10 % | 54Em5 | CLIP-style | +37.0 [+36.2, +37.9] | better |
| TriFeature | texture | 5-10 % | 54Em5 | GMC | +29.4 [+28.6, +30.4] | better |
| MM-IMDb | action | 100 % | A1 | P, four heads | +1.0 [+0.3, +1.8] | better |
| MM-IMDb | action | 100 % | A1 | P | -0.7 [-1.5, +0.1] | level |
| MM-IMDb | action | 100 % | A1 | SimCLR | -0.1 [-1.0, +0.8] | level |
| MM-IMDb | action | 100 % | A1 | CoMM | -0.2 [-1.3, +0.9] | level |
| MM-IMDb | action | 100 % | A1 | FactorCL | -2.0 [-3.1, -0.9] | worse |
| MM-IMDb | action | 100 % | A1 | CLIP-style | -0.8 [-1.7, +0.2] | level |
| MM-IMDb | action | 100 % | A1 | GMC | -0.4 [-1.6, +0.7] | level |
| MM-IMDb | action | 100 % | A1m5 | P, four heads | +0.6 [+0.0, +1.3] | better |
| MM-IMDb | action | 100 % | A1m5 | P | -1.1 [-1.8, -0.4] | worse |
| MM-IMDb | action | 100 % | A1m5 | SimCLR | -0.5 [-1.5, +0.5] | level |
| MM-IMDb | action | 100 % | A1m5 | CoMM | -0.6 [-1.9, +0.6] | level |
| MM-IMDb | action | 100 % | A1m5 | FactorCL | -2.4 [-3.5, -1.3] | worse |
| MM-IMDb | action | 100 % | A1m5 | CLIP-style | -1.2 [-2.1, -0.3] | worse |
| MM-IMDb | action | 100 % | A1m5 | GMC | -0.8 [-2.0, +0.3] | level |
| MM-IMDb | action | 100 % | 54E | P, four heads | +0.7 [-0.2, +1.5] | level |
| MM-IMDb | action | 100 % | 54E | P | -1.1 [-1.9, -0.3] | worse |
| MM-IMDb | action | 100 % | 54E | SimCLR | -0.5 [-1.4, +0.4] | level |
| MM-IMDb | action | 100 % | 54E | CoMM | -0.6 [-1.7, +0.5] | level |
| MM-IMDb | action | 100 % | 54E | FactorCL | -2.4 [-3.5, -1.4] | worse |
| MM-IMDb | action | 100 % | 54E | CLIP-style | -1.2 [-2.0, -0.4] | worse |
| MM-IMDb | action | 100 % | 54E | GMC | -0.8 [-1.9, +0.3] | level |
| MM-IMDb | action | 100 % | 54Em5 | P, four heads | +0.5 [-0.3, +1.3] | level |
| MM-IMDb | action | 100 % | 54Em5 | P | -1.3 [-2.0, -0.5] | worse |
| MM-IMDb | action | 100 % | 54Em5 | SimCLR | -0.7 [-1.6, +0.2] | level |
| MM-IMDb | action | 100 % | 54Em5 | CoMM | -0.8 [-1.9, +0.3] | level |
| MM-IMDb | action | 100 % | 54Em5 | FactorCL | -2.6 [-3.7, -1.5] | worse |
| MM-IMDb | action | 100 % | 54Em5 | CLIP-style | -1.4 [-2.1, -0.6] | worse |
| MM-IMDb | action | 100 % | 54Em5 | GMC | -1.0 [-2.0, -0.0] | worse |
| MM-IMDb | adventure | 100 % | A1 | P, four heads | -0.4 [-1.3, +0.5] | level |
| MM-IMDb | adventure | 100 % | A1 | P | -0.8 [-1.9, +0.3] | level |
| MM-IMDb | adventure | 100 % | A1 | SimCLR | -1.8 [-3.0, -0.5] | worse |
| MM-IMDb | adventure | 100 % | A1 | CoMM | -1.1 [-2.5, +0.4] | level |
| MM-IMDb | adventure | 100 % | A1 | FactorCL | -1.9 [-3.4, -0.5] | worse |
| MM-IMDb | adventure | 100 % | A1 | CLIP-style | -1.4 [-2.7, -0.2] | worse |
| MM-IMDb | adventure | 100 % | A1 | GMC | -0.7 [-2.3, +0.7] | level |
| MM-IMDb | adventure | 100 % | A1m5 | P, four heads | +0.8 [-0.2, +1.7] | level |
| MM-IMDb | adventure | 100 % | A1m5 | P | +0.3 [-0.8, +1.4] | level |
| MM-IMDb | adventure | 100 % | A1m5 | SimCLR | -0.6 [-1.9, +0.6] | level |
| MM-IMDb | adventure | 100 % | A1m5 | CoMM | +0.1 [-1.4, +1.5] | level |
| MM-IMDb | adventure | 100 % | A1m5 | FactorCL | -0.7 [-2.2, +0.6] | level |
| MM-IMDb | adventure | 100 % | A1m5 | CLIP-style | -0.2 [-1.6, +0.9] | level |
| MM-IMDb | adventure | 100 % | A1m5 | GMC | +0.5 [-1.1, +1.8] | level |
| MM-IMDb | adventure | 100 % | 54E | P, four heads | +0.6 [-0.4, +1.5] | level |
| MM-IMDb | adventure | 100 % | 54E | P | +0.1 [-0.8, +1.2] | level |
| MM-IMDb | adventure | 100 % | 54E | SimCLR | -0.8 [-2.0, +0.4] | level |
| MM-IMDb | adventure | 100 % | 54E | CoMM | -0.1 [-1.4, +1.3] | level |
| MM-IMDb | adventure | 100 % | 54E | FactorCL | -0.9 [-2.3, +0.4] | level |
| MM-IMDb | adventure | 100 % | 54E | CLIP-style | -0.4 [-1.7, +0.7] | level |
| MM-IMDb | adventure | 100 % | 54E | GMC | +0.3 [-1.2, +1.7] | level |
| MM-IMDb | adventure | 100 % | 54Em5 | P, four heads | +0.3 [-0.8, +1.4] | level |
| MM-IMDb | adventure | 100 % | 54Em5 | P | -0.2 [-1.3, +0.8] | level |
| MM-IMDb | adventure | 100 % | 54Em5 | SimCLR | -1.2 [-2.3, +0.0] | level |
| MM-IMDb | adventure | 100 % | 54Em5 | CoMM | -0.4 [-1.9, +0.9] | level |
| MM-IMDb | adventure | 100 % | 54Em5 | FactorCL | -1.3 [-2.6, +0.0] | level |
| MM-IMDb | adventure | 100 % | 54Em5 | CLIP-style | -0.7 [-2.0, +0.4] | level |
| MM-IMDb | adventure | 100 % | 54Em5 | GMC | -0.1 [-1.5, +1.3] | level |
| MM-IMDb | animation | 100 % | A1 | P, four heads | +1.2 [+0.2, +2.3] | better |
| MM-IMDb | animation | 100 % | A1 | P | -1.7 [-2.7, -0.7] | worse |
| MM-IMDb | animation | 100 % | A1 | SimCLR | -1.7 [-2.9, -0.5] | worse |
| MM-IMDb | animation | 100 % | A1 | CoMM | +1.3 [-0.1, +2.9] | level |
| MM-IMDb | animation | 100 % | A1 | FactorCL | -2.0 [-3.5, -0.4] | worse |
| MM-IMDb | animation | 100 % | A1 | CLIP-style | -1.2 [-2.5, +0.2] | level |
| MM-IMDb | animation | 100 % | A1 | GMC | +3.2 [+1.1, +5.1] | better |
| MM-IMDb | animation | 100 % | A1m5 | P, four heads | +1.6 [+0.5, +2.6] | better |
| MM-IMDb | animation | 100 % | A1m5 | P | -1.3 [-2.3, -0.3] | worse |
| MM-IMDb | animation | 100 % | A1m5 | SimCLR | -1.3 [-2.4, -0.3] | worse |
| MM-IMDb | animation | 100 % | A1m5 | CoMM | +1.7 [+0.3, +3.3] | better |
| MM-IMDb | animation | 100 % | A1m5 | FactorCL | -1.6 [-3.1, -0.3] | worse |
| MM-IMDb | animation | 100 % | A1m5 | CLIP-style | -0.8 [-2.1, +0.5] | level |
| MM-IMDb | animation | 100 % | A1m5 | GMC | +3.5 [+1.5, +5.4] | better |
| MM-IMDb | animation | 100 % | 54E | P, four heads | +0.5 [-0.9, +1.9] | level |
| MM-IMDb | animation | 100 % | 54E | P | -2.4 [-3.8, -1.1] | worse |
| MM-IMDb | animation | 100 % | 54E | SimCLR | -2.4 [-3.9, -0.9] | worse |
| MM-IMDb | animation | 100 % | 54E | CoMM | +0.6 [-1.0, +2.3] | level |
| MM-IMDb | animation | 100 % | 54E | FactorCL | -2.7 [-4.5, -1.0] | worse |
| MM-IMDb | animation | 100 % | 54E | CLIP-style | -1.9 [-3.7, -0.4] | worse |
| MM-IMDb | animation | 100 % | 54E | GMC | +2.5 [+0.2, +4.6] | better |
| MM-IMDb | animation | 100 % | 54Em5 | P, four heads | +1.3 [+0.2, +2.5] | better |
| MM-IMDb | animation | 100 % | 54Em5 | P | -1.6 [-2.7, -0.6] | worse |
| MM-IMDb | animation | 100 % | 54Em5 | SimCLR | -1.6 [-2.9, -0.3] | worse |
| MM-IMDb | animation | 100 % | 54Em5 | CoMM | +1.4 [-0.0, +3.1] | level |
| MM-IMDb | animation | 100 % | 54Em5 | FactorCL | -1.9 [-3.4, -0.4] | worse |
| MM-IMDb | animation | 100 % | 54Em5 | CLIP-style | -1.1 [-2.4, +0.2] | level |
| MM-IMDb | animation | 100 % | 54Em5 | GMC | +3.3 [+1.2, +5.3] | better |
| MM-IMDb | biography | 100 % | A1 | P, four heads | +1.7 [+0.3, +3.2] | better |
| MM-IMDb | biography | 100 % | A1 | P | +0.3 [-1.6, +2.0] | level |
| MM-IMDb | biography | 100 % | A1 | SimCLR | -4.6 [-6.7, -2.3] | worse |
| MM-IMDb | biography | 100 % | A1 | CoMM | +1.5 [-1.2, +4.3] | level |
| MM-IMDb | biography | 100 % | A1 | FactorCL | -2.3 [-4.9, +0.3] | level |
| MM-IMDb | biography | 100 % | A1 | CLIP-style | +1.0 [-1.3, +3.3] | level |
| MM-IMDb | biography | 100 % | A1 | GMC | +2.4 [-0.3, +4.9] | level |
| MM-IMDb | biography | 100 % | A1m5 | P, four heads | +3.2 [+1.8, +4.8] | better |
| MM-IMDb | biography | 100 % | A1m5 | P | +1.8 [-0.2, +3.6] | level |
| MM-IMDb | biography | 100 % | A1m5 | SimCLR | -3.1 [-5.2, -1.0] | worse |
| MM-IMDb | biography | 100 % | A1m5 | CoMM | +3.0 [+0.2, +5.8] | better |
| MM-IMDb | biography | 100 % | A1m5 | FactorCL | -0.8 [-3.4, +1.8] | level |
| MM-IMDb | biography | 100 % | A1m5 | CLIP-style | +2.5 [+0.1, +4.8] | better |
| MM-IMDb | biography | 100 % | A1m5 | GMC | +3.9 [+1.2, +6.5] | better |
| MM-IMDb | biography | 100 % | 54E | P, four heads | +0.7 [-0.6, +2.3] | level |
| MM-IMDb | biography | 100 % | 54E | P | -0.7 [-2.5, +1.0] | level |
| MM-IMDb | biography | 100 % | 54E | SimCLR | -5.6 [-7.8, -3.0] | worse |
| MM-IMDb | biography | 100 % | 54E | CoMM | +0.5 [-2.1, +3.0] | level |
| MM-IMDb | biography | 100 % | 54E | FactorCL | -3.3 [-5.9, -0.7] | worse |
| MM-IMDb | biography | 100 % | 54E | CLIP-style | -0.0 [-2.3, +2.1] | level |
| MM-IMDb | biography | 100 % | 54E | GMC | +1.4 [-1.1, +3.9] | level |
| MM-IMDb | biography | 100 % | 54Em5 | P, four heads | +2.1 [+0.4, +3.8] | better |
| MM-IMDb | biography | 100 % | 54Em5 | P | +0.7 [-1.1, +2.4] | level |
| MM-IMDb | biography | 100 % | 54Em5 | SimCLR | -4.2 [-6.3, -2.1] | worse |
| MM-IMDb | biography | 100 % | 54Em5 | CoMM | +1.9 [-0.8, +4.5] | level |
| MM-IMDb | biography | 100 % | 54Em5 | FactorCL | -1.9 [-4.5, +0.9] | level |
| MM-IMDb | biography | 100 % | 54Em5 | CLIP-style | +1.4 [-0.9, +3.7] | level |
| MM-IMDb | biography | 100 % | 54Em5 | GMC | +2.8 [+0.4, +5.3] | better |
| MM-IMDb | comedy | 100 % | A1 | P, four heads | +0.7 [+0.3, +1.1] | better |
| MM-IMDb | comedy | 100 % | A1 | P | -0.2 [-0.6, +0.3] | level |
| MM-IMDb | comedy | 100 % | A1 | SimCLR | -0.1 [-0.6, +0.3] | level |
| MM-IMDb | comedy | 100 % | A1 | CoMM | +0.7 [+0.1, +1.2] | better |
| MM-IMDb | comedy | 100 % | A1 | FactorCL | -0.3 [-0.8, +0.2] | level |
| MM-IMDb | comedy | 100 % | A1 | CLIP-style | -0.0 [-0.5, +0.5] | level |
| MM-IMDb | comedy | 100 % | A1 | GMC | -0.1 [-0.7, +0.5] | level |
| MM-IMDb | comedy | 100 % | A1m5 | P, four heads | +0.5 [+0.1, +0.9] | better |
| MM-IMDb | comedy | 100 % | A1m5 | P | -0.4 [-0.8, +0.1] | level |
| MM-IMDb | comedy | 100 % | A1m5 | SimCLR | -0.3 [-0.8, +0.2] | level |
| MM-IMDb | comedy | 100 % | A1m5 | CoMM | +0.5 [-0.1, +1.1] | level |
| MM-IMDb | comedy | 100 % | A1m5 | FactorCL | -0.5 [-1.0, +0.0] | level |
| MM-IMDb | comedy | 100 % | A1m5 | CLIP-style | -0.2 [-0.7, +0.3] | level |
| MM-IMDb | comedy | 100 % | A1m5 | GMC | -0.3 [-0.9, +0.3] | level |
| MM-IMDb | comedy | 100 % | 54E | P, four heads | +0.3 [-0.2, +0.7] | level |
| MM-IMDb | comedy | 100 % | 54E | P | -0.7 [-1.0, -0.2] | worse |
| MM-IMDb | comedy | 100 % | 54E | SimCLR | -0.6 [-1.1, -0.1] | level |
| MM-IMDb | comedy | 100 % | 54E | CoMM | +0.2 [-0.4, +0.8] | level |
| MM-IMDb | comedy | 100 % | 54E | FactorCL | -0.8 [-1.3, -0.3] | worse |
| MM-IMDb | comedy | 100 % | 54E | CLIP-style | -0.5 [-0.9, +0.0] | level |
| MM-IMDb | comedy | 100 % | 54E | GMC | -0.6 [-1.2, -0.0] | worse |
| MM-IMDb | comedy | 100 % | 54Em5 | P, four heads | +0.3 [-0.1, +0.8] | level |
| MM-IMDb | comedy | 100 % | 54Em5 | P | -0.6 [-1.0, -0.1] | worse |
| MM-IMDb | comedy | 100 % | 54Em5 | SimCLR | -0.5 [-1.0, +0.0] | level |
| MM-IMDb | comedy | 100 % | 54Em5 | CoMM | +0.3 [-0.3, +0.9] | level |
| MM-IMDb | comedy | 100 % | 54Em5 | FactorCL | -0.7 [-1.2, -0.2] | worse |
| MM-IMDb | comedy | 100 % | 54Em5 | CLIP-style | -0.4 [-0.9, +0.1] | level |
| MM-IMDb | comedy | 100 % | 54Em5 | GMC | -0.5 [-1.1, +0.1] | level |
| MM-IMDb | crime | 100 % | A1 | P, four heads | +1.8 [+1.0, +2.6] | better |
| MM-IMDb | crime | 100 % | A1 | P | +1.1 [+0.2, +1.9] | better |
| MM-IMDb | crime | 100 % | A1 | SimCLR | -1.1 [-2.0, -0.2] | level |
| MM-IMDb | crime | 100 % | A1 | CoMM | +0.6 [-0.5, +1.6] | level |
| MM-IMDb | crime | 100 % | A1 | FactorCL | -0.4 [-1.5, +0.6] | level |
| MM-IMDb | crime | 100 % | A1 | CLIP-style | +1.5 [+0.5, +2.6] | better |
| MM-IMDb | crime | 100 % | A1 | GMC | +1.8 [+0.7, +3.0] | better |
| MM-IMDb | crime | 100 % | A1m5 | P, four heads | +1.3 [+0.6, +2.2] | better |
| MM-IMDb | crime | 100 % | A1m5 | P | +0.7 [-0.2, +1.5] | level |
| MM-IMDb | crime | 100 % | A1m5 | SimCLR | -1.5 [-2.4, -0.6] | worse |
| MM-IMDb | crime | 100 % | A1m5 | CoMM | +0.1 [-1.0, +1.2] | level |
| MM-IMDb | crime | 100 % | A1m5 | FactorCL | -0.8 [-1.9, +0.2] | level |
| MM-IMDb | crime | 100 % | A1m5 | CLIP-style | +1.1 [+0.0, +2.2] | better |
| MM-IMDb | crime | 100 % | A1m5 | GMC | +1.4 [+0.2, +2.5] | better |
| MM-IMDb | crime | 100 % | 54E | P, four heads | +1.2 [+0.4, +2.0] | level |
| MM-IMDb | crime | 100 % | 54E | P | +0.5 [-0.3, +1.4] | level |
| MM-IMDb | crime | 100 % | 54E | SimCLR | -1.6 [-2.6, -0.7] | worse |
| MM-IMDb | crime | 100 % | 54E | CoMM | -0.0 [-1.0, +1.0] | level |
| MM-IMDb | crime | 100 % | 54E | FactorCL | -1.0 [-2.1, +0.1] | level |
| MM-IMDb | crime | 100 % | 54E | CLIP-style | +1.0 [-0.1, +2.0] | level |
| MM-IMDb | crime | 100 % | 54E | GMC | +1.2 [+0.0, +2.4] | better |
| MM-IMDb | crime | 100 % | 54Em5 | P, four heads | +0.7 [-0.1, +1.6] | level |
| MM-IMDb | crime | 100 % | 54Em5 | P | +0.1 [-0.7, +0.9] | level |
| MM-IMDb | crime | 100 % | 54Em5 | SimCLR | -2.1 [-3.0, -1.1] | worse |
| MM-IMDb | crime | 100 % | 54Em5 | CoMM | -0.5 [-1.5, +0.6] | level |
| MM-IMDb | crime | 100 % | 54Em5 | FactorCL | -1.4 [-2.5, -0.4] | worse |
| MM-IMDb | crime | 100 % | 54Em5 | CLIP-style | +0.5 [-0.5, +1.5] | level |
| MM-IMDb | crime | 100 % | 54Em5 | GMC | +0.8 [-0.3, +1.9] | level |
| MM-IMDb | documentary | 100 % | A1 | P, four heads | +2.6 [+1.4, +3.6] | better |
| MM-IMDb | documentary | 100 % | A1 | P | -1.5 [-2.7, -0.2] | worse |
| MM-IMDb | documentary | 100 % | A1 | SimCLR | -2.5 [-3.7, -1.3] | worse |
| MM-IMDb | documentary | 100 % | A1 | CoMM | +2.1 [+0.4, +3.8] | better |
| MM-IMDb | documentary | 100 % | A1 | FactorCL | -0.1 [-1.6, +1.5] | level |
| MM-IMDb | documentary | 100 % | A1 | CLIP-style | +0.1 [-1.5, +1.5] | level |
| MM-IMDb | documentary | 100 % | A1 | GMC | +2.2 [+0.5, +4.1] | better |
| MM-IMDb | documentary | 100 % | A1m5 | P, four heads | +2.3 [+1.2, +3.3] | better |
| MM-IMDb | documentary | 100 % | A1m5 | P | -1.8 [-2.9, -0.5] | worse |
| MM-IMDb | documentary | 100 % | A1m5 | SimCLR | -2.8 [-3.9, -1.6] | worse |
| MM-IMDb | documentary | 100 % | A1m5 | CoMM | +1.8 [+0.3, +3.5] | better |
| MM-IMDb | documentary | 100 % | A1m5 | FactorCL | -0.4 [-2.0, +1.1] | level |
| MM-IMDb | documentary | 100 % | A1m5 | CLIP-style | -0.2 [-1.6, +1.3] | level |
| MM-IMDb | documentary | 100 % | A1m5 | GMC | +2.0 [+0.3, +3.8] | better |
| MM-IMDb | documentary | 100 % | 54E | P, four heads | +2.5 [+1.3, +3.7] | better |
| MM-IMDb | documentary | 100 % | 54E | P | -1.5 [-2.7, -0.3] | worse |
| MM-IMDb | documentary | 100 % | 54E | SimCLR | -2.5 [-3.9, -1.1] | worse |
| MM-IMDb | documentary | 100 % | 54E | CoMM | +2.1 [+0.3, +4.0] | better |
| MM-IMDb | documentary | 100 % | 54E | FactorCL | -0.1 [-1.7, +1.5] | level |
| MM-IMDb | documentary | 100 % | 54E | CLIP-style | +0.1 [-1.4, +1.6] | level |
| MM-IMDb | documentary | 100 % | 54E | GMC | +2.2 [+0.4, +4.0] | better |
| MM-IMDb | documentary | 100 % | 54Em5 | P, four heads | +1.8 [+0.6, +3.1] | better |
| MM-IMDb | documentary | 100 % | 54Em5 | P | -2.2 [-3.4, -1.0] | worse |
| MM-IMDb | documentary | 100 % | 54Em5 | SimCLR | -3.2 [-4.6, -1.9] | worse |
| MM-IMDb | documentary | 100 % | 54Em5 | CoMM | +1.4 [-0.3, +3.1] | level |
| MM-IMDb | documentary | 100 % | 54Em5 | FactorCL | -0.9 [-2.5, +0.8] | level |
| MM-IMDb | documentary | 100 % | 54Em5 | CLIP-style | -0.7 [-2.2, +0.9] | level |
| MM-IMDb | documentary | 100 % | 54Em5 | GMC | +1.5 [-0.1, +3.2] | level |
| MM-IMDb | drama | 100 % | A1 | P, four heads | +0.9 [+0.5, +1.2] | better |
| MM-IMDb | drama | 100 % | A1 | P | +0.3 [-0.2, +0.7] | level |
| MM-IMDb | drama | 100 % | A1 | SimCLR | -0.3 [-0.7, +0.1] | level |
| MM-IMDb | drama | 100 % | A1 | CoMM | +0.5 [+0.0, +1.0] | better |
| MM-IMDb | drama | 100 % | A1 | FactorCL | -0.3 [-0.8, +0.2] | level |
| MM-IMDb | drama | 100 % | A1 | CLIP-style | +0.0 [-0.4, +0.5] | level |
| MM-IMDb | drama | 100 % | A1 | GMC | +0.9 [+0.3, +1.4] | better |
| MM-IMDb | drama | 100 % | A1m5 | P, four heads | +0.5 [+0.1, +0.8] | better |
| MM-IMDb | drama | 100 % | A1m5 | P | -0.1 [-0.5, +0.3] | level |
| MM-IMDb | drama | 100 % | A1m5 | SimCLR | -0.7 [-1.1, -0.3] | worse |
| MM-IMDb | drama | 100 % | A1m5 | CoMM | +0.1 [-0.4, +0.6] | level |
| MM-IMDb | drama | 100 % | A1m5 | FactorCL | -0.7 [-1.2, -0.2] | worse |
| MM-IMDb | drama | 100 % | A1m5 | CLIP-style | -0.4 [-0.8, +0.1] | level |
| MM-IMDb | drama | 100 % | A1m5 | GMC | +0.5 [-0.1, +1.0] | level |
| MM-IMDb | drama | 100 % | 54E | P, four heads | +0.6 [+0.2, +0.9] | better |
| MM-IMDb | drama | 100 % | 54E | P | -0.0 [-0.4, +0.3] | level |
| MM-IMDb | drama | 100 % | 54E | SimCLR | -0.6 [-1.0, -0.2] | worse |
| MM-IMDb | drama | 100 % | 54E | CoMM | +0.2 [-0.3, +0.7] | level |
| MM-IMDb | drama | 100 % | 54E | FactorCL | -0.6 [-1.1, -0.1] | worse |
| MM-IMDb | drama | 100 % | 54E | CLIP-style | -0.3 [-0.7, +0.1] | level |
| MM-IMDb | drama | 100 % | 54E | GMC | +0.6 [+0.0, +1.1] | better |
| MM-IMDb | drama | 100 % | 54Em5 | P, four heads | +0.8 [+0.4, +1.2] | better |
| MM-IMDb | drama | 100 % | 54Em5 | P | +0.2 [-0.3, +0.6] | level |
| MM-IMDb | drama | 100 % | 54Em5 | SimCLR | -0.4 [-0.8, +0.0] | level |
| MM-IMDb | drama | 100 % | 54Em5 | CoMM | +0.4 [-0.1, +0.9] | level |
| MM-IMDb | drama | 100 % | 54Em5 | FactorCL | -0.4 [-0.9, +0.1] | level |
| MM-IMDb | drama | 100 % | 54Em5 | CLIP-style | -0.1 [-0.6, +0.3] | level |
| MM-IMDb | drama | 100 % | 54Em5 | GMC | +0.8 [+0.3, +1.3] | better |
| MM-IMDb | family | 100 % | A1 | P, four heads | +1.1 [+0.1, +2.0] | better |
| MM-IMDb | family | 100 % | A1 | P | -0.8 [-2.0, +0.3] | level |
| MM-IMDb | family | 100 % | A1 | SimCLR | +0.9 [-0.2, +2.0] | level |
| MM-IMDb | family | 100 % | A1 | CoMM | -0.5 [-2.0, +0.9] | level |
| MM-IMDb | family | 100 % | A1 | FactorCL | -1.7 [-3.0, -0.2] | worse |
| MM-IMDb | family | 100 % | A1 | CLIP-style | -1.3 [-2.6, -0.0] | worse |
| MM-IMDb | family | 100 % | A1 | GMC | -0.6 [-2.0, +0.8] | level |
| MM-IMDb | family | 100 % | A1m5 | P, four heads | +0.6 [-0.6, +1.8] | level |
| MM-IMDb | family | 100 % | A1m5 | P | -1.2 [-2.6, -0.0] | worse |
| MM-IMDb | family | 100 % | A1m5 | SimCLR | +0.4 [-0.8, +1.6] | level |
| MM-IMDb | family | 100 % | A1m5 | CoMM | -1.0 [-2.7, +0.5] | level |
| MM-IMDb | family | 100 % | A1m5 | FactorCL | -2.1 [-3.7, -0.4] | worse |
| MM-IMDb | family | 100 % | A1m5 | CLIP-style | -1.8 [-3.3, -0.4] | worse |
| MM-IMDb | family | 100 % | A1m5 | GMC | -1.1 [-2.6, +0.3] | level |
| MM-IMDb | family | 100 % | 54E | P, four heads | +0.5 [-0.5, +1.7] | level |
| MM-IMDb | family | 100 % | 54E | P | -1.3 [-2.4, -0.3] | worse |
| MM-IMDb | family | 100 % | 54E | SimCLR | +0.3 [-0.8, +1.6] | level |
| MM-IMDb | family | 100 % | 54E | CoMM | -1.1 [-2.5, +0.4] | level |
| MM-IMDb | family | 100 % | 54E | FactorCL | -2.2 [-3.6, -0.6] | worse |
| MM-IMDb | family | 100 % | 54E | CLIP-style | -1.9 [-3.1, -0.6] | worse |
| MM-IMDb | family | 100 % | 54E | GMC | -1.1 [-2.5, +0.2] | level |
| MM-IMDb | family | 100 % | 54Em5 | P, four heads | +1.5 [+0.4, +2.6] | better |
| MM-IMDb | family | 100 % | 54Em5 | P | -0.4 [-1.4, +0.5] | level |
| MM-IMDb | family | 100 % | 54Em5 | SimCLR | +1.3 [-0.1, +2.6] | level |
| MM-IMDb | family | 100 % | 54Em5 | CoMM | -0.2 [-1.5, +1.1] | level |
| MM-IMDb | family | 100 % | 54Em5 | FactorCL | -1.3 [-2.6, +0.1] | level |
| MM-IMDb | family | 100 % | 54Em5 | CLIP-style | -0.9 [-1.9, +0.1] | level |
| MM-IMDb | family | 100 % | 54Em5 | GMC | -0.2 [-1.4, +0.9] | level |
| MM-IMDb | fantasy | 100 % | A1 | P, four heads | +1.4 [+0.3, +2.5] | better |
| MM-IMDb | fantasy | 100 % | A1 | P | -0.4 [-1.7, +1.1] | level |
| MM-IMDb | fantasy | 100 % | A1 | SimCLR | -1.5 [-2.9, +0.1] | level |
| MM-IMDb | fantasy | 100 % | A1 | CoMM | -0.6 [-2.2, +1.3] | level |
| MM-IMDb | fantasy | 100 % | A1 | FactorCL | -1.5 [-3.1, +0.2] | level |
| MM-IMDb | fantasy | 100 % | A1 | CLIP-style | -1.4 [-2.9, +0.2] | level |
| MM-IMDb | fantasy | 100 % | A1 | GMC | +0.6 [-1.2, +2.5] | level |
| MM-IMDb | fantasy | 100 % | A1m5 | P, four heads | +1.6 [+0.5, +2.5] | better |
| MM-IMDb | fantasy | 100 % | A1m5 | P | -0.2 [-1.4, +1.2] | level |
| MM-IMDb | fantasy | 100 % | A1m5 | SimCLR | -1.3 [-2.9, +0.3] | level |
| MM-IMDb | fantasy | 100 % | A1m5 | CoMM | -0.4 [-2.0, +1.3] | level |
| MM-IMDb | fantasy | 100 % | A1m5 | FactorCL | -1.4 [-2.9, +0.3] | level |
| MM-IMDb | fantasy | 100 % | A1m5 | CLIP-style | -1.2 [-2.7, +0.3] | level |
| MM-IMDb | fantasy | 100 % | A1m5 | GMC | +0.8 [-1.0, +2.6] | level |
| MM-IMDb | fantasy | 100 % | 54E | P, four heads | +0.8 [-0.5, +1.9] | level |
| MM-IMDb | fantasy | 100 % | 54E | P | -1.0 [-2.2, +0.2] | level |
| MM-IMDb | fantasy | 100 % | 54E | SimCLR | -2.1 [-3.5, -0.6] | level |
| MM-IMDb | fantasy | 100 % | 54E | CoMM | -1.2 [-2.7, +0.3] | level |
| MM-IMDb | fantasy | 100 % | 54E | FactorCL | -2.2 [-3.7, -0.5] | worse |
| MM-IMDb | fantasy | 100 % | 54E | CLIP-style | -2.0 [-3.4, -0.6] | worse |
| MM-IMDb | fantasy | 100 % | 54E | GMC | -0.0 [-1.6, +1.6] | level |
| MM-IMDb | fantasy | 100 % | 54Em5 | P, four heads | +0.3 [-1.0, +1.4] | level |
| MM-IMDb | fantasy | 100 % | 54Em5 | P | -1.5 [-2.8, -0.3] | worse |
| MM-IMDb | fantasy | 100 % | 54Em5 | SimCLR | -2.6 [-4.2, -1.0] | worse |
| MM-IMDb | fantasy | 100 % | 54Em5 | CoMM | -1.7 [-3.2, -0.1] | worse |
| MM-IMDb | fantasy | 100 % | 54Em5 | FactorCL | -2.7 [-4.4, -1.0] | worse |
| MM-IMDb | fantasy | 100 % | 54Em5 | CLIP-style | -2.5 [-4.0, -1.2] | worse |
| MM-IMDb | fantasy | 100 % | 54Em5 | GMC | -0.5 [-2.2, +1.0] | level |
| MM-IMDb | film-noir | 100 % | A1 | P, four heads | +0.8 [-2.1, +4.1] | level |
| MM-IMDb | film-noir | 100 % | A1 | P | -1.1 [-4.5, +2.6] | level |
| MM-IMDb | film-noir | 100 % | A1 | SimCLR | +1.1 [-3.0, +5.3] | level |
| MM-IMDb | film-noir | 100 % | A1 | CoMM | -0.7 [-5.3, +4.2] | level |
| MM-IMDb | film-noir | 100 % | A1 | FactorCL | -6.1 [-11.1, -0.4] | worse |
| MM-IMDb | film-noir | 100 % | A1 | CLIP-style | -5.8 [-10.5, -0.7] | worse |
| MM-IMDb | film-noir | 100 % | A1 | GMC | +3.6 [-1.8, +8.9] | level |
| MM-IMDb | film-noir | 100 % | A1m5 | P, four heads | +2.8 [-1.1, +6.2] | level |
| MM-IMDb | film-noir | 100 % | A1m5 | P | +0.9 [-3.2, +4.8] | level |
| MM-IMDb | film-noir | 100 % | A1m5 | SimCLR | +3.2 [-1.1, +7.1] | level |
| MM-IMDb | film-noir | 100 % | A1m5 | CoMM | +1.4 [-3.6, +6.1] | level |
| MM-IMDb | film-noir | 100 % | A1m5 | FactorCL | -4.0 [-9.2, +0.9] | level |
| MM-IMDb | film-noir | 100 % | A1m5 | CLIP-style | -3.7 [-8.2, +0.9] | level |
| MM-IMDb | film-noir | 100 % | A1m5 | GMC | +5.7 [-0.8, +10.9] | level |
| MM-IMDb | film-noir | 100 % | 54E | P, four heads | -1.4 [-4.5, +1.9] | level |
| MM-IMDb | film-noir | 100 % | 54E | P | -3.3 [-6.6, +0.3] | level |
| MM-IMDb | film-noir | 100 % | 54E | SimCLR | -1.0 [-4.3, +2.0] | level |
| MM-IMDb | film-noir | 100 % | 54E | CoMM | -2.8 [-6.8, +1.4] | level |
| MM-IMDb | film-noir | 100 % | 54E | FactorCL | -8.2 [-12.8, -3.4] | worse |
| MM-IMDb | film-noir | 100 % | 54E | CLIP-style | -7.9 [-12.2, -3.4] | worse |
| MM-IMDb | film-noir | 100 % | 54E | GMC | +1.5 [-3.6, +6.3] | level |
| MM-IMDb | film-noir | 100 % | 54Em5 | P, four heads | +0.5 [-3.5, +4.3] | level |
| MM-IMDb | film-noir | 100 % | 54Em5 | P | -1.4 [-5.7, +2.5] | level |
| MM-IMDb | film-noir | 100 % | 54Em5 | SimCLR | +0.9 [-4.0, +5.2] | level |
| MM-IMDb | film-noir | 100 % | 54Em5 | CoMM | -0.9 [-5.9, +3.7] | level |
| MM-IMDb | film-noir | 100 % | 54Em5 | FactorCL | -6.3 [-11.6, -1.3] | worse |
| MM-IMDb | film-noir | 100 % | 54Em5 | CLIP-style | -6.1 [-10.8, -1.7] | level |
| MM-IMDb | film-noir | 100 % | 54Em5 | GMC | +3.3 [-2.4, +8.3] | level |
| MM-IMDb | history | 100 % | A1 | P, four heads | +0.2 [-1.0, +1.5] | level |
| MM-IMDb | history | 100 % | A1 | P | -3.3 [-5.0, -1.4] | worse |
| MM-IMDb | history | 100 % | A1 | SimCLR | -5.6 [-8.3, -2.3] | worse |
| MM-IMDb | history | 100 % | A1 | CoMM | -3.5 [-6.0, -0.4] | worse |
| MM-IMDb | history | 100 % | A1 | FactorCL | -1.5 [-4.2, +1.5] | level |
| MM-IMDb | history | 100 % | A1 | CLIP-style | -0.8 [-3.4, +1.9] | level |
| MM-IMDb | history | 100 % | A1 | GMC | -0.4 [-3.3, +2.6] | level |
| MM-IMDb | history | 100 % | A1m5 | P, four heads | +0.0 [-1.4, +1.3] | level |
| MM-IMDb | history | 100 % | A1m5 | P | -3.5 [-5.1, -1.6] | worse |
| MM-IMDb | history | 100 % | A1m5 | SimCLR | -5.8 [-8.7, -2.5] | worse |
| MM-IMDb | history | 100 % | A1m5 | CoMM | -3.7 [-6.4, -0.8] | level |
| MM-IMDb | history | 100 % | A1m5 | FactorCL | -1.7 [-4.4, +1.2] | level |
| MM-IMDb | history | 100 % | A1m5 | CLIP-style | -1.0 [-3.5, +1.6] | level |
| MM-IMDb | history | 100 % | A1m5 | GMC | -0.6 [-3.5, +2.2] | level |
| MM-IMDb | history | 100 % | 54E | P, four heads | +0.2 [-1.5, +1.7] | level |
| MM-IMDb | history | 100 % | 54E | P | -3.3 [-5.1, -1.6] | worse |
| MM-IMDb | history | 100 % | 54E | SimCLR | -5.6 [-8.1, -3.1] | worse |
| MM-IMDb | history | 100 % | 54E | CoMM | -3.5 [-6.0, -1.0] | level |
| MM-IMDb | history | 100 % | 54E | FactorCL | -1.5 [-4.0, +1.1] | level |
| MM-IMDb | history | 100 % | 54E | CLIP-style | -0.8 [-3.2, +1.6] | level |
| MM-IMDb | history | 100 % | 54E | GMC | -0.4 [-3.1, +2.1] | level |
| MM-IMDb | history | 100 % | 54Em5 | P, four heads | +0.4 [-1.2, +2.0] | level |
| MM-IMDb | history | 100 % | 54Em5 | P | -3.1 [-4.7, -1.4] | worse |
| MM-IMDb | history | 100 % | 54Em5 | SimCLR | -5.4 [-8.1, -2.7] | worse |
| MM-IMDb | history | 100 % | 54Em5 | CoMM | -3.3 [-5.8, -0.8] | level |
| MM-IMDb | history | 100 % | 54Em5 | FactorCL | -1.4 [-4.0, +1.2] | level |
| MM-IMDb | history | 100 % | 54Em5 | CLIP-style | -0.7 [-3.0, +1.8] | level |
| MM-IMDb | history | 100 % | 54Em5 | GMC | -0.3 [-2.9, +2.5] | level |
| MM-IMDb | horror | 100 % | A1 | P, four heads | +0.3 [-0.3, +0.8] | level |
| MM-IMDb | horror | 100 % | A1 | P | -0.5 [-1.3, +0.3] | level |
| MM-IMDb | horror | 100 % | A1 | SimCLR | +0.1 [-0.8, +1.0] | level |
| MM-IMDb | horror | 100 % | A1 | CoMM | +0.0 [-1.1, +1.2] | level |
| MM-IMDb | horror | 100 % | A1 | FactorCL | -0.6 [-1.7, +0.4] | level |
| MM-IMDb | horror | 100 % | A1 | CLIP-style | -0.3 [-1.2, +0.7] | level |
| MM-IMDb | horror | 100 % | A1 | GMC | +0.1 [-1.2, +1.3] | level |
| MM-IMDb | horror | 100 % | A1m5 | P, four heads | -0.0 [-0.7, +0.6] | level |
| MM-IMDb | horror | 100 % | A1m5 | P | -0.8 [-1.5, -0.1] | worse |
| MM-IMDb | horror | 100 % | A1m5 | SimCLR | -0.2 [-1.1, +0.7] | level |
| MM-IMDb | horror | 100 % | A1m5 | CoMM | -0.2 [-1.3, +0.8] | level |
| MM-IMDb | horror | 100 % | A1m5 | FactorCL | -0.9 [-2.0, +0.1] | level |
| MM-IMDb | horror | 100 % | A1m5 | CLIP-style | -0.6 [-1.5, +0.3] | level |
| MM-IMDb | horror | 100 % | A1m5 | GMC | -0.2 [-1.4, +1.0] | level |
| MM-IMDb | horror | 100 % | 54E | P, four heads | +0.5 [-0.2, +1.2] | level |
| MM-IMDb | horror | 100 % | 54E | P | -0.3 [-0.9, +0.4] | level |
| MM-IMDb | horror | 100 % | 54E | SimCLR | +0.3 [-0.5, +1.2] | level |
| MM-IMDb | horror | 100 % | 54E | CoMM | +0.3 [-0.6, +1.2] | level |
| MM-IMDb | horror | 100 % | 54E | FactorCL | -0.4 [-1.4, +0.5] | level |
| MM-IMDb | horror | 100 % | 54E | CLIP-style | -0.0 [-0.9, +0.8] | level |
| MM-IMDb | horror | 100 % | 54E | GMC | +0.3 [-0.7, +1.4] | level |
| MM-IMDb | horror | 100 % | 54Em5 | P, four heads | +0.0 [-0.7, +0.8] | level |
| MM-IMDb | horror | 100 % | 54Em5 | P | -0.8 [-1.5, -0.0] | worse |
| MM-IMDb | horror | 100 % | 54Em5 | SimCLR | -0.2 [-1.0, +0.7] | level |
| MM-IMDb | horror | 100 % | 54Em5 | CoMM | -0.2 [-1.1, +0.8] | level |
| MM-IMDb | horror | 100 % | 54Em5 | FactorCL | -0.9 [-1.8, -0.0] | worse |
| MM-IMDb | horror | 100 % | 54Em5 | CLIP-style | -0.5 [-1.3, +0.3] | level |
| MM-IMDb | horror | 100 % | 54Em5 | GMC | -0.2 [-1.2, +0.8] | level |
| MM-IMDb | music | 100 % | A1 | P, four heads | +0.2 [-1.4, +1.7] | level |
| MM-IMDb | music | 100 % | A1 | P | -3.5 [-5.1, -1.7] | worse |
| MM-IMDb | music | 100 % | A1 | SimCLR | -2.4 [-4.9, +0.3] | level |
| MM-IMDb | music | 100 % | A1 | CoMM | -3.1 [-5.6, -0.5] | worse |
| MM-IMDb | music | 100 % | A1 | FactorCL | -0.8 [-3.7, +2.0] | level |
| MM-IMDb | music | 100 % | A1 | CLIP-style | -2.3 [-4.7, +0.0] | level |
| MM-IMDb | music | 100 % | A1 | GMC | -0.6 [-3.3, +2.1] | level |
| MM-IMDb | music | 100 % | A1m5 | P, four heads | -0.4 [-2.1, +1.4] | level |
| MM-IMDb | music | 100 % | A1m5 | P | -4.1 [-5.7, -2.2] | worse |
| MM-IMDb | music | 100 % | A1m5 | SimCLR | -2.9 [-5.6, -0.0] | worse |
| MM-IMDb | music | 100 % | A1m5 | CoMM | -3.6 [-6.2, -1.0] | level |
| MM-IMDb | music | 100 % | A1m5 | FactorCL | -1.4 [-4.3, +1.3] | level |
| MM-IMDb | music | 100 % | A1m5 | CLIP-style | -2.9 [-5.2, -0.4] | worse |
| MM-IMDb | music | 100 % | A1m5 | GMC | -1.2 [-3.8, +1.8] | level |
| MM-IMDb | music | 100 % | 54E | P, four heads | +0.9 [-0.5, +2.4] | level |
| MM-IMDb | music | 100 % | 54E | P | -2.8 [-4.2, -1.1] | worse |
| MM-IMDb | music | 100 % | 54E | SimCLR | -1.7 [-3.9, +0.6] | level |
| MM-IMDb | music | 100 % | 54E | CoMM | -2.4 [-4.9, +0.2] | level |
| MM-IMDb | music | 100 % | 54E | FactorCL | -0.2 [-3.0, +2.8] | level |
| MM-IMDb | music | 100 % | 54E | CLIP-style | -1.6 [-4.0, +0.8] | level |
| MM-IMDb | music | 100 % | 54E | GMC | +0.1 [-2.4, +2.8] | level |
| MM-IMDb | music | 100 % | 54Em5 | P, four heads | -0.4 [-2.3, +1.4] | level |
| MM-IMDb | music | 100 % | 54Em5 | P | -4.1 [-5.7, -2.4] | worse |
| MM-IMDb | music | 100 % | 54Em5 | SimCLR | -3.0 [-5.6, -0.1] | worse |
| MM-IMDb | music | 100 % | 54Em5 | CoMM | -3.6 [-6.2, -0.8] | worse |
| MM-IMDb | music | 100 % | 54Em5 | FactorCL | -1.4 [-4.4, +1.7] | level |
| MM-IMDb | music | 100 % | 54Em5 | CLIP-style | -2.9 [-5.2, -0.5] | worse |
| MM-IMDb | music | 100 % | 54Em5 | GMC | -1.2 [-3.6, +1.5] | level |
| MM-IMDb | musical | 100 % | A1 | P, four heads | -1.0 [-2.6, +0.4] | level |
| MM-IMDb | musical | 100 % | A1 | P | -3.0 [-4.9, -1.3] | worse |
| MM-IMDb | musical | 100 % | A1 | SimCLR | -0.9 [-3.5, +1.5] | level |
| MM-IMDb | musical | 100 % | A1 | CoMM | -0.3 [-2.8, +2.2] | level |
| MM-IMDb | musical | 100 % | A1 | FactorCL | -2.7 [-5.6, +0.3] | level |
| MM-IMDb | musical | 100 % | A1 | CLIP-style | -3.8 [-6.1, -1.7] | worse |
| MM-IMDb | musical | 100 % | A1 | GMC | -0.4 [-3.3, +2.5] | level |
| MM-IMDb | musical | 100 % | A1m5 | P, four heads | -0.1 [-1.9, +1.4] | level |
| MM-IMDb | musical | 100 % | A1m5 | P | -2.2 [-3.9, -0.8] | worse |
| MM-IMDb | musical | 100 % | A1m5 | SimCLR | -0.1 [-2.5, +2.1] | level |
| MM-IMDb | musical | 100 % | A1m5 | CoMM | +0.5 [-1.8, +2.8] | level |
| MM-IMDb | musical | 100 % | A1m5 | FactorCL | -1.9 [-4.5, +1.2] | level |
| MM-IMDb | musical | 100 % | A1m5 | CLIP-style | -3.0 [-5.0, -0.9] | worse |
| MM-IMDb | musical | 100 % | A1m5 | GMC | +0.4 [-2.5, +3.4] | level |
| MM-IMDb | musical | 100 % | 54E | P, four heads | +0.5 [-1.4, +2.3] | level |
| MM-IMDb | musical | 100 % | 54E | P | -1.5 [-3.2, -0.0] | worse |
| MM-IMDb | musical | 100 % | 54E | SimCLR | +0.6 [-2.0, +3.1] | level |
| MM-IMDb | musical | 100 % | 54E | CoMM | +1.2 [-1.0, +3.3] | level |
| MM-IMDb | musical | 100 % | 54E | FactorCL | -1.2 [-3.9, +1.6] | level |
| MM-IMDb | musical | 100 % | 54E | CLIP-style | -2.3 [-4.2, -0.4] | level |
| MM-IMDb | musical | 100 % | 54E | GMC | +1.1 [-1.6, +3.9] | level |
| MM-IMDb | musical | 100 % | 54Em5 | P, four heads | -0.9 [-2.8, +0.7] | level |
| MM-IMDb | musical | 100 % | 54Em5 | P | -3.0 [-5.0, -1.4] | worse |
| MM-IMDb | musical | 100 % | 54Em5 | SimCLR | -0.8 [-3.6, +1.8] | level |
| MM-IMDb | musical | 100 % | 54Em5 | CoMM | -0.3 [-2.7, +2.0] | level |
| MM-IMDb | musical | 100 % | 54Em5 | FactorCL | -2.7 [-5.5, +0.3] | level |
| MM-IMDb | musical | 100 % | 54Em5 | CLIP-style | -3.8 [-5.9, -1.7] | worse |
| MM-IMDb | musical | 100 % | 54Em5 | GMC | -0.4 [-3.4, +2.3] | level |
| MM-IMDb | mystery | 100 % | A1 | P, four heads | -0.1 [-1.4, +1.2] | level |
| MM-IMDb | mystery | 100 % | A1 | P | +0.1 [-1.4, +1.6] | level |
| MM-IMDb | mystery | 100 % | A1 | SimCLR | -1.9 [-3.4, -0.2] | worse |
| MM-IMDb | mystery | 100 % | A1 | CoMM | -0.4 [-2.1, +1.3] | level |
| MM-IMDb | mystery | 100 % | A1 | FactorCL | +2.0 [+0.0, +4.0] | better |
| MM-IMDb | mystery | 100 % | A1 | CLIP-style | +0.5 [-1.4, +2.3] | level |
| MM-IMDb | mystery | 100 % | A1 | GMC | +3.1 [+1.0, +5.1] | better |
| MM-IMDb | mystery | 100 % | A1m5 | P, four heads | +0.3 [-0.9, +1.5] | level |
| MM-IMDb | mystery | 100 % | A1m5 | P | +0.5 [-0.9, +2.0] | level |
| MM-IMDb | mystery | 100 % | A1m5 | SimCLR | -1.4 [-3.0, +0.3] | level |
| MM-IMDb | mystery | 100 % | A1m5 | CoMM | +0.0 [-1.6, +1.8] | level |
| MM-IMDb | mystery | 100 % | A1m5 | FactorCL | +2.5 [+0.4, +4.3] | better |
| MM-IMDb | mystery | 100 % | A1m5 | CLIP-style | +1.0 [-0.9, +2.8] | level |
| MM-IMDb | mystery | 100 % | A1m5 | GMC | +3.5 [+1.5, +5.4] | better |
| MM-IMDb | mystery | 100 % | 54E | P, four heads | -0.4 [-1.8, +0.9] | level |
| MM-IMDb | mystery | 100 % | 54E | P | -0.2 [-1.6, +1.3] | level |
| MM-IMDb | mystery | 100 % | 54E | SimCLR | -2.2 [-3.8, -0.4] | worse |
| MM-IMDb | mystery | 100 % | 54E | CoMM | -0.7 [-2.4, +1.0] | level |
| MM-IMDb | mystery | 100 % | 54E | FactorCL | +1.8 [-0.4, +3.7] | level |
| MM-IMDb | mystery | 100 % | 54E | CLIP-style | +0.3 [-1.6, +2.0] | level |
| MM-IMDb | mystery | 100 % | 54E | GMC | +2.8 [+1.0, +4.6] | better |
| MM-IMDb | mystery | 100 % | 54Em5 | P, four heads | +0.1 [-1.4, +1.4] | level |
| MM-IMDb | mystery | 100 % | 54Em5 | P | +0.2 [-1.2, +1.8] | level |
| MM-IMDb | mystery | 100 % | 54Em5 | SimCLR | -1.7 [-3.4, -0.0] | worse |
| MM-IMDb | mystery | 100 % | 54Em5 | CoMM | -0.3 [-1.8, +1.6] | level |
| MM-IMDb | mystery | 100 % | 54Em5 | FactorCL | +2.2 [+0.2, +4.3] | level |
| MM-IMDb | mystery | 100 % | 54Em5 | CLIP-style | +0.7 [-1.2, +2.6] | level |
| MM-IMDb | mystery | 100 % | 54Em5 | GMC | +3.2 [+1.3, +5.1] | better |
| MM-IMDb | romance | 100 % | A1 | P, four heads | +1.3 [+0.7, +2.0] | better |
| MM-IMDb | romance | 100 % | A1 | P | +0.3 [-0.5, +1.0] | level |
| MM-IMDb | romance | 100 % | A1 | SimCLR | -0.6 [-1.4, +0.2] | level |
| MM-IMDb | romance | 100 % | A1 | CoMM | -0.3 [-1.3, +0.7] | level |
| MM-IMDb | romance | 100 % | A1 | FactorCL | -0.5 [-1.4, +0.5] | level |
| MM-IMDb | romance | 100 % | A1 | CLIP-style | +0.4 [-0.6, +1.4] | level |
| MM-IMDb | romance | 100 % | A1 | GMC | +0.4 [-0.6, +1.5] | level |
| MM-IMDb | romance | 100 % | A1m5 | P, four heads | +1.0 [+0.3, +1.6] | better |
| MM-IMDb | romance | 100 % | A1m5 | P | -0.1 [-0.9, +0.7] | level |
| MM-IMDb | romance | 100 % | A1m5 | SimCLR | -1.0 [-1.8, -0.2] | level |
| MM-IMDb | romance | 100 % | A1m5 | CoMM | -0.6 [-1.5, +0.4] | level |
| MM-IMDb | romance | 100 % | A1m5 | FactorCL | -0.8 [-1.7, +0.2] | level |
| MM-IMDb | romance | 100 % | A1m5 | CLIP-style | +0.0 [-0.9, +1.0] | level |
| MM-IMDb | romance | 100 % | A1m5 | GMC | +0.1 [-1.0, +1.1] | level |
| MM-IMDb | romance | 100 % | 54E | P, four heads | +1.7 [+1.0, +2.4] | better |
| MM-IMDb | romance | 100 % | 54E | P | +0.6 [-0.0, +1.3] | level |
| MM-IMDb | romance | 100 % | 54E | SimCLR | -0.3 [-1.0, +0.5] | level |
| MM-IMDb | romance | 100 % | 54E | CoMM | +0.1 [-0.8, +1.0] | level |
| MM-IMDb | romance | 100 % | 54E | FactorCL | -0.1 [-0.9, +0.8] | level |
| MM-IMDb | romance | 100 % | 54E | CLIP-style | +0.8 [-0.2, +1.6] | level |
| MM-IMDb | romance | 100 % | 54E | GMC | +0.8 [-0.1, +1.8] | level |
| MM-IMDb | romance | 100 % | 54Em5 | P, four heads | +1.3 [+0.6, +2.1] | better |
| MM-IMDb | romance | 100 % | 54Em5 | P | +0.3 [-0.5, +1.1] | level |
| MM-IMDb | romance | 100 % | 54Em5 | SimCLR | -0.6 [-1.4, +0.2] | level |
| MM-IMDb | romance | 100 % | 54Em5 | CoMM | -0.2 [-1.3, +0.7] | level |
| MM-IMDb | romance | 100 % | 54Em5 | FactorCL | -0.5 [-1.4, +0.4] | level |
| MM-IMDb | romance | 100 % | 54Em5 | CLIP-style | +0.4 [-0.6, +1.3] | level |
| MM-IMDb | romance | 100 % | 54Em5 | GMC | +0.4 [-0.6, +1.4] | level |
| MM-IMDb | sci-fi | 100 % | A1 | P, four heads | +1.7 [+0.7, +2.6] | better |
| MM-IMDb | sci-fi | 100 % | A1 | P | -0.2 [-1.2, +0.9] | level |
| MM-IMDb | sci-fi | 100 % | A1 | SimCLR | +0.3 [-0.7, +1.3] | level |
| MM-IMDb | sci-fi | 100 % | A1 | CoMM | +2.0 [+0.6, +3.4] | better |
| MM-IMDb | sci-fi | 100 % | A1 | FactorCL | +0.3 [-1.1, +1.7] | level |
| MM-IMDb | sci-fi | 100 % | A1 | CLIP-style | -0.5 [-1.7, +0.8] | level |
| MM-IMDb | sci-fi | 100 % | A1 | GMC | +1.9 [+0.6, +3.3] | better |
| MM-IMDb | sci-fi | 100 % | A1m5 | P, four heads | +1.4 [+0.5, +2.2] | better |
| MM-IMDb | sci-fi | 100 % | A1m5 | P | -0.5 [-1.4, +0.6] | level |
| MM-IMDb | sci-fi | 100 % | A1m5 | SimCLR | -0.0 [-1.1, +1.1] | level |
| MM-IMDb | sci-fi | 100 % | A1m5 | CoMM | +1.7 [+0.3, +3.1] | level |
| MM-IMDb | sci-fi | 100 % | A1m5 | FactorCL | -0.0 [-1.4, +1.3] | level |
| MM-IMDb | sci-fi | 100 % | A1m5 | CLIP-style | -0.8 [-1.9, +0.4] | level |
| MM-IMDb | sci-fi | 100 % | A1m5 | GMC | +1.6 [+0.4, +3.0] | better |
| MM-IMDb | sci-fi | 100 % | 54E | P, four heads | +1.2 [+0.2, +2.3] | better |
| MM-IMDb | sci-fi | 100 % | 54E | P | -0.6 [-1.6, +0.3] | level |
| MM-IMDb | sci-fi | 100 % | 54E | SimCLR | -0.2 [-1.2, +0.7] | level |
| MM-IMDb | sci-fi | 100 % | 54E | CoMM | +1.5 [+0.2, +2.9] | level |
| MM-IMDb | sci-fi | 100 % | 54E | FactorCL | -0.1 [-1.5, +1.1] | level |
| MM-IMDb | sci-fi | 100 % | 54E | CLIP-style | -0.9 [-2.0, +0.2] | level |
| MM-IMDb | sci-fi | 100 % | 54E | GMC | +1.5 [+0.2, +2.8] | better |
| MM-IMDb | sci-fi | 100 % | 54Em5 | P, four heads | +0.9 [-0.1, +1.9] | level |
| MM-IMDb | sci-fi | 100 % | 54Em5 | P | -1.0 [-1.9, -0.1] | level |
| MM-IMDb | sci-fi | 100 % | 54Em5 | SimCLR | -0.5 [-1.6, +0.6] | level |
| MM-IMDb | sci-fi | 100 % | 54Em5 | CoMM | +1.2 [-0.1, +2.6] | level |
| MM-IMDb | sci-fi | 100 % | 54Em5 | FactorCL | -0.5 [-1.8, +0.9] | level |
| MM-IMDb | sci-fi | 100 % | 54Em5 | CLIP-style | -1.2 [-2.3, -0.1] | level |
| MM-IMDb | sci-fi | 100 % | 54Em5 | GMC | +1.2 [-0.0, +2.4] | level |
| MM-IMDb | short | 100 % | A1 | P, four heads | +1.7 [-0.5, +3.5] | level |
| MM-IMDb | short | 100 % | A1 | P | -2.6 [-5.4, +0.2] | level |
| MM-IMDb | short | 100 % | A1 | SimCLR | -4.5 [-7.6, -0.9] | level |
| MM-IMDb | short | 100 % | A1 | CoMM | +0.9 [-2.8, +4.7] | level |
| MM-IMDb | short | 100 % | A1 | FactorCL | -2.4 [-6.3, +1.4] | level |
| MM-IMDb | short | 100 % | A1 | CLIP-style | -3.8 [-7.7, +0.1] | level |
| MM-IMDb | short | 100 % | A1 | GMC | +2.5 [-1.8, +7.2] | level |
| MM-IMDb | short | 100 % | A1m5 | P, four heads | +2.6 [+0.5, +4.3] | level |
| MM-IMDb | short | 100 % | A1m5 | P | -1.6 [-4.8, +1.2] | level |
| MM-IMDb | short | 100 % | A1m5 | SimCLR | -3.5 [-7.0, +0.3] | level |
| MM-IMDb | short | 100 % | A1m5 | CoMM | +1.8 [-2.0, +5.4] | level |
| MM-IMDb | short | 100 % | A1m5 | FactorCL | -1.4 [-5.5, +2.7] | level |
| MM-IMDb | short | 100 % | A1m5 | CLIP-style | -2.8 [-7.0, +1.3] | level |
| MM-IMDb | short | 100 % | A1m5 | GMC | +3.4 [-1.0, +7.9] | level |
| MM-IMDb | short | 100 % | 54E | P, four heads | -0.5 [-4.3, +2.4] | level |
| MM-IMDb | short | 100 % | 54E | P | -4.8 [-8.2, -1.4] | worse |
| MM-IMDb | short | 100 % | 54E | SimCLR | -6.7 [-9.7, -3.1] | worse |
| MM-IMDb | short | 100 % | 54E | CoMM | -1.3 [-4.7, +2.0] | level |
| MM-IMDb | short | 100 % | 54E | FactorCL | -4.6 [-8.7, -0.8] | worse |
| MM-IMDb | short | 100 % | 54E | CLIP-style | -6.0 [-9.9, -2.2] | worse |
| MM-IMDb | short | 100 % | 54E | GMC | +0.3 [-3.7, +4.6] | level |
| MM-IMDb | short | 100 % | 54Em5 | P, four heads | +2.6 [-0.4, +5.1] | level |
| MM-IMDb | short | 100 % | 54Em5 | P | -1.7 [-5.2, +1.5] | level |
| MM-IMDb | short | 100 % | 54Em5 | SimCLR | -3.5 [-7.2, -0.1] | level |
| MM-IMDb | short | 100 % | 54Em5 | CoMM | +1.8 [-2.0, +4.9] | level |
| MM-IMDb | short | 100 % | 54Em5 | FactorCL | -1.5 [-5.8, +2.1] | level |
| MM-IMDb | short | 100 % | 54Em5 | CLIP-style | -2.8 [-7.4, +1.0] | level |
| MM-IMDb | short | 100 % | 54Em5 | GMC | +3.4 [-1.2, +7.8] | level |
| MM-IMDb | sport | 100 % | A1 | P, four heads | +0.4 [-1.1, +1.9] | level |
| MM-IMDb | sport | 100 % | A1 | P | -4.1 [-6.0, -2.4] | worse |
| MM-IMDb | sport | 100 % | A1 | SimCLR | -2.8 [-5.8, -0.1] | worse |
| MM-IMDb | sport | 100 % | A1 | CoMM | -1.2 [-3.5, +0.9] | level |
| MM-IMDb | sport | 100 % | A1 | FactorCL | +0.0 [-2.7, +3.0] | level |
| MM-IMDb | sport | 100 % | A1 | CLIP-style | -2.3 [-4.2, -0.5] | level |
| MM-IMDb | sport | 100 % | A1 | GMC | +0.6 [-2.5, +3.3] | level |
| MM-IMDb | sport | 100 % | A1m5 | P, four heads | +0.8 [-0.5, +2.1] | level |
| MM-IMDb | sport | 100 % | A1m5 | P | -3.7 [-5.4, -2.1] | worse |
| MM-IMDb | sport | 100 % | A1m5 | SimCLR | -2.4 [-5.3, +0.4] | level |
| MM-IMDb | sport | 100 % | A1m5 | CoMM | -0.8 [-3.1, +1.5] | level |
| MM-IMDb | sport | 100 % | A1m5 | FactorCL | +0.4 [-2.3, +3.2] | level |
| MM-IMDb | sport | 100 % | A1m5 | CLIP-style | -1.9 [-3.9, -0.1] | worse |
| MM-IMDb | sport | 100 % | A1m5 | GMC | +1.0 [-1.9, +3.7] | level |
| MM-IMDb | sport | 100 % | 54E | P, four heads | +1.9 [+0.4, +3.4] | better |
| MM-IMDb | sport | 100 % | 54E | P | -2.7 [-4.3, -1.0] | worse |
| MM-IMDb | sport | 100 % | 54E | SimCLR | -1.4 [-4.1, +1.4] | level |
| MM-IMDb | sport | 100 % | 54E | CoMM | +0.2 [-2.1, +2.4] | level |
| MM-IMDb | sport | 100 % | 54E | FactorCL | +1.5 [-1.4, +4.3] | level |
| MM-IMDb | sport | 100 % | 54E | CLIP-style | -0.8 [-2.7, +1.0] | level |
| MM-IMDb | sport | 100 % | 54E | GMC | +2.1 [-0.9, +4.5] | level |
| MM-IMDb | sport | 100 % | 54Em5 | P, four heads | +1.9 [+0.2, +3.5] | better |
| MM-IMDb | sport | 100 % | 54Em5 | P | -2.7 [-4.3, -1.0] | worse |
| MM-IMDb | sport | 100 % | 54Em5 | SimCLR | -1.4 [-4.2, +1.6] | level |
| MM-IMDb | sport | 100 % | 54Em5 | CoMM | +0.2 [-2.0, +2.6] | level |
| MM-IMDb | sport | 100 % | 54Em5 | FactorCL | +1.5 [-1.3, +4.4] | level |
| MM-IMDb | sport | 100 % | 54Em5 | CLIP-style | -0.8 [-2.7, +0.9] | level |
| MM-IMDb | sport | 100 % | 54Em5 | GMC | +2.1 [-0.6, +4.5] | level |
| MM-IMDb | thriller | 100 % | A1 | P, four heads | +1.4 [+0.7, +2.0] | better |
| MM-IMDb | thriller | 100 % | A1 | P | +0.7 [+0.0, +1.5] | better |
| MM-IMDb | thriller | 100 % | A1 | SimCLR | -0.6 [-1.5, +0.2] | level |
| MM-IMDb | thriller | 100 % | A1 | CoMM | -0.1 [-1.0, +0.9] | level |
| MM-IMDb | thriller | 100 % | A1 | FactorCL | -0.5 [-1.4, +0.5] | level |
| MM-IMDb | thriller | 100 % | A1 | CLIP-style | +0.4 [-0.5, +1.3] | level |
| MM-IMDb | thriller | 100 % | A1 | GMC | +0.6 [-0.4, +1.6] | level |
| MM-IMDb | thriller | 100 % | A1m5 | P, four heads | +1.3 [+0.7, +1.9] | better |
| MM-IMDb | thriller | 100 % | A1m5 | P | +0.6 [-0.1, +1.4] | level |
| MM-IMDb | thriller | 100 % | A1m5 | SimCLR | -0.7 [-1.6, +0.1] | level |
| MM-IMDb | thriller | 100 % | A1m5 | CoMM | -0.2 [-1.1, +0.8] | level |
| MM-IMDb | thriller | 100 % | A1m5 | FactorCL | -0.5 [-1.5, +0.4] | level |
| MM-IMDb | thriller | 100 % | A1m5 | CLIP-style | +0.3 [-0.6, +1.2] | level |
| MM-IMDb | thriller | 100 % | A1m5 | GMC | +0.5 [-0.5, +1.5] | level |
| MM-IMDb | thriller | 100 % | 54E | P, four heads | +1.3 [+0.6, +2.1] | better |
| MM-IMDb | thriller | 100 % | 54E | P | +0.7 [-0.0, +1.4] | level |
| MM-IMDb | thriller | 100 % | 54E | SimCLR | -0.7 [-1.5, +0.1] | level |
| MM-IMDb | thriller | 100 % | 54E | CoMM | -0.2 [-1.1, +0.7] | level |
| MM-IMDb | thriller | 100 % | 54E | FactorCL | -0.5 [-1.5, +0.4] | level |
| MM-IMDb | thriller | 100 % | 54E | CLIP-style | +0.3 [-0.6, +1.2] | level |
| MM-IMDb | thriller | 100 % | 54E | GMC | +0.5 [-0.5, +1.4] | level |
| MM-IMDb | thriller | 100 % | 54Em5 | P, four heads | +1.2 [+0.5, +2.0] | better |
| MM-IMDb | thriller | 100 % | 54Em5 | P | +0.6 [-0.1, +1.3] | level |
| MM-IMDb | thriller | 100 % | 54Em5 | SimCLR | -0.8 [-1.6, +0.0] | level |
| MM-IMDb | thriller | 100 % | 54Em5 | CoMM | -0.3 [-1.1, +0.7] | level |
| MM-IMDb | thriller | 100 % | 54Em5 | FactorCL | -0.6 [-1.6, +0.4] | level |
| MM-IMDb | thriller | 100 % | 54Em5 | CLIP-style | +0.2 [-0.7, +1.2] | level |
| MM-IMDb | thriller | 100 % | 54Em5 | GMC | +0.4 [-0.6, +1.3] | level |
| MM-IMDb | war | 100 % | A1 | P, four heads | +1.1 [-0.0, +2.4] | level |
| MM-IMDb | war | 100 % | A1 | P | -2.2 [-3.4, -0.9] | worse |
| MM-IMDb | war | 100 % | A1 | SimCLR | -2.9 [-4.4, -1.2] | worse |
| MM-IMDb | war | 100 % | A1 | CoMM | -0.8 [-2.7, +1.2] | level |
| MM-IMDb | war | 100 % | A1 | FactorCL | -0.7 [-2.7, +1.4] | level |
| MM-IMDb | war | 100 % | A1 | CLIP-style | -1.4 [-3.0, +0.2] | level |
| MM-IMDb | war | 100 % | A1 | GMC | -0.1 [-1.9, +2.1] | level |
| MM-IMDb | war | 100 % | A1m5 | P, four heads | +1.6 [+0.5, +2.8] | better |
| MM-IMDb | war | 100 % | A1m5 | P | -1.8 [-2.9, -0.7] | worse |
| MM-IMDb | war | 100 % | A1m5 | SimCLR | -2.4 [-4.1, -0.9] | worse |
| MM-IMDb | war | 100 % | A1m5 | CoMM | -0.3 [-2.2, +1.5] | level |
| MM-IMDb | war | 100 % | A1m5 | FactorCL | -0.2 [-2.2, +1.6] | level |
| MM-IMDb | war | 100 % | A1m5 | CLIP-style | -1.0 [-2.4, +0.6] | level |
| MM-IMDb | war | 100 % | A1m5 | GMC | +0.4 [-1.4, +2.2] | level |
| MM-IMDb | war | 100 % | 54E | P, four heads | +0.1 [-1.4, +1.5] | level |
| MM-IMDb | war | 100 % | 54E | P | -3.3 [-4.6, -1.8] | worse |
| MM-IMDb | war | 100 % | 54E | SimCLR | -3.9 [-5.4, -2.5] | worse |
| MM-IMDb | war | 100 % | 54E | CoMM | -1.8 [-3.8, +0.3] | level |
| MM-IMDb | war | 100 % | 54E | FactorCL | -1.7 [-3.8, +0.3] | level |
| MM-IMDb | war | 100 % | 54E | CLIP-style | -2.5 [-3.9, -0.8] | level |
| MM-IMDb | war | 100 % | 54E | GMC | -1.1 [-3.0, +0.9] | level |
| MM-IMDb | war | 100 % | 54Em5 | P, four heads | +0.3 [-0.9, +1.6] | level |
| MM-IMDb | war | 100 % | 54Em5 | P | -3.0 [-4.3, -1.7] | worse |
| MM-IMDb | war | 100 % | 54Em5 | SimCLR | -3.7 [-5.1, -2.3] | worse |
| MM-IMDb | war | 100 % | 54Em5 | CoMM | -1.6 [-3.6, +0.4] | level |
| MM-IMDb | war | 100 % | 54Em5 | FactorCL | -1.5 [-3.5, +0.4] | level |
| MM-IMDb | war | 100 % | 54Em5 | CLIP-style | -2.2 [-3.7, -0.6] | worse |
| MM-IMDb | war | 100 % | 54Em5 | GMC | -0.9 [-2.6, +1.0] | level |
| MM-IMDb | western | 100 % | A1 | P, four heads | -0.3 [-1.3, +0.6] | level |
| MM-IMDb | western | 100 % | A1 | P | -2.4 [-3.8, -1.1] | worse |
| MM-IMDb | western | 100 % | A1 | SimCLR | -1.0 [-2.8, +0.8] | level |
| MM-IMDb | western | 100 % | A1 | CoMM | -2.0 [-3.9, -0.1] | worse |
| MM-IMDb | western | 100 % | A1 | FactorCL | -0.1 [-1.9, +1.8] | level |
| MM-IMDb | western | 100 % | A1 | CLIP-style | -2.3 [-3.9, -0.7] | worse |
| MM-IMDb | western | 100 % | A1 | GMC | -0.5 [-2.4, +1.4] | level |
| MM-IMDb | western | 100 % | A1m5 | P, four heads | +0.8 [-0.3, +1.8] | level |
| MM-IMDb | western | 100 % | A1m5 | P | -1.3 [-2.7, -0.0] | worse |
| MM-IMDb | western | 100 % | A1m5 | SimCLR | +0.0 [-1.5, +1.9] | level |
| MM-IMDb | western | 100 % | A1m5 | CoMM | -1.0 [-2.8, +0.9] | level |
| MM-IMDb | western | 100 % | A1m5 | FactorCL | +1.0 [-0.7, +2.8] | level |
| MM-IMDb | western | 100 % | A1m5 | CLIP-style | -1.3 [-2.9, +0.4] | level |
| MM-IMDb | western | 100 % | A1m5 | GMC | +0.5 [-1.3, +2.3] | level |
| MM-IMDb | western | 100 % | 54E | P, four heads | -0.5 [-1.8, +0.7] | level |
| MM-IMDb | western | 100 % | 54E | P | -2.6 [-4.0, -1.4] | worse |
| MM-IMDb | western | 100 % | 54E | SimCLR | -1.2 [-2.9, +0.4] | level |
| MM-IMDb | western | 100 % | 54E | CoMM | -2.2 [-4.2, -0.4] | worse |
| MM-IMDb | western | 100 % | 54E | FactorCL | -0.3 [-2.1, +1.4] | level |
| MM-IMDb | western | 100 % | 54E | CLIP-style | -2.5 [-4.1, -1.0] | worse |
| MM-IMDb | western | 100 % | 54E | GMC | -0.8 [-2.6, +1.1] | level |
| MM-IMDb | western | 100 % | 54Em5 | P, four heads | -0.7 [-1.8, +0.4] | level |
| MM-IMDb | western | 100 % | 54Em5 | P | -2.8 [-4.3, -1.4] | worse |
| MM-IMDb | western | 100 % | 54Em5 | SimCLR | -1.4 [-3.3, +0.4] | level |
| MM-IMDb | western | 100 % | 54Em5 | CoMM | -2.5 [-4.3, -0.6] | worse |
| MM-IMDb | western | 100 % | 54Em5 | FactorCL | -0.5 [-2.2, +1.3] | level |
| MM-IMDb | western | 100 % | 54Em5 | CLIP-style | -2.7 [-4.4, -1.2] | worse |
| MM-IMDb | western | 100 % | 54Em5 | GMC | -1.0 [-2.8, +0.9] | level |
| MM-IMDb | mean over genres | 100 % | A1 | P, four heads | +1.2 [+0.9, +1.5] | better |
| MM-IMDb | mean over genres | 100 % | A1 | P | -0.8 [-1.4, -0.4] | worse |
| MM-IMDb | mean over genres | 100 % | A1 | SimCLR | -1.2 [-1.8, -0.6] | worse |
| MM-IMDb | mean over genres | 100 % | A1 | CoMM | +0.1 [-0.4, +0.5] | level |
| MM-IMDb | mean over genres | 100 % | A1 | FactorCL | -0.8 [-1.4, -0.3] | worse |
| MM-IMDb | mean over genres | 100 % | A1 | CLIP-style | -0.8 [-1.5, -0.2] | worse |
| MM-IMDb | mean over genres | 100 % | A1 | GMC | +1.2 [+0.6, +1.7] | better |
| MM-IMDb | mean over genres | 100 % | A1m5 | P, four heads | +1.5 [+1.1, +2.0] | better |
| MM-IMDb | mean over genres | 100 % | A1m5 | P | -0.5 [-1.0, -0.0] | worse |
| MM-IMDb | mean over genres | 100 % | A1m5 | SimCLR | -0.9 [-1.5, -0.3] | worse |
| MM-IMDb | mean over genres | 100 % | A1m5 | CoMM | +0.4 [-0.1, +1.0] | level |
| MM-IMDb | mean over genres | 100 % | A1m5 | FactorCL | -0.5 [-1.0, +0.0] | level |
| MM-IMDb | mean over genres | 100 % | A1m5 | CLIP-style | -0.5 [-1.0, +0.0] | level |
| MM-IMDb | mean over genres | 100 % | A1m5 | GMC | +1.5 [+0.8, +2.3] | better |
| MM-IMDb | mean over genres | 100 % | 54E | P, four heads | +0.9 [+0.7, +1.2] | better |
| MM-IMDb | mean over genres | 100 % | 54E | P | -1.1 [-1.5, -0.6] | worse |
| MM-IMDb | mean over genres | 100 % | 54E | SimCLR | -1.4 [-2.2, -0.7] | worse |
| MM-IMDb | mean over genres | 100 % | 54E | CoMM | -0.1 [-0.6, +0.3] | level |
| MM-IMDb | mean over genres | 100 % | 54E | FactorCL | -1.0 [-1.7, -0.4] | worse |
| MM-IMDb | mean over genres | 100 % | 54E | CLIP-style | -1.0 [-1.6, -0.5] | worse |
| MM-IMDb | mean over genres | 100 % | 54E | GMC | +0.9 [+0.5, +1.5] | better |
| MM-IMDb | mean over genres | 100 % | 54Em5 | P, four heads | +0.9 [+0.5, +1.3] | better |
| MM-IMDb | mean over genres | 100 % | 54Em5 | P | -1.1 [-1.5, -0.7] | worse |
| MM-IMDb | mean over genres | 100 % | 54Em5 | SimCLR | -1.5 [-2.1, -0.9] | worse |
| MM-IMDb | mean over genres | 100 % | 54Em5 | CoMM | -0.2 [-0.6, +0.3] | level |
| MM-IMDb | mean over genres | 100 % | 54Em5 | FactorCL | -1.1 [-1.7, -0.5] | worse |
| MM-IMDb | mean over genres | 100 % | 54Em5 | CLIP-style | -1.1 [-1.8, -0.5] | worse |
| MM-IMDb | mean over genres | 100 % | 54Em5 | GMC | +0.9 [+0.3, +1.6] | better |
| MM-IMDb | action | 5-10 % | A1 | P, four heads | +0.8 [+0.2, +1.5] | better |
| MM-IMDb | action | 5-10 % | A1 | P | +0.7 [-0.2, +1.6] | level |
| MM-IMDb | action | 5-10 % | A1 | SimCLR | +2.3 [+1.2, +3.3] | better |
| MM-IMDb | action | 5-10 % | A1 | CoMM | +1.0 [-0.1, +2.2] | level |
| MM-IMDb | action | 5-10 % | A1 | FactorCL | -1.3 [-2.5, -0.1] | worse |
| MM-IMDb | action | 5-10 % | A1 | CLIP-style | -0.5 [-1.5, +0.5] | level |
| MM-IMDb | action | 5-10 % | A1 | GMC | -0.6 [-1.8, +0.6] | level |
| MM-IMDb | action | 5-10 % | A1m5 | P, four heads | +1.2 [+0.5, +2.0] | better |
| MM-IMDb | action | 5-10 % | A1m5 | P | +1.0 [+0.2, +2.0] | better |
| MM-IMDb | action | 5-10 % | A1m5 | SimCLR | +2.7 [+1.6, +3.7] | better |
| MM-IMDb | action | 5-10 % | A1m5 | CoMM | +1.4 [+0.2, +2.6] | better |
| MM-IMDb | action | 5-10 % | A1m5 | FactorCL | -0.9 [-2.0, +0.4] | level |
| MM-IMDb | action | 5-10 % | A1m5 | CLIP-style | -0.1 [-1.1, +0.9] | level |
| MM-IMDb | action | 5-10 % | A1m5 | GMC | -0.2 [-1.4, +1.0] | level |
| MM-IMDb | action | 5-10 % | 54E | P, four heads | +0.4 [-0.4, +1.2] | level |
| MM-IMDb | action | 5-10 % | 54E | P | +0.2 [-0.6, +0.9] | level |
| MM-IMDb | action | 5-10 % | 54E | SimCLR | +1.8 [+0.9, +2.8] | better |
| MM-IMDb | action | 5-10 % | 54E | CoMM | +0.6 [-0.6, +1.7] | level |
| MM-IMDb | action | 5-10 % | 54E | FactorCL | -1.7 [-2.8, -0.6] | worse |
| MM-IMDb | action | 5-10 % | 54E | CLIP-style | -0.9 [-1.8, -0.1] | worse |
| MM-IMDb | action | 5-10 % | 54E | GMC | -1.0 [-2.3, +0.2] | level |
| MM-IMDb | action | 5-10 % | 54Em5 | P, four heads | +1.3 [+0.5, +2.0] | better |
| MM-IMDb | action | 5-10 % | 54Em5 | P | +1.1 [+0.3, +1.8] | better |
| MM-IMDb | action | 5-10 % | 54Em5 | SimCLR | +2.7 [+1.7, +3.8] | better |
| MM-IMDb | action | 5-10 % | 54Em5 | CoMM | +1.4 [+0.3, +2.6] | better |
| MM-IMDb | action | 5-10 % | 54Em5 | FactorCL | -0.8 [-2.0, +0.2] | level |
| MM-IMDb | action | 5-10 % | 54Em5 | CLIP-style | -0.1 [-0.9, +0.7] | level |
| MM-IMDb | action | 5-10 % | 54Em5 | GMC | -0.2 [-1.3, +1.0] | level |
| MM-IMDb | adventure | 5-10 % | A1 | P, four heads | +0.1 [-0.7, +0.8] | level |
| MM-IMDb | adventure | 5-10 % | A1 | P | -0.8 [-1.8, +0.3] | level |
| MM-IMDb | adventure | 5-10 % | A1 | SimCLR | +0.8 [-0.4, +2.0] | level |
| MM-IMDb | adventure | 5-10 % | A1 | CoMM | +0.1 [-1.2, +1.5] | level |
| MM-IMDb | adventure | 5-10 % | A1 | FactorCL | -1.4 [-2.8, +0.1] | level |
| MM-IMDb | adventure | 5-10 % | A1 | CLIP-style | -1.4 [-2.5, -0.4] | worse |
| MM-IMDb | adventure | 5-10 % | A1 | GMC | -0.7 [-2.0, +0.6] | level |
| MM-IMDb | adventure | 5-10 % | A1m5 | P, four heads | +0.4 [-0.5, +1.2] | level |
| MM-IMDb | adventure | 5-10 % | A1m5 | P | -0.4 [-1.5, +0.6] | level |
| MM-IMDb | adventure | 5-10 % | A1m5 | SimCLR | +1.1 [-0.0, +2.3] | level |
| MM-IMDb | adventure | 5-10 % | A1m5 | CoMM | +0.4 [-0.9, +1.7] | level |
| MM-IMDb | adventure | 5-10 % | A1m5 | FactorCL | -1.1 [-2.5, +0.4] | level |
| MM-IMDb | adventure | 5-10 % | A1m5 | CLIP-style | -1.1 [-2.2, -0.0] | worse |
| MM-IMDb | adventure | 5-10 % | A1m5 | GMC | -0.4 [-1.8, +0.8] | level |
| MM-IMDb | adventure | 5-10 % | 54E | P, four heads | +0.4 [-0.4, +1.2] | level |
| MM-IMDb | adventure | 5-10 % | 54E | P | -0.4 [-1.4, +0.5] | level |
| MM-IMDb | adventure | 5-10 % | 54E | SimCLR | +1.1 [+0.0, +2.3] | level |
| MM-IMDb | adventure | 5-10 % | 54E | CoMM | +0.4 [-1.0, +2.0] | level |
| MM-IMDb | adventure | 5-10 % | 54E | FactorCL | -1.1 [-2.5, +0.4] | level |
| MM-IMDb | adventure | 5-10 % | 54E | CLIP-style | -1.1 [-2.1, -0.1] | worse |
| MM-IMDb | adventure | 5-10 % | 54E | GMC | -0.4 [-1.8, +0.9] | level |
| MM-IMDb | adventure | 5-10 % | 54Em5 | P, four heads | -0.3 [-1.2, +0.5] | level |
| MM-IMDb | adventure | 5-10 % | 54Em5 | P | -1.2 [-2.2, -0.2] | worse |
| MM-IMDb | adventure | 5-10 % | 54Em5 | SimCLR | +0.4 [-0.8, +1.6] | level |
| MM-IMDb | adventure | 5-10 % | 54Em5 | CoMM | -0.3 [-1.7, +1.1] | level |
| MM-IMDb | adventure | 5-10 % | 54Em5 | FactorCL | -1.8 [-3.3, -0.2] | worse |
| MM-IMDb | adventure | 5-10 % | 54Em5 | CLIP-style | -1.8 [-2.9, -0.8] | worse |
| MM-IMDb | adventure | 5-10 % | 54Em5 | GMC | -1.2 [-2.5, +0.2] | level |
| MM-IMDb | animation | 5-10 % | A1 | P, four heads | +0.9 [-0.0, +1.8] | level |
| MM-IMDb | animation | 5-10 % | A1 | P | -3.0 [-4.2, -1.8] | worse |
| MM-IMDb | animation | 5-10 % | A1 | SimCLR | +0.1 [-1.4, +1.7] | level |
| MM-IMDb | animation | 5-10 % | A1 | CoMM | +1.7 [+0.1, +3.5] | better |
| MM-IMDb | animation | 5-10 % | A1 | FactorCL | -1.8 [-3.5, -0.3] | worse |
| MM-IMDb | animation | 5-10 % | A1 | CLIP-style | -2.2 [-3.4, -0.9] | level |
| MM-IMDb | animation | 5-10 % | A1 | GMC | +8.9 [+6.7, +11.2] | better |
| MM-IMDb | animation | 5-10 % | A1m5 | P, four heads | +1.7 [+0.8, +2.5] | better |
| MM-IMDb | animation | 5-10 % | A1m5 | P | -2.2 [-3.4, -1.0] | worse |
| MM-IMDb | animation | 5-10 % | A1m5 | SimCLR | +0.9 [-0.7, +2.3] | level |
| MM-IMDb | animation | 5-10 % | A1m5 | CoMM | +2.5 [+0.9, +4.2] | better |
| MM-IMDb | animation | 5-10 % | A1m5 | FactorCL | -1.0 [-2.7, +0.4] | level |
| MM-IMDb | animation | 5-10 % | A1m5 | CLIP-style | -1.4 [-2.7, -0.2] | level |
| MM-IMDb | animation | 5-10 % | A1m5 | GMC | +9.6 [+7.4, +12.0] | better |
| MM-IMDb | animation | 5-10 % | 54E | P, four heads | +0.4 [-0.7, +1.5] | level |
| MM-IMDb | animation | 5-10 % | 54E | P | -3.4 [-4.7, -2.1] | worse |
| MM-IMDb | animation | 5-10 % | 54E | SimCLR | -0.3 [-1.9, +1.2] | level |
| MM-IMDb | animation | 5-10 % | 54E | CoMM | +1.3 [-0.2, +2.9] | level |
| MM-IMDb | animation | 5-10 % | 54E | FactorCL | -2.3 [-4.0, -0.6] | worse |
| MM-IMDb | animation | 5-10 % | 54E | CLIP-style | -2.6 [-3.9, -1.3] | level |
| MM-IMDb | animation | 5-10 % | 54E | GMC | +8.4 [+6.1, +10.7] | better |
| MM-IMDb | animation | 5-10 % | 54Em5 | P, four heads | +0.6 [-0.6, +1.7] | level |
| MM-IMDb | animation | 5-10 % | 54Em5 | P | -3.3 [-4.6, -2.0] | worse |
| MM-IMDb | animation | 5-10 % | 54Em5 | SimCLR | -0.2 [-1.8, +1.3] | level |
| MM-IMDb | animation | 5-10 % | 54Em5 | CoMM | +1.4 [-0.1, +3.1] | level |
| MM-IMDb | animation | 5-10 % | 54Em5 | FactorCL | -2.1 [-3.9, -0.4] | worse |
| MM-IMDb | animation | 5-10 % | 54Em5 | CLIP-style | -2.5 [-3.8, -1.2] | worse |
| MM-IMDb | animation | 5-10 % | 54Em5 | GMC | +8.6 [+6.3, +10.9] | better |
| MM-IMDb | biography | 5-10 % | A1 | P, four heads | +1.6 [+0.6, +2.4] | level |
| MM-IMDb | biography | 5-10 % | A1 | P | -0.1 [-1.2, +0.9] | level |
| MM-IMDb | biography | 5-10 % | A1 | SimCLR | -4.0 [-5.4, -2.7] | worse |
| MM-IMDb | biography | 5-10 % | A1 | CoMM | -0.2 [-1.7, +1.3] | level |
| MM-IMDb | biography | 5-10 % | A1 | FactorCL | -2.0 [-3.6, -0.5] | worse |
| MM-IMDb | biography | 5-10 % | A1 | CLIP-style | +1.3 [-0.2, +2.6] | level |
| MM-IMDb | biography | 5-10 % | A1 | GMC | +2.2 [+0.5, +3.8] | better |
| MM-IMDb | biography | 5-10 % | A1m5 | P, four heads | +2.1 [+1.2, +3.1] | better |
| MM-IMDb | biography | 5-10 % | A1m5 | P | +0.5 [-0.6, +1.5] | level |
| MM-IMDb | biography | 5-10 % | A1m5 | SimCLR | -3.5 [-4.7, -2.2] | worse |
| MM-IMDb | biography | 5-10 % | A1m5 | CoMM | +0.4 [-1.1, +1.8] | level |
| MM-IMDb | biography | 5-10 % | A1m5 | FactorCL | -1.5 [-3.1, +0.1] | level |
| MM-IMDb | biography | 5-10 % | A1m5 | CLIP-style | +1.8 [+0.4, +3.4] | better |
| MM-IMDb | biography | 5-10 % | A1m5 | GMC | +2.7 [+1.0, +4.4] | better |
| MM-IMDb | biography | 5-10 % | 54E | P, four heads | +1.2 [+0.2, +2.1] | better |
| MM-IMDb | biography | 5-10 % | 54E | P | -0.4 [-1.5, +0.6] | level |
| MM-IMDb | biography | 5-10 % | 54E | SimCLR | -4.4 [-5.7, -3.0] | worse |
| MM-IMDb | biography | 5-10 % | 54E | CoMM | -0.5 [-2.0, +0.9] | level |
| MM-IMDb | biography | 5-10 % | 54E | FactorCL | -2.4 [-4.0, -0.8] | worse |
| MM-IMDb | biography | 5-10 % | 54E | CLIP-style | +0.9 [-0.6, +2.2] | level |
| MM-IMDb | biography | 5-10 % | 54E | GMC | +1.8 [+0.2, +3.2] | better |
| MM-IMDb | biography | 5-10 % | 54Em5 | P, four heads | +1.9 [+0.9, +2.9] | better |
| MM-IMDb | biography | 5-10 % | 54Em5 | P | +0.2 [-0.9, +1.2] | level |
| MM-IMDb | biography | 5-10 % | 54Em5 | SimCLR | -3.8 [-5.2, -2.3] | worse |
| MM-IMDb | biography | 5-10 % | 54Em5 | CoMM | +0.1 [-1.3, +1.5] | level |
| MM-IMDb | biography | 5-10 % | 54Em5 | FactorCL | -1.8 [-3.3, -0.2] | level |
| MM-IMDb | biography | 5-10 % | 54Em5 | CLIP-style | +1.6 [+0.2, +2.8] | better |
| MM-IMDb | biography | 5-10 % | 54Em5 | GMC | +2.4 [+0.9, +3.9] | better |
| MM-IMDb | comedy | 5-10 % | A1 | P, four heads | +1.4 [+1.0, +1.9] | better |
| MM-IMDb | comedy | 5-10 % | A1 | P | +0.1 [-0.4, +0.6] | level |
| MM-IMDb | comedy | 5-10 % | A1 | SimCLR | +0.4 [-0.2, +1.0] | level |
| MM-IMDb | comedy | 5-10 % | A1 | CoMM | +0.1 [-0.5, +0.7] | level |
| MM-IMDb | comedy | 5-10 % | A1 | FactorCL | -0.3 [-0.8, +0.3] | level |
| MM-IMDb | comedy | 5-10 % | A1 | CLIP-style | -0.4 [-0.9, +0.1] | level |
| MM-IMDb | comedy | 5-10 % | A1 | GMC | +0.4 [-0.3, +1.2] | level |
| MM-IMDb | comedy | 5-10 % | A1m5 | P, four heads | +1.5 [+1.1, +2.0] | better |
| MM-IMDb | comedy | 5-10 % | A1m5 | P | +0.2 [-0.3, +0.7] | level |
| MM-IMDb | comedy | 5-10 % | A1m5 | SimCLR | +0.5 [-0.1, +1.1] | level |
| MM-IMDb | comedy | 5-10 % | A1m5 | CoMM | +0.2 [-0.4, +0.8] | level |
| MM-IMDb | comedy | 5-10 % | A1m5 | FactorCL | -0.2 [-0.8, +0.4] | level |
| MM-IMDb | comedy | 5-10 % | A1m5 | CLIP-style | -0.3 [-0.8, +0.2] | level |
| MM-IMDb | comedy | 5-10 % | A1m5 | GMC | +0.5 [-0.2, +1.2] | level |
| MM-IMDb | comedy | 5-10 % | 54E | P, four heads | +1.8 [+1.3, +2.2] | better |
| MM-IMDb | comedy | 5-10 % | 54E | P | +0.4 [-0.1, +0.9] | level |
| MM-IMDb | comedy | 5-10 % | 54E | SimCLR | +0.8 [+0.1, +1.4] | better |
| MM-IMDb | comedy | 5-10 % | 54E | CoMM | +0.4 [-0.2, +1.0] | level |
| MM-IMDb | comedy | 5-10 % | 54E | FactorCL | +0.0 [-0.6, +0.6] | level |
| MM-IMDb | comedy | 5-10 % | 54E | CLIP-style | -0.0 [-0.5, +0.4] | level |
| MM-IMDb | comedy | 5-10 % | 54E | GMC | +0.7 [-0.0, +1.5] | level |
| MM-IMDb | comedy | 5-10 % | 54Em5 | P, four heads | +1.9 [+1.3, +2.3] | better |
| MM-IMDb | comedy | 5-10 % | 54Em5 | P | +0.5 [+0.1, +0.9] | better |
| MM-IMDb | comedy | 5-10 % | 54Em5 | SimCLR | +0.9 [+0.3, +1.4] | better |
| MM-IMDb | comedy | 5-10 % | 54Em5 | CoMM | +0.5 [-0.1, +1.1] | level |
| MM-IMDb | comedy | 5-10 % | 54Em5 | FactorCL | +0.2 [-0.4, +0.7] | level |
| MM-IMDb | comedy | 5-10 % | 54Em5 | CLIP-style | +0.1 [-0.4, +0.5] | level |
| MM-IMDb | comedy | 5-10 % | 54Em5 | GMC | +0.8 [+0.1, +1.6] | better |
| MM-IMDb | crime | 5-10 % | A1 | P, four heads | +2.4 [+1.8, +3.1] | better |
| MM-IMDb | crime | 5-10 % | A1 | P | +1.7 [+1.0, +2.4] | better |
| MM-IMDb | crime | 5-10 % | A1 | SimCLR | -0.8 [-1.9, +0.2] | level |
| MM-IMDb | crime | 5-10 % | A1 | CoMM | -1.4 [-2.3, -0.3] | worse |
| MM-IMDb | crime | 5-10 % | A1 | FactorCL | +0.7 [-0.3, +1.7] | level |
| MM-IMDb | crime | 5-10 % | A1 | CLIP-style | +1.9 [+1.0, +2.8] | better |
| MM-IMDb | crime | 5-10 % | A1 | GMC | +1.0 [-0.1, +2.2] | level |
| MM-IMDb | crime | 5-10 % | A1m5 | P, four heads | +2.7 [+2.0, +3.3] | better |
| MM-IMDb | crime | 5-10 % | A1m5 | P | +2.0 [+1.2, +2.7] | better |
| MM-IMDb | crime | 5-10 % | A1m5 | SimCLR | -0.5 [-1.7, +0.5] | level |
| MM-IMDb | crime | 5-10 % | A1m5 | CoMM | -1.1 [-2.2, -0.1] | worse |
| MM-IMDb | crime | 5-10 % | A1m5 | FactorCL | +1.0 [-0.0, +2.0] | level |
| MM-IMDb | crime | 5-10 % | A1m5 | CLIP-style | +2.1 [+1.2, +3.1] | better |
| MM-IMDb | crime | 5-10 % | A1m5 | GMC | +1.3 [+0.2, +2.4] | better |
| MM-IMDb | crime | 5-10 % | 54E | P, four heads | +1.7 [+1.0, +2.5] | better |
| MM-IMDb | crime | 5-10 % | 54E | P | +1.0 [+0.2, +1.7] | better |
| MM-IMDb | crime | 5-10 % | 54E | SimCLR | -1.5 [-2.6, -0.5] | worse |
| MM-IMDb | crime | 5-10 % | 54E | CoMM | -2.1 [-3.2, -1.1] | worse |
| MM-IMDb | crime | 5-10 % | 54E | FactorCL | -0.0 [-1.1, +1.1] | level |
| MM-IMDb | crime | 5-10 % | 54E | CLIP-style | +1.1 [+0.2, +2.1] | level |
| MM-IMDb | crime | 5-10 % | 54E | GMC | +0.3 [-0.8, +1.5] | level |
| MM-IMDb | crime | 5-10 % | 54Em5 | P, four heads | +1.7 [+0.9, +2.5] | better |
| MM-IMDb | crime | 5-10 % | 54Em5 | P | +1.0 [+0.2, +1.7] | better |
| MM-IMDb | crime | 5-10 % | 54Em5 | SimCLR | -1.5 [-2.6, -0.5] | worse |
| MM-IMDb | crime | 5-10 % | 54Em5 | CoMM | -2.1 [-3.1, -1.0] | worse |
| MM-IMDb | crime | 5-10 % | 54Em5 | FactorCL | +0.0 [-1.1, +1.1] | level |
| MM-IMDb | crime | 5-10 % | 54Em5 | CLIP-style | +1.2 [+0.3, +2.1] | better |
| MM-IMDb | crime | 5-10 % | 54Em5 | GMC | +0.3 [-0.8, +1.5] | level |
| MM-IMDb | documentary | 5-10 % | A1 | P, four heads | +3.5 [+2.4, +4.4] | better |
| MM-IMDb | documentary | 5-10 % | A1 | P | +0.6 [-0.5, +1.7] | level |
| MM-IMDb | documentary | 5-10 % | A1 | SimCLR | -2.6 [-4.0, -1.1] | worse |
| MM-IMDb | documentary | 5-10 % | A1 | CoMM | +1.8 [+0.3, +3.2] | level |
| MM-IMDb | documentary | 5-10 % | A1 | FactorCL | -1.6 [-3.2, -0.1] | worse |
| MM-IMDb | documentary | 5-10 % | A1 | CLIP-style | +1.8 [+0.5, +3.2] | better |
| MM-IMDb | documentary | 5-10 % | A1 | GMC | +7.0 [+5.1, +8.9] | better |
| MM-IMDb | documentary | 5-10 % | A1m5 | P, four heads | +2.6 [+1.6, +3.6] | better |
| MM-IMDb | documentary | 5-10 % | A1m5 | P | -0.3 [-1.4, +0.8] | level |
| MM-IMDb | documentary | 5-10 % | A1m5 | SimCLR | -3.5 [-5.0, -2.0] | worse |
| MM-IMDb | documentary | 5-10 % | A1m5 | CoMM | +0.9 [-0.6, +2.3] | level |
| MM-IMDb | documentary | 5-10 % | A1m5 | FactorCL | -2.5 [-4.1, -0.9] | worse |
| MM-IMDb | documentary | 5-10 % | A1m5 | CLIP-style | +0.9 [-0.4, +2.3] | level |
| MM-IMDb | documentary | 5-10 % | A1m5 | GMC | +6.1 [+4.2, +8.0] | better |
| MM-IMDb | documentary | 5-10 % | 54E | P, four heads | +2.5 [+1.4, +3.6] | better |
| MM-IMDb | documentary | 5-10 % | 54E | P | -0.4 [-1.4, +0.7] | level |
| MM-IMDb | documentary | 5-10 % | 54E | SimCLR | -3.5 [-4.9, -2.0] | worse |
| MM-IMDb | documentary | 5-10 % | 54E | CoMM | +0.8 [-0.8, +2.4] | level |
| MM-IMDb | documentary | 5-10 % | 54E | FactorCL | -2.6 [-4.1, -1.0] | worse |
| MM-IMDb | documentary | 5-10 % | 54E | CLIP-style | +0.8 [-0.5, +2.2] | level |
| MM-IMDb | documentary | 5-10 % | 54E | GMC | +6.0 [+4.2, +8.0] | better |
| MM-IMDb | documentary | 5-10 % | 54Em5 | P, four heads | +1.7 [+0.6, +2.9] | better |
| MM-IMDb | documentary | 5-10 % | 54Em5 | P | -1.2 [-2.2, -0.1] | level |
| MM-IMDb | documentary | 5-10 % | 54Em5 | SimCLR | -4.3 [-5.7, -2.8] | worse |
| MM-IMDb | documentary | 5-10 % | 54Em5 | CoMM | -0.0 [-1.5, +1.5] | level |
| MM-IMDb | documentary | 5-10 % | 54Em5 | FactorCL | -3.4 [-5.0, -1.7] | worse |
| MM-IMDb | documentary | 5-10 % | 54Em5 | CLIP-style | +0.0 [-1.3, +1.4] | level |
| MM-IMDb | documentary | 5-10 % | 54Em5 | GMC | +5.2 [+3.3, +7.1] | better |
| MM-IMDb | drama | 5-10 % | A1 | P, four heads | +0.7 [+0.4, +1.0] | better |
| MM-IMDb | drama | 5-10 % | A1 | P | +0.3 [-0.0, +0.7] | level |
| MM-IMDb | drama | 5-10 % | A1 | SimCLR | -0.1 [-0.6, +0.3] | level |
| MM-IMDb | drama | 5-10 % | A1 | CoMM | -0.2 [-0.7, +0.3] | level |
| MM-IMDb | drama | 5-10 % | A1 | FactorCL | +0.1 [-0.4, +0.6] | level |
| MM-IMDb | drama | 5-10 % | A1 | CLIP-style | -0.1 [-0.5, +0.3] | level |
| MM-IMDb | drama | 5-10 % | A1 | GMC | +1.1 [+0.6, +1.7] | better |
| MM-IMDb | drama | 5-10 % | A1m5 | P, four heads | +0.5 [+0.2, +0.8] | better |
| MM-IMDb | drama | 5-10 % | A1m5 | P | +0.1 [-0.2, +0.5] | level |
| MM-IMDb | drama | 5-10 % | A1m5 | SimCLR | -0.3 [-0.8, +0.1] | level |
| MM-IMDb | drama | 5-10 % | A1m5 | CoMM | -0.4 [-0.9, +0.1] | level |
| MM-IMDb | drama | 5-10 % | A1m5 | FactorCL | -0.1 [-0.6, +0.3] | level |
| MM-IMDb | drama | 5-10 % | A1m5 | CLIP-style | -0.3 [-0.7, +0.1] | level |
| MM-IMDb | drama | 5-10 % | A1m5 | GMC | +0.9 [+0.4, +1.5] | better |
| MM-IMDb | drama | 5-10 % | 54E | P, four heads | +0.9 [+0.6, +1.2] | better |
| MM-IMDb | drama | 5-10 % | 54E | P | +0.5 [+0.2, +0.8] | better |
| MM-IMDb | drama | 5-10 % | 54E | SimCLR | +0.0 [-0.4, +0.5] | level |
| MM-IMDb | drama | 5-10 % | 54E | CoMM | -0.0 [-0.5, +0.4] | level |
| MM-IMDb | drama | 5-10 % | 54E | FactorCL | +0.2 [-0.2, +0.7] | level |
| MM-IMDb | drama | 5-10 % | 54E | CLIP-style | +0.1 [-0.3, +0.5] | level |
| MM-IMDb | drama | 5-10 % | 54E | GMC | +1.3 [+0.8, +1.8] | better |
| MM-IMDb | drama | 5-10 % | 54Em5 | P, four heads | +1.0 [+0.6, +1.3] | better |
| MM-IMDb | drama | 5-10 % | 54Em5 | P | +0.6 [+0.2, +0.9] | better |
| MM-IMDb | drama | 5-10 % | 54Em5 | SimCLR | +0.1 [-0.3, +0.5] | level |
| MM-IMDb | drama | 5-10 % | 54Em5 | CoMM | +0.0 [-0.5, +0.5] | level |
| MM-IMDb | drama | 5-10 % | 54Em5 | FactorCL | +0.3 [-0.2, +0.7] | level |
| MM-IMDb | drama | 5-10 % | 54Em5 | CLIP-style | +0.1 [-0.3, +0.5] | level |
| MM-IMDb | drama | 5-10 % | 54Em5 | GMC | +1.4 [+0.9, +1.9] | better |
| MM-IMDb | family | 5-10 % | A1 | P, four heads | +1.2 [+0.4, +2.2] | better |
| MM-IMDb | family | 5-10 % | A1 | P | +0.3 [-0.9, +1.3] | level |
| MM-IMDb | family | 5-10 % | A1 | SimCLR | +2.9 [+1.6, +4.2] | better |
| MM-IMDb | family | 5-10 % | A1 | CoMM | +0.1 [-1.3, +1.4] | level |
| MM-IMDb | family | 5-10 % | A1 | FactorCL | -1.3 [-2.6, +0.2] | level |
| MM-IMDb | family | 5-10 % | A1 | CLIP-style | -1.2 [-2.6, -0.1] | level |
| MM-IMDb | family | 5-10 % | A1 | GMC | +1.4 [-0.0, +2.9] | level |
| MM-IMDb | family | 5-10 % | A1m5 | P, four heads | +1.1 [+0.1, +2.1] | better |
| MM-IMDb | family | 5-10 % | A1m5 | P | +0.1 [-1.1, +1.2] | level |
| MM-IMDb | family | 5-10 % | A1m5 | SimCLR | +2.8 [+1.4, +4.2] | better |
| MM-IMDb | family | 5-10 % | A1m5 | CoMM | -0.1 [-1.5, +1.2] | level |
| MM-IMDb | family | 5-10 % | A1m5 | FactorCL | -1.4 [-2.9, +0.2] | level |
| MM-IMDb | family | 5-10 % | A1m5 | CLIP-style | -1.4 [-2.7, -0.2] | level |
| MM-IMDb | family | 5-10 % | A1m5 | GMC | +1.3 [-0.2, +2.7] | level |
| MM-IMDb | family | 5-10 % | 54E | P, four heads | +0.8 [-0.1, +1.7] | level |
| MM-IMDb | family | 5-10 % | 54E | P | -0.2 [-1.1, +0.7] | level |
| MM-IMDb | family | 5-10 % | 54E | SimCLR | +2.5 [+1.2, +3.8] | better |
| MM-IMDb | family | 5-10 % | 54E | CoMM | -0.4 [-1.8, +0.8] | level |
| MM-IMDb | family | 5-10 % | 54E | FactorCL | -1.7 [-3.0, -0.4] | worse |
| MM-IMDb | family | 5-10 % | 54E | CLIP-style | -1.7 [-2.7, -0.7] | level |
| MM-IMDb | family | 5-10 % | 54E | GMC | +1.0 [-0.4, +2.4] | level |
| MM-IMDb | family | 5-10 % | 54Em5 | P, four heads | +0.6 [-0.5, +1.8] | level |
| MM-IMDb | family | 5-10 % | 54Em5 | P | -0.3 [-1.4, +0.6] | level |
| MM-IMDb | family | 5-10 % | 54Em5 | SimCLR | +2.3 [+1.0, +3.6] | better |
| MM-IMDb | family | 5-10 % | 54Em5 | CoMM | -0.5 [-1.8, +0.7] | level |
| MM-IMDb | family | 5-10 % | 54Em5 | FactorCL | -1.9 [-3.1, -0.6] | worse |
| MM-IMDb | family | 5-10 % | 54Em5 | CLIP-style | -1.9 [-2.8, -0.9] | worse |
| MM-IMDb | family | 5-10 % | 54Em5 | GMC | +0.8 [-0.6, +2.2] | level |
| MM-IMDb | fantasy | 5-10 % | A1 | P, four heads | +1.6 [+0.8, +2.4] | better |
| MM-IMDb | fantasy | 5-10 % | A1 | P | -0.2 [-1.3, +1.2] | level |
| MM-IMDb | fantasy | 5-10 % | A1 | SimCLR | +1.7 [+0.1, +3.5] | better |
| MM-IMDb | fantasy | 5-10 % | A1 | CoMM | +0.4 [-1.2, +2.4] | level |
| MM-IMDb | fantasy | 5-10 % | A1 | FactorCL | -1.1 [-2.8, +0.9] | level |
| MM-IMDb | fantasy | 5-10 % | A1 | CLIP-style | -0.7 [-1.9, +0.7] | level |
| MM-IMDb | fantasy | 5-10 % | A1 | GMC | +2.5 [+1.0, +4.0] | better |
| MM-IMDb | fantasy | 5-10 % | A1m5 | P, four heads | +2.4 [+1.5, +3.2] | better |
| MM-IMDb | fantasy | 5-10 % | A1m5 | P | +0.6 [-0.7, +2.0] | level |
| MM-IMDb | fantasy | 5-10 % | A1m5 | SimCLR | +2.4 [+0.9, +4.3] | better |
| MM-IMDb | fantasy | 5-10 % | A1m5 | CoMM | +1.2 [-0.4, +3.1] | level |
| MM-IMDb | fantasy | 5-10 % | A1m5 | FactorCL | -0.3 [-2.1, +1.7] | level |
| MM-IMDb | fantasy | 5-10 % | A1m5 | CLIP-style | +0.1 [-1.3, +1.5] | level |
| MM-IMDb | fantasy | 5-10 % | A1m5 | GMC | +3.2 [+1.7, +4.7] | better |
| MM-IMDb | fantasy | 5-10 % | 54E | P, four heads | +1.7 [+0.7, +2.7] | better |
| MM-IMDb | fantasy | 5-10 % | 54E | P | -0.1 [-1.2, +1.0] | level |
| MM-IMDb | fantasy | 5-10 % | 54E | SimCLR | +1.8 [+0.4, +3.3] | better |
| MM-IMDb | fantasy | 5-10 % | 54E | CoMM | +0.5 [-0.9, +2.2] | level |
| MM-IMDb | fantasy | 5-10 % | 54E | FactorCL | -1.0 [-2.7, +0.9] | level |
| MM-IMDb | fantasy | 5-10 % | 54E | CLIP-style | -0.6 [-1.8, +0.7] | level |
| MM-IMDb | fantasy | 5-10 % | 54E | GMC | +2.6 [+1.2, +4.1] | better |
| MM-IMDb | fantasy | 5-10 % | 54Em5 | P, four heads | +2.3 [+1.2, +3.3] | better |
| MM-IMDb | fantasy | 5-10 % | 54Em5 | P | +0.5 [-0.6, +1.6] | level |
| MM-IMDb | fantasy | 5-10 % | 54Em5 | SimCLR | +2.4 [+1.1, +3.7] | better |
| MM-IMDb | fantasy | 5-10 % | 54Em5 | CoMM | +1.1 [-0.3, +2.6] | level |
| MM-IMDb | fantasy | 5-10 % | 54Em5 | FactorCL | -0.4 [-2.0, +1.4] | level |
| MM-IMDb | fantasy | 5-10 % | 54Em5 | CLIP-style | +0.0 [-1.2, +1.1] | level |
| MM-IMDb | fantasy | 5-10 % | 54Em5 | GMC | +3.2 [+1.8, +4.5] | better |
| MM-IMDb | history | 5-10 % | A1 | P, four heads | +2.3 [+1.3, +3.4] | better |
| MM-IMDb | history | 5-10 % | A1 | P | +0.9 [-0.4, +2.2] | level |
| MM-IMDb | history | 5-10 % | A1 | SimCLR | -1.5 [-3.3, +0.4] | level |
| MM-IMDb | history | 5-10 % | A1 | CoMM | -0.9 [-2.4, +1.1] | level |
| MM-IMDb | history | 5-10 % | A1 | FactorCL | -0.9 [-3.0, +1.1] | level |
| MM-IMDb | history | 5-10 % | A1 | CLIP-style | +1.5 [-0.0, +3.2] | level |
| MM-IMDb | history | 5-10 % | A1 | GMC | +4.0 [+2.1, +5.8] | better |
| MM-IMDb | history | 5-10 % | A1m5 | P, four heads | +1.5 [+0.5, +2.4] | better |
| MM-IMDb | history | 5-10 % | A1m5 | P | +0.1 [-1.1, +1.4] | level |
| MM-IMDb | history | 5-10 % | A1m5 | SimCLR | -2.4 [-4.0, -0.4] | worse |
| MM-IMDb | history | 5-10 % | A1m5 | CoMM | -1.7 [-3.3, +0.2] | level |
| MM-IMDb | history | 5-10 % | A1m5 | FactorCL | -1.7 [-3.7, +0.4] | level |
| MM-IMDb | history | 5-10 % | A1m5 | CLIP-style | +0.7 [-0.6, +2.3] | level |
| MM-IMDb | history | 5-10 % | A1m5 | GMC | +3.2 [+1.5, +4.9] | better |
| MM-IMDb | history | 5-10 % | 54E | P, four heads | -0.2 [-1.3, +0.7] | level |
| MM-IMDb | history | 5-10 % | 54E | P | -1.6 [-2.7, -0.5] | worse |
| MM-IMDb | history | 5-10 % | 54E | SimCLR | -4.1 [-6.0, -2.2] | worse |
| MM-IMDb | history | 5-10 % | 54E | CoMM | -3.4 [-4.9, -1.6] | worse |
| MM-IMDb | history | 5-10 % | 54E | FactorCL | -3.5 [-5.3, -1.6] | worse |
| MM-IMDb | history | 5-10 % | 54E | CLIP-style | -1.0 [-2.4, +0.4] | level |
| MM-IMDb | history | 5-10 % | 54E | GMC | +1.4 [-0.2, +3.1] | level |
| MM-IMDb | history | 5-10 % | 54Em5 | P, four heads | +1.1 [+0.0, +2.1] | level |
| MM-IMDb | history | 5-10 % | 54Em5 | P | -0.3 [-1.5, +1.0] | level |
| MM-IMDb | history | 5-10 % | 54Em5 | SimCLR | -2.8 [-4.5, -0.9] | worse |
| MM-IMDb | history | 5-10 % | 54Em5 | CoMM | -2.1 [-3.7, -0.3] | worse |
| MM-IMDb | history | 5-10 % | 54Em5 | FactorCL | -2.2 [-4.1, -0.2] | worse |
| MM-IMDb | history | 5-10 % | 54Em5 | CLIP-style | +0.3 [-1.0, +1.7] | level |
| MM-IMDb | history | 5-10 % | 54Em5 | GMC | +2.7 [+1.1, +4.5] | better |
| MM-IMDb | horror | 5-10 % | A1 | P, four heads | +0.0 [-0.7, +0.7] | level |
| MM-IMDb | horror | 5-10 % | A1 | P | +0.2 [-0.6, +1.0] | level |
| MM-IMDb | horror | 5-10 % | A1 | SimCLR | +2.6 [+1.6, +3.6] | better |
| MM-IMDb | horror | 5-10 % | A1 | CoMM | +0.8 [-0.2, +2.0] | level |
| MM-IMDb | horror | 5-10 % | A1 | FactorCL | +0.5 [-0.6, +1.6] | level |
| MM-IMDb | horror | 5-10 % | A1 | CLIP-style | +0.1 [-0.8, +1.2] | level |
| MM-IMDb | horror | 5-10 % | A1 | GMC | -1.3 [-2.6, +0.1] | level |
| MM-IMDb | horror | 5-10 % | A1m5 | P, four heads | +0.2 [-0.5, +0.8] | level |
| MM-IMDb | horror | 5-10 % | A1m5 | P | +0.4 [-0.6, +1.2] | level |
| MM-IMDb | horror | 5-10 % | A1m5 | SimCLR | +2.7 [+1.7, +3.8] | better |
| MM-IMDb | horror | 5-10 % | A1m5 | CoMM | +1.0 [-0.2, +2.1] | level |
| MM-IMDb | horror | 5-10 % | A1m5 | FactorCL | +0.7 [-0.5, +1.7] | level |
| MM-IMDb | horror | 5-10 % | A1m5 | CLIP-style | +0.3 [-0.8, +1.2] | level |
| MM-IMDb | horror | 5-10 % | A1m5 | GMC | -1.1 [-2.4, +0.1] | level |
| MM-IMDb | horror | 5-10 % | 54E | P, four heads | -0.0 [-0.7, +0.8] | level |
| MM-IMDb | horror | 5-10 % | 54E | P | +0.2 [-0.5, +1.0] | level |
| MM-IMDb | horror | 5-10 % | 54E | SimCLR | +2.6 [+1.5, +3.6] | better |
| MM-IMDb | horror | 5-10 % | 54E | CoMM | +0.8 [-0.4, +2.0] | level |
| MM-IMDb | horror | 5-10 % | 54E | FactorCL | +0.5 [-0.6, +1.6] | level |
| MM-IMDb | horror | 5-10 % | 54E | CLIP-style | +0.1 [-0.7, +1.0] | level |
| MM-IMDb | horror | 5-10 % | 54E | GMC | -1.3 [-2.6, +0.1] | level |
| MM-IMDb | horror | 5-10 % | 54Em5 | P, four heads | -0.2 [-1.0, +0.5] | level |
| MM-IMDb | horror | 5-10 % | 54Em5 | P | -0.0 [-0.8, +0.7] | level |
| MM-IMDb | horror | 5-10 % | 54Em5 | SimCLR | +2.4 [+1.3, +3.4] | better |
| MM-IMDb | horror | 5-10 % | 54Em5 | CoMM | +0.6 [-0.5, +1.7] | level |
| MM-IMDb | horror | 5-10 % | 54Em5 | FactorCL | +0.3 [-0.7, +1.3] | level |
| MM-IMDb | horror | 5-10 % | 54Em5 | CLIP-style | -0.1 [-1.0, +0.8] | level |
| MM-IMDb | horror | 5-10 % | 54Em5 | GMC | -1.5 [-2.8, -0.2] | worse |
| MM-IMDb | music | 5-10 % | A1 | P, four heads | +2.9 [+1.5, +4.2] | better |
| MM-IMDb | music | 5-10 % | A1 | P | -2.2 [-4.0, -0.4] | worse |
| MM-IMDb | music | 5-10 % | A1 | SimCLR | -0.8 [-2.7, +1.0] | level |
| MM-IMDb | music | 5-10 % | A1 | CoMM | -1.8 [-4.0, +0.6] | level |
| MM-IMDb | music | 5-10 % | A1 | FactorCL | +2.5 [+0.0, +5.0] | better |
| MM-IMDb | music | 5-10 % | A1 | CLIP-style | -3.9 [-6.2, -1.4] | worse |
| MM-IMDb | music | 5-10 % | A1 | GMC | -4.5 [-7.6, -1.3] | worse |
| MM-IMDb | music | 5-10 % | A1m5 | P, four heads | +3.3 [+1.8, +4.6] | better |
| MM-IMDb | music | 5-10 % | A1m5 | P | -1.9 [-3.7, -0.2] | level |
| MM-IMDb | music | 5-10 % | A1m5 | SimCLR | -0.5 [-2.3, +1.3] | level |
| MM-IMDb | music | 5-10 % | A1m5 | CoMM | -1.4 [-3.7, +1.0] | level |
| MM-IMDb | music | 5-10 % | A1m5 | FactorCL | +2.9 [+0.3, +5.2] | better |
| MM-IMDb | music | 5-10 % | A1m5 | CLIP-style | -3.6 [-6.0, -1.1] | worse |
| MM-IMDb | music | 5-10 % | A1m5 | GMC | -4.2 [-7.4, -0.9] | worse |
| MM-IMDb | music | 5-10 % | 54E | P, four heads | +4.2 [+2.6, +5.6] | better |
| MM-IMDb | music | 5-10 % | 54E | P | -1.0 [-2.5, +0.7] | level |
| MM-IMDb | music | 5-10 % | 54E | SimCLR | +0.4 [-1.7, +2.4] | level |
| MM-IMDb | music | 5-10 % | 54E | CoMM | -0.5 [-2.8, +1.7] | level |
| MM-IMDb | music | 5-10 % | 54E | FactorCL | +3.8 [+1.4, +6.2] | better |
| MM-IMDb | music | 5-10 % | 54E | CLIP-style | -2.7 [-4.8, -0.6] | level |
| MM-IMDb | music | 5-10 % | 54E | GMC | -3.3 [-6.1, -0.4] | worse |
| MM-IMDb | music | 5-10 % | 54Em5 | P, four heads | +4.8 [+3.2, +6.1] | better |
| MM-IMDb | music | 5-10 % | 54Em5 | P | -0.4 [-2.1, +1.3] | level |
| MM-IMDb | music | 5-10 % | 54Em5 | SimCLR | +1.0 [-0.9, +2.9] | level |
| MM-IMDb | music | 5-10 % | 54Em5 | CoMM | +0.1 [-2.2, +2.2] | level |
| MM-IMDb | music | 5-10 % | 54Em5 | FactorCL | +4.4 [+2.0, +6.6] | better |
| MM-IMDb | music | 5-10 % | 54Em5 | CLIP-style | -2.0 [-4.3, +0.1] | level |
| MM-IMDb | music | 5-10 % | 54Em5 | GMC | -2.7 [-5.6, +0.4] | level |
| MM-IMDb | musical | 5-10 % | A1 | P, four heads | -0.3 [-1.4, +0.7] | level |
| MM-IMDb | musical | 5-10 % | A1 | P | -0.3 [-1.9, +1.3] | level |
| MM-IMDb | musical | 5-10 % | A1 | SimCLR | +2.4 [+0.2, +4.5] | better |
| MM-IMDb | musical | 5-10 % | A1 | CoMM | -0.1 [-2.2, +2.2] | level |
| MM-IMDb | musical | 5-10 % | A1 | FactorCL | +0.2 [-1.9, +2.7] | level |
| MM-IMDb | musical | 5-10 % | A1 | CLIP-style | -1.5 [-3.2, +0.2] | level |
| MM-IMDb | musical | 5-10 % | A1 | GMC | +0.9 [-1.5, +3.4] | level |
| MM-IMDb | musical | 5-10 % | A1m5 | P, four heads | +0.2 [-0.9, +1.1] | level |
| MM-IMDb | musical | 5-10 % | A1m5 | P | +0.2 [-1.5, +1.8] | level |
| MM-IMDb | musical | 5-10 % | A1m5 | SimCLR | +2.9 [+0.5, +5.2] | better |
| MM-IMDb | musical | 5-10 % | A1m5 | CoMM | +0.4 [-1.9, +2.7] | level |
| MM-IMDb | musical | 5-10 % | A1m5 | FactorCL | +0.7 [-1.6, +3.1] | level |
| MM-IMDb | musical | 5-10 % | A1m5 | CLIP-style | -1.0 [-2.8, +0.9] | level |
| MM-IMDb | musical | 5-10 % | A1m5 | GMC | +1.4 [-1.0, +3.9] | level |
| MM-IMDb | musical | 5-10 % | 54E | P, four heads | -0.5 [-1.9, +0.7] | level |
| MM-IMDb | musical | 5-10 % | 54E | P | -0.5 [-2.0, +1.0] | level |
| MM-IMDb | musical | 5-10 % | 54E | SimCLR | +2.2 [+0.0, +4.2] | better |
| MM-IMDb | musical | 5-10 % | 54E | CoMM | -0.3 [-2.3, +1.9] | level |
| MM-IMDb | musical | 5-10 % | 54E | FactorCL | +0.0 [-2.2, +2.4] | level |
| MM-IMDb | musical | 5-10 % | 54E | CLIP-style | -1.7 [-3.2, -0.0] | worse |
| MM-IMDb | musical | 5-10 % | 54E | GMC | +0.7 [-1.8, +3.0] | level |
| MM-IMDb | musical | 5-10 % | 54Em5 | P, four heads | +0.6 [-0.7, +1.9] | level |
| MM-IMDb | musical | 5-10 % | 54Em5 | P | +0.5 [-1.1, +2.1] | level |
| MM-IMDb | musical | 5-10 % | 54Em5 | SimCLR | +3.3 [+1.1, +5.5] | better |
| MM-IMDb | musical | 5-10 % | 54Em5 | CoMM | +0.7 [-1.4, +2.9] | level |
| MM-IMDb | musical | 5-10 % | 54Em5 | FactorCL | +1.1 [-1.1, +3.5] | level |
| MM-IMDb | musical | 5-10 % | 54Em5 | CLIP-style | -0.6 [-2.3, +1.0] | level |
| MM-IMDb | musical | 5-10 % | 54Em5 | GMC | +1.8 [-0.7, +4.1] | level |
| MM-IMDb | mystery | 5-10 % | A1 | P, four heads | +0.7 [-0.2, +1.6] | level |
| MM-IMDb | mystery | 5-10 % | A1 | P | +0.9 [-0.2, +2.0] | level |
| MM-IMDb | mystery | 5-10 % | A1 | SimCLR | -1.2 [-2.5, +0.1] | level |
| MM-IMDb | mystery | 5-10 % | A1 | CoMM | -1.5 [-2.9, -0.3] | worse |
| MM-IMDb | mystery | 5-10 % | A1 | FactorCL | +2.7 [+1.3, +4.0] | better |
| MM-IMDb | mystery | 5-10 % | A1 | CLIP-style | +0.5 [-0.8, +1.7] | level |
| MM-IMDb | mystery | 5-10 % | A1 | GMC | +1.4 [-0.2, +3.1] | level |
| MM-IMDb | mystery | 5-10 % | A1m5 | P, four heads | +1.6 [+0.7, +2.5] | better |
| MM-IMDb | mystery | 5-10 % | A1m5 | P | +1.8 [+0.7, +2.9] | better |
| MM-IMDb | mystery | 5-10 % | A1m5 | SimCLR | -0.3 [-1.7, +1.0] | level |
| MM-IMDb | mystery | 5-10 % | A1m5 | CoMM | -0.6 [-1.9, +0.6] | level |
| MM-IMDb | mystery | 5-10 % | A1m5 | FactorCL | +3.6 [+2.2, +5.0] | better |
| MM-IMDb | mystery | 5-10 % | A1m5 | CLIP-style | +1.4 [+0.0, +2.8] | better |
| MM-IMDb | mystery | 5-10 % | A1m5 | GMC | +2.4 [+0.7, +3.9] | better |
| MM-IMDb | mystery | 5-10 % | 54E | P, four heads | +1.0 [+0.0, +1.9] | better |
| MM-IMDb | mystery | 5-10 % | 54E | P | +1.2 [+0.2, +2.1] | better |
| MM-IMDb | mystery | 5-10 % | 54E | SimCLR | -0.9 [-2.1, +0.2] | level |
| MM-IMDb | mystery | 5-10 % | 54E | CoMM | -1.2 [-2.5, -0.0] | worse |
| MM-IMDb | mystery | 5-10 % | 54E | FactorCL | +3.0 [+1.7, +4.3] | better |
| MM-IMDb | mystery | 5-10 % | 54E | CLIP-style | +0.8 [-0.4, +1.9] | level |
| MM-IMDb | mystery | 5-10 % | 54E | GMC | +1.7 [+0.1, +3.2] | better |
| MM-IMDb | mystery | 5-10 % | 54Em5 | P, four heads | +0.5 [-0.4, +1.4] | level |
| MM-IMDb | mystery | 5-10 % | 54Em5 | P | +0.7 [-0.3, +1.7] | level |
| MM-IMDb | mystery | 5-10 % | 54Em5 | SimCLR | -1.4 [-2.7, -0.2] | worse |
| MM-IMDb | mystery | 5-10 % | 54Em5 | CoMM | -1.7 [-2.9, -0.5] | worse |
| MM-IMDb | mystery | 5-10 % | 54Em5 | FactorCL | +2.5 [+1.2, +3.7] | better |
| MM-IMDb | mystery | 5-10 % | 54Em5 | CLIP-style | +0.3 [-0.8, +1.4] | level |
| MM-IMDb | mystery | 5-10 % | 54Em5 | GMC | +1.3 [-0.3, +2.7] | level |
| MM-IMDb | romance | 5-10 % | A1 | P, four heads | +1.0 [+0.4, +1.6] | better |
| MM-IMDb | romance | 5-10 % | A1 | P | -0.1 [-0.8, +0.6] | level |
| MM-IMDb | romance | 5-10 % | A1 | SimCLR | +0.0 [-0.8, +0.8] | level |
| MM-IMDb | romance | 5-10 % | A1 | CoMM | -1.1 [-2.0, -0.3] | worse |
| MM-IMDb | romance | 5-10 % | A1 | FactorCL | +0.1 [-0.8, +1.1] | level |
| MM-IMDb | romance | 5-10 % | A1 | CLIP-style | -0.7 [-1.6, +0.2] | level |
| MM-IMDb | romance | 5-10 % | A1 | GMC | -1.2 [-2.3, -0.2] | worse |
| MM-IMDb | romance | 5-10 % | A1m5 | P, four heads | +0.7 [-0.0, +1.3] | level |
| MM-IMDb | romance | 5-10 % | A1m5 | P | -0.5 [-1.2, +0.2] | level |
| MM-IMDb | romance | 5-10 % | A1m5 | SimCLR | -0.3 [-1.1, +0.4] | level |
| MM-IMDb | romance | 5-10 % | A1m5 | CoMM | -1.5 [-2.3, -0.6] | worse |
| MM-IMDb | romance | 5-10 % | A1m5 | FactorCL | -0.3 [-1.1, +0.7] | level |
| MM-IMDb | romance | 5-10 % | A1m5 | CLIP-style | -1.1 [-2.0, -0.2] | worse |
| MM-IMDb | romance | 5-10 % | A1m5 | GMC | -1.6 [-2.7, -0.5] | worse |
| MM-IMDb | romance | 5-10 % | 54E | P, four heads | +2.2 [+1.5, +3.0] | better |
| MM-IMDb | romance | 5-10 % | 54E | P | +1.1 [+0.5, +1.7] | better |
| MM-IMDb | romance | 5-10 % | 54E | SimCLR | +1.3 [+0.5, +2.1] | better |
| MM-IMDb | romance | 5-10 % | 54E | CoMM | +0.1 [-0.8, +1.0] | level |
| MM-IMDb | romance | 5-10 % | 54E | FactorCL | +1.3 [+0.4, +2.3] | better |
| MM-IMDb | romance | 5-10 % | 54E | CLIP-style | +0.5 [-0.2, +1.2] | level |
| MM-IMDb | romance | 5-10 % | 54E | GMC | +0.0 [-0.9, +1.0] | level |
| MM-IMDb | romance | 5-10 % | 54Em5 | P, four heads | +2.0 [+1.3, +2.8] | better |
| MM-IMDb | romance | 5-10 % | 54Em5 | P | +0.9 [+0.2, +1.6] | better |
| MM-IMDb | romance | 5-10 % | 54Em5 | SimCLR | +1.0 [+0.2, +1.9] | better |
| MM-IMDb | romance | 5-10 % | 54Em5 | CoMM | -0.1 [-1.0, +0.8] | level |
| MM-IMDb | romance | 5-10 % | 54Em5 | FactorCL | +1.1 [+0.2, +2.0] | better |
| MM-IMDb | romance | 5-10 % | 54Em5 | CLIP-style | +0.3 [-0.4, +1.0] | level |
| MM-IMDb | romance | 5-10 % | 54Em5 | GMC | -0.2 [-1.1, +0.8] | level |
| MM-IMDb | sci-fi | 5-10 % | A1 | P, four heads | +2.4 [+1.4, +3.3] | better |
| MM-IMDb | sci-fi | 5-10 % | A1 | P | +0.4 [-0.5, +1.2] | level |
| MM-IMDb | sci-fi | 5-10 % | A1 | SimCLR | +2.0 [+0.9, +3.2] | better |
| MM-IMDb | sci-fi | 5-10 % | A1 | CoMM | +2.5 [+1.3, +3.9] | better |
| MM-IMDb | sci-fi | 5-10 % | A1 | FactorCL | +1.9 [+0.3, +3.4] | better |
| MM-IMDb | sci-fi | 5-10 % | A1 | CLIP-style | -0.3 [-1.4, +0.9] | level |
| MM-IMDb | sci-fi | 5-10 % | A1 | GMC | +0.4 [-1.1, +2.0] | level |
| MM-IMDb | sci-fi | 5-10 % | A1m5 | P, four heads | +2.7 [+1.7, +3.6] | better |
| MM-IMDb | sci-fi | 5-10 % | A1m5 | P | +0.7 [-0.2, +1.6] | level |
| MM-IMDb | sci-fi | 5-10 % | A1m5 | SimCLR | +2.2 [+1.1, +3.4] | better |
| MM-IMDb | sci-fi | 5-10 % | A1m5 | CoMM | +2.8 [+1.6, +4.1] | better |
| MM-IMDb | sci-fi | 5-10 % | A1m5 | FactorCL | +2.1 [+0.5, +3.7] | better |
| MM-IMDb | sci-fi | 5-10 % | A1m5 | CLIP-style | -0.0 [-1.1, +1.1] | level |
| MM-IMDb | sci-fi | 5-10 % | A1m5 | GMC | +0.6 [-0.9, +2.2] | level |
| MM-IMDb | sci-fi | 5-10 % | 54E | P, four heads | +1.4 [+0.3, +2.3] | better |
| MM-IMDb | sci-fi | 5-10 % | 54E | P | -0.6 [-1.5, +0.2] | level |
| MM-IMDb | sci-fi | 5-10 % | 54E | SimCLR | +0.9 [-0.2, +2.1] | level |
| MM-IMDb | sci-fi | 5-10 % | 54E | CoMM | +1.5 [+0.2, +2.8] | better |
| MM-IMDb | sci-fi | 5-10 % | 54E | FactorCL | +0.8 [-0.7, +2.3] | level |
| MM-IMDb | sci-fi | 5-10 % | 54E | CLIP-style | -1.3 [-2.5, -0.2] | level |
| MM-IMDb | sci-fi | 5-10 % | 54E | GMC | -0.7 [-2.2, +1.0] | level |
| MM-IMDb | sci-fi | 5-10 % | 54Em5 | P, four heads | +1.0 [-0.1, +1.9] | level |
| MM-IMDb | sci-fi | 5-10 % | 54Em5 | P | -1.0 [-1.9, -0.2] | level |
| MM-IMDb | sci-fi | 5-10 % | 54Em5 | SimCLR | +0.6 [-0.6, +1.8] | level |
| MM-IMDb | sci-fi | 5-10 % | 54Em5 | CoMM | +1.1 [-0.2, +2.4] | level |
| MM-IMDb | sci-fi | 5-10 % | 54Em5 | FactorCL | +0.5 [-1.2, +1.9] | level |
| MM-IMDb | sci-fi | 5-10 % | 54Em5 | CLIP-style | -1.7 [-2.7, -0.7] | worse |
| MM-IMDb | sci-fi | 5-10 % | 54Em5 | GMC | -1.0 [-2.6, +0.5] | level |
| MM-IMDb | thriller | 5-10 % | A1 | P, four heads | +2.1 [+1.4, +2.7] | better |
| MM-IMDb | thriller | 5-10 % | A1 | P | +1.2 [+0.4, +2.0] | better |
| MM-IMDb | thriller | 5-10 % | A1 | SimCLR | +0.2 [-0.7, +1.3] | level |
| MM-IMDb | thriller | 5-10 % | A1 | CoMM | -0.4 [-1.4, +0.6] | level |
| MM-IMDb | thriller | 5-10 % | A1 | FactorCL | +0.3 [-0.8, +1.3] | level |
| MM-IMDb | thriller | 5-10 % | A1 | CLIP-style | -0.0 [-1.0, +1.0] | level |
| MM-IMDb | thriller | 5-10 % | A1 | GMC | +0.6 [-0.4, +1.7] | level |
| MM-IMDb | thriller | 5-10 % | A1m5 | P, four heads | +2.0 [+1.4, +2.6] | better |
| MM-IMDb | thriller | 5-10 % | A1m5 | P | +1.1 [+0.4, +1.9] | better |
| MM-IMDb | thriller | 5-10 % | A1m5 | SimCLR | +0.2 [-0.7, +1.2] | level |
| MM-IMDb | thriller | 5-10 % | A1m5 | CoMM | -0.4 [-1.3, +0.5] | level |
| MM-IMDb | thriller | 5-10 % | A1m5 | FactorCL | +0.2 [-0.8, +1.3] | level |
| MM-IMDb | thriller | 5-10 % | A1m5 | CLIP-style | -0.0 [-0.9, +0.9] | level |
| MM-IMDb | thriller | 5-10 % | A1m5 | GMC | +0.5 [-0.5, +1.6] | level |
| MM-IMDb | thriller | 5-10 % | 54E | P, four heads | +1.6 [+1.0, +2.3] | better |
| MM-IMDb | thriller | 5-10 % | 54E | P | +0.7 [+0.0, +1.4] | better |
| MM-IMDb | thriller | 5-10 % | 54E | SimCLR | -0.2 [-1.2, +0.7] | level |
| MM-IMDb | thriller | 5-10 % | 54E | CoMM | -0.8 [-1.8, +0.2] | level |
| MM-IMDb | thriller | 5-10 % | 54E | FactorCL | -0.2 [-1.2, +0.8] | level |
| MM-IMDb | thriller | 5-10 % | 54E | CLIP-style | -0.5 [-1.2, +0.4] | level |
| MM-IMDb | thriller | 5-10 % | 54E | GMC | +0.1 [-0.9, +1.1] | level |
| MM-IMDb | thriller | 5-10 % | 54Em5 | P, four heads | +2.1 [+1.3, +2.8] | better |
| MM-IMDb | thriller | 5-10 % | 54Em5 | P | +1.2 [+0.5, +1.8] | better |
| MM-IMDb | thriller | 5-10 % | 54Em5 | SimCLR | +0.2 [-0.7, +1.1] | level |
| MM-IMDb | thriller | 5-10 % | 54Em5 | CoMM | -0.4 [-1.3, +0.5] | level |
| MM-IMDb | thriller | 5-10 % | 54Em5 | FactorCL | +0.3 [-0.7, +1.2] | level |
| MM-IMDb | thriller | 5-10 % | 54Em5 | CLIP-style | +0.0 [-0.7, +0.8] | level |
| MM-IMDb | thriller | 5-10 % | 54Em5 | GMC | +0.6 [-0.4, +1.6] | level |
| MM-IMDb | war | 5-10 % | A1 | P, four heads | +3.2 [+2.1, +4.3] | better |
| MM-IMDb | war | 5-10 % | A1 | P | -0.4 [-1.4, +0.7] | level |
| MM-IMDb | war | 5-10 % | A1 | SimCLR | -2.0 [-3.6, -0.4] | worse |
| MM-IMDb | war | 5-10 % | A1 | CoMM | +0.7 [-1.1, +2.4] | level |
| MM-IMDb | war | 5-10 % | A1 | FactorCL | +2.2 [+0.1, +4.3] | better |
| MM-IMDb | war | 5-10 % | A1 | CLIP-style | +0.8 [-0.6, +2.3] | level |
| MM-IMDb | war | 5-10 % | A1 | GMC | +5.2 [+3.2, +7.2] | better |
| MM-IMDb | war | 5-10 % | A1m5 | P, four heads | +4.1 [+3.0, +5.1] | better |
| MM-IMDb | war | 5-10 % | A1m5 | P | +0.5 [-0.5, +1.6] | level |
| MM-IMDb | war | 5-10 % | A1m5 | SimCLR | -1.1 [-2.7, +0.4] | level |
| MM-IMDb | war | 5-10 % | A1m5 | CoMM | +1.6 [-0.1, +3.1] | level |
| MM-IMDb | war | 5-10 % | A1m5 | FactorCL | +3.1 [+1.1, +5.0] | better |
| MM-IMDb | war | 5-10 % | A1m5 | CLIP-style | +1.7 [+0.4, +3.0] | better |
| MM-IMDb | war | 5-10 % | A1m5 | GMC | +6.1 [+4.1, +8.0] | better |
| MM-IMDb | war | 5-10 % | 54E | P, four heads | +2.8 [+1.7, +4.0] | better |
| MM-IMDb | war | 5-10 % | 54E | P | -0.8 [-1.9, +0.4] | level |
| MM-IMDb | war | 5-10 % | 54E | SimCLR | -2.4 [-4.0, -0.9] | worse |
| MM-IMDb | war | 5-10 % | 54E | CoMM | +0.3 [-1.3, +2.0] | level |
| MM-IMDb | war | 5-10 % | 54E | FactorCL | +1.8 [-0.2, +3.8] | level |
| MM-IMDb | war | 5-10 % | 54E | CLIP-style | +0.4 [-0.8, +1.8] | level |
| MM-IMDb | war | 5-10 % | 54E | GMC | +4.8 [+2.7, +6.9] | better |
| MM-IMDb | war | 5-10 % | 54Em5 | P, four heads | +1.6 [+0.3, +2.8] | better |
| MM-IMDb | war | 5-10 % | 54Em5 | P | -2.0 [-3.1, -0.9] | worse |
| MM-IMDb | war | 5-10 % | 54Em5 | SimCLR | -3.6 [-5.2, -2.1] | worse |
| MM-IMDb | war | 5-10 % | 54Em5 | CoMM | -0.9 [-2.7, +0.8] | level |
| MM-IMDb | war | 5-10 % | 54Em5 | FactorCL | +0.6 [-1.4, +2.6] | level |
| MM-IMDb | war | 5-10 % | 54Em5 | CLIP-style | -0.8 [-2.2, +0.8] | level |
| MM-IMDb | war | 5-10 % | 54Em5 | GMC | +3.5 [+1.6, +5.7] | better |
| MM-IMDb | mean over genres | 5-10 % | A1 | P, four heads | +1.5 [+1.0, +2.0] | better |
| MM-IMDb | mean over genres | 5-10 % | A1 | P | -0.0 [-0.5, +0.5] | level |
| MM-IMDb | mean over genres | 5-10 % | A1 | SimCLR | +0.1 [-0.8, +0.8] | level |
| MM-IMDb | mean over genres | 5-10 % | A1 | CoMM | +0.1 [-0.4, +0.5] | level |
| MM-IMDb | mean over genres | 5-10 % | A1 | FactorCL | -0.1 [-0.7, +0.7] | level |
| MM-IMDb | mean over genres | 5-10 % | A1 | CLIP-style | -0.3 [-0.9, +0.3] | level |
| MM-IMDb | mean over genres | 5-10 % | A1 | GMC | +1.5 [+0.2, +2.7] | better |
| MM-IMDb | mean over genres | 5-10 % | A1m5 | P, four heads | +1.7 [+1.3, +2.2] | better |
| MM-IMDb | mean over genres | 5-10 % | A1m5 | P | +0.2 [-0.3, +0.7] | level |
| MM-IMDb | mean over genres | 5-10 % | A1m5 | SimCLR | +0.3 [-0.6, +1.1] | level |
| MM-IMDb | mean over genres | 5-10 % | A1m5 | CoMM | +0.3 [-0.3, +0.8] | level |
| MM-IMDb | mean over genres | 5-10 % | A1m5 | FactorCL | +0.2 [-0.5, +1.0] | level |
| MM-IMDb | mean over genres | 5-10 % | A1m5 | CLIP-style | -0.1 [-0.7, +0.6] | level |
| MM-IMDb | mean over genres | 5-10 % | A1m5 | GMC | +1.7 [+0.3, +2.9] | better |
| MM-IMDb | mean over genres | 5-10 % | 54E | P, four heads | +1.3 [+0.8, +1.8] | better |
| MM-IMDb | mean over genres | 5-10 % | 54E | P | -0.2 [-0.7, +0.3] | level |
| MM-IMDb | mean over genres | 5-10 % | 54E | SimCLR | -0.1 [-1.3, +0.8] | level |
| MM-IMDb | mean over genres | 5-10 % | 54E | CoMM | -0.2 [-0.7, +0.3] | level |
| MM-IMDb | mean over genres | 5-10 % | 54E | FactorCL | -0.3 [-1.1, +0.6] | level |
| MM-IMDb | mean over genres | 5-10 % | 54E | CLIP-style | -0.5 [-0.9, -0.0] | worse |
| MM-IMDb | mean over genres | 5-10 % | 54E | GMC | +1.3 [+0.2, +2.3] | better |
| MM-IMDb | mean over genres | 5-10 % | 54Em5 | P, four heads | +1.5 [+1.2, +1.9] | better |
| MM-IMDb | mean over genres | 5-10 % | 54Em5 | P | +0.0 [-0.5, +0.6] | level |
| MM-IMDb | mean over genres | 5-10 % | 54Em5 | SimCLR | +0.2 [-0.9, +1.0] | level |
| MM-IMDb | mean over genres | 5-10 % | 54Em5 | CoMM | +0.1 [-0.4, +0.6] | level |
| MM-IMDb | mean over genres | 5-10 % | 54Em5 | FactorCL | +0.0 [-0.7, +0.8] | level |
| MM-IMDb | mean over genres | 5-10 % | 54Em5 | CLIP-style | -0.2 [-0.8, +0.3] | level |
| MM-IMDb | mean over genres | 5-10 % | 54Em5 | GMC | +1.5 [+0.3, +2.7] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1 | P, four heads | +0.8 [+0.4, +1.0] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1 | P | +0.8 [+0.4, +1.0] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1 | SimCLR | -0.7 [-1.0, -0.4] | worse |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1 | CoMM | +0.4 [+0.1, +0.7] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1 | FactorCL | +0.2 [-0.1, +0.5] | level |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1 | CLIP-style | +0.9 [+0.5, +1.3] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1 | GMC | +1.0 [+0.7, +1.4] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1m5 | P, four heads | +0.8 [+0.5, +1.0] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1m5 | P | +0.8 [+0.5, +1.0] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1m5 | SimCLR | -0.7 [-1.0, -0.4] | worse |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1m5 | CoMM | +0.4 [+0.0, +0.7] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1m5 | FactorCL | +0.2 [-0.2, +0.5] | level |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1m5 | CLIP-style | +0.9 [+0.5, +1.3] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | A1m5 | GMC | +1.0 [+0.7, +1.4] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54E | P, four heads | +1.0 [+0.6, +1.3] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54E | P | +1.0 [+0.6, +1.3] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54E | SimCLR | -0.5 [-0.8, -0.1] | worse |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54E | CoMM | +0.6 [+0.2, +0.9] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54E | FactorCL | +0.4 [+0.0, +0.7] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54E | CLIP-style | +1.1 [+0.7, +1.5] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54E | GMC | +1.2 [+0.9, +1.6] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54Em5 | P, four heads | +1.0 [+0.7, +1.3] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54Em5 | P | +1.0 [+0.7, +1.3] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54Em5 | SimCLR | -0.4 [-0.8, -0.1] | worse |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54Em5 | CoMM | +0.6 [+0.3, +0.9] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54Em5 | FactorCL | +0.5 [+0.1, +0.8] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54Em5 | CLIP-style | +1.2 [+0.8, +1.5] | better |
| MM-IMDb | weighted F1, 23 genres | 100 % | 54Em5 | GMC | +1.3 [+1.0, +1.7] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | A1 | P, four heads | +0.7 [+0.2, +1.1] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | A1 | P | +0.7 [+0.2, +1.1] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | A1 | SimCLR | -1.5 [-2.0, -1.0] | worse |
| MM-IMDb | macro F1, 23 genres | 100 % | A1 | CoMM | +0.8 [+0.2, +1.3] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | A1 | FactorCL | +0.9 [+0.3, +1.5] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | A1 | CLIP-style | +0.0 [-0.6, +0.6] | level |
| MM-IMDb | macro F1, 23 genres | 100 % | A1 | GMC | +1.3 [+0.6, +1.9] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | A1m5 | P, four heads | +0.8 [+0.3, +1.2] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | A1m5 | P | +0.8 [+0.3, +1.2] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | A1m5 | SimCLR | -1.4 [-2.0, -0.9] | worse |
| MM-IMDb | macro F1, 23 genres | 100 % | A1m5 | CoMM | +0.9 [+0.3, +1.4] | level |
| MM-IMDb | macro F1, 23 genres | 100 % | A1m5 | FactorCL | +1.0 [+0.4, +1.7] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | A1m5 | CLIP-style | +0.1 [-0.5, +0.8] | level |
| MM-IMDb | macro F1, 23 genres | 100 % | A1m5 | GMC | +1.3 [+0.7, +2.0] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | 54E | P, four heads | +1.0 [+0.4, +1.5] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | 54E | P | +1.0 [+0.4, +1.5] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | 54E | SimCLR | -1.2 [-1.7, -0.7] | worse |
| MM-IMDb | macro F1, 23 genres | 100 % | 54E | CoMM | +1.1 [+0.5, +1.7] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | 54E | FactorCL | +1.2 [+0.6, +1.8] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | 54E | CLIP-style | +0.3 [-0.3, +0.9] | level |
| MM-IMDb | macro F1, 23 genres | 100 % | 54E | GMC | +1.6 [+1.0, +2.1] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | 54Em5 | P, four heads | +0.8 [+0.3, +1.3] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | 54Em5 | P | +0.8 [+0.3, +1.3] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | 54Em5 | SimCLR | -1.3 [-1.9, -0.8] | worse |
| MM-IMDb | macro F1, 23 genres | 100 % | 54Em5 | CoMM | +0.9 [+0.4, +1.5] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | 54Em5 | FactorCL | +1.1 [+0.5, +1.7] | better |
| MM-IMDb | macro F1, 23 genres | 100 % | 54Em5 | CLIP-style | +0.2 [-0.5, +0.8] | level |
| MM-IMDb | macro F1, 23 genres | 100 % | 54Em5 | GMC | +1.4 [+0.8, +2.0] | better |
| AV-MNIST | digit | 100 % | A1 | P, four heads | +0.1 [-0.3, +0.4] | level |
| AV-MNIST | digit | 100 % | A1 | P | +0.1 [-0.3, +0.4] | level |
| AV-MNIST | digit | 100 % | A1 | SimCLR | +3.4 [+2.8, +4.0] | better |
| AV-MNIST | digit | 100 % | A1 | CoMM | +5.4 [+4.7, +6.1] | better |
| AV-MNIST | digit | 100 % | A1 | FactorCL | +0.2 [-0.2, +0.7] | level |
| AV-MNIST | digit | 100 % | A1 | CLIP-style | +0.5 [+0.1, +0.9] | level |
| AV-MNIST | digit | 100 % | A1 | GMC | +3.7 [+3.1, +4.3] | better |
| AV-MNIST | digit | 100 % | A1m5 | P, four heads | -0.0 [-0.4, +0.4] | level |
| AV-MNIST | digit | 100 % | A1m5 | P | -0.0 [-0.4, +0.4] | level |
| AV-MNIST | digit | 100 % | A1m5 | SimCLR | +3.3 [+2.8, +3.9] | better |
| AV-MNIST | digit | 100 % | A1m5 | CoMM | +5.3 [+4.7, +6.0] | better |
| AV-MNIST | digit | 100 % | A1m5 | FactorCL | +0.1 [-0.3, +0.6] | level |
| AV-MNIST | digit | 100 % | A1m5 | CLIP-style | +0.4 [-0.0, +0.8] | level |
| AV-MNIST | digit | 100 % | A1m5 | GMC | +3.6 [+3.1, +4.2] | better |
| AV-MNIST | digit | 100 % | 54E | P, four heads | +0.1 [-0.3, +0.5] | level |
| AV-MNIST | digit | 100 % | 54E | P | +0.1 [-0.3, +0.5] | level |
| AV-MNIST | digit | 100 % | 54E | SimCLR | +3.4 [+2.9, +3.9] | better |
| AV-MNIST | digit | 100 % | 54E | CoMM | +5.4 [+4.8, +6.1] | better |
| AV-MNIST | digit | 100 % | 54E | FactorCL | +0.2 [-0.2, +0.6] | level |
| AV-MNIST | digit | 100 % | 54E | CLIP-style | +0.5 [+0.0, +1.0] | better |
| AV-MNIST | digit | 100 % | 54E | GMC | +3.7 [+3.1, +4.3] | better |
| AV-MNIST | digit | 100 % | 54Em5 | P, four heads | +0.1 [-0.2, +0.5] | level |
| AV-MNIST | digit | 100 % | 54Em5 | P | +0.1 [-0.2, +0.5] | level |
| AV-MNIST | digit | 100 % | 54Em5 | SimCLR | +3.5 [+2.9, +4.0] | better |
| AV-MNIST | digit | 100 % | 54Em5 | CoMM | +5.5 [+4.8, +6.1] | better |
| AV-MNIST | digit | 100 % | 54Em5 | FactorCL | +0.3 [-0.2, +0.7] | level |
| AV-MNIST | digit | 100 % | 54Em5 | CLIP-style | +0.6 [+0.2, +1.0] | level |
| AV-MNIST | digit | 100 % | 54Em5 | GMC | +3.8 [+3.2, +4.4] | better |
| AV-MNIST | digit | 5-10 % | A1 | P, four heads | +0.3 [+0.0, +0.5] | better |
| AV-MNIST | digit | 5-10 % | A1 | P | +0.3 [+0.0, +0.5] | better |
| AV-MNIST | digit | 5-10 % | A1 | SimCLR | +6.7 [+6.3, +7.2] | better |
| AV-MNIST | digit | 5-10 % | A1 | CoMM | +5.2 [+4.8, +5.7] | better |
| AV-MNIST | digit | 5-10 % | A1 | FactorCL | +0.5 [+0.1, +0.9] | better |
| AV-MNIST | digit | 5-10 % | A1 | CLIP-style | -0.7 [-1.0, -0.4] | worse |
| AV-MNIST | digit | 5-10 % | A1 | GMC | +5.5 [+5.0, +5.9] | better |
| AV-MNIST | digit | 5-10 % | A1m5 | P, four heads | +0.4 [+0.2, +0.6] | better |
| AV-MNIST | digit | 5-10 % | A1m5 | P | +0.4 [+0.2, +0.6] | better |
| AV-MNIST | digit | 5-10 % | A1m5 | SimCLR | +6.8 [+6.4, +7.3] | better |
| AV-MNIST | digit | 5-10 % | A1m5 | CoMM | +5.4 [+4.9, +5.8] | better |
| AV-MNIST | digit | 5-10 % | A1m5 | FactorCL | +0.6 [+0.2, +1.0] | better |
| AV-MNIST | digit | 5-10 % | A1m5 | CLIP-style | -0.6 [-1.0, -0.2] | worse |
| AV-MNIST | digit | 5-10 % | A1m5 | GMC | +5.6 [+5.1, +6.1] | better |
| AV-MNIST | digit | 5-10 % | 54E | P, four heads | +0.1 [-0.2, +0.4] | level |
| AV-MNIST | digit | 5-10 % | 54E | P | +0.1 [-0.2, +0.4] | level |
| AV-MNIST | digit | 5-10 % | 54E | SimCLR | +6.6 [+6.1, +7.0] | better |
| AV-MNIST | digit | 5-10 % | 54E | CoMM | +5.1 [+4.6, +5.6] | better |
| AV-MNIST | digit | 5-10 % | 54E | FactorCL | +0.3 [-0.1, +0.7] | level |
| AV-MNIST | digit | 5-10 % | 54E | CLIP-style | -0.9 [-1.3, -0.5] | worse |
| AV-MNIST | digit | 5-10 % | 54E | GMC | +5.3 [+4.8, +5.7] | better |
| AV-MNIST | digit | 5-10 % | 54Em5 | P, four heads | +0.4 [+0.2, +0.7] | better |
| AV-MNIST | digit | 5-10 % | 54Em5 | P | +0.4 [+0.2, +0.7] | better |
| AV-MNIST | digit | 5-10 % | 54Em5 | SimCLR | +6.9 [+6.4, +7.3] | better |
| AV-MNIST | digit | 5-10 % | 54Em5 | CoMM | +5.4 [+4.9, +5.9] | better |
| AV-MNIST | digit | 5-10 % | 54Em5 | FactorCL | +0.6 [+0.3, +1.0] | better |
| AV-MNIST | digit | 5-10 % | 54Em5 | CLIP-style | -0.6 [-0.9, -0.2] | level |
| AV-MNIST | digit | 5-10 % | 54Em5 | GMC | +5.6 [+5.1, +6.1] | better |
| MOSEI, own | sentiment | 100 % | A1 | P, four heads | -0.2 [-0.9, +0.5] | level |
| MOSEI, own | sentiment | 100 % | A1 | P | -1.1 [-1.8, -0.5] | worse |
| MOSEI, own | sentiment | 100 % | A1 | SimCLR | -1.6 [-2.4, -0.7] | worse |
| MOSEI, own | sentiment | 100 % | A1 | CoMM | +2.9 [+1.7, +4.1] | better |
| MOSEI, own | sentiment | 100 % | A1 | FactorCL | -0.2 [-1.1, +0.7] | level |
| MOSEI, own | sentiment | 100 % | A1 | CLIP-style | +1.2 [+0.3, +2.1] | level |
| MOSEI, own | sentiment | 100 % | A1 | GMC | +1.2 [+0.3, +2.3] | better |
| MOSEI, own | sentiment | 100 % | A1m5 | P, four heads | +0.2 [-0.6, +0.8] | level |
| MOSEI, own | sentiment | 100 % | A1m5 | P | -0.8 [-1.4, -0.2] | level |
| MOSEI, own | sentiment | 100 % | A1m5 | SimCLR | -1.3 [-2.1, -0.3] | worse |
| MOSEI, own | sentiment | 100 % | A1m5 | CoMM | +3.2 [+2.1, +4.5] | better |
| MOSEI, own | sentiment | 100 % | A1m5 | FactorCL | +0.1 [-0.8, +1.0] | level |
| MOSEI, own | sentiment | 100 % | A1m5 | CLIP-style | +1.6 [+0.6, +2.5] | better |
| MOSEI, own | sentiment | 100 % | A1m5 | GMC | +1.6 [+0.6, +2.5] | better |
| MOSEI, own | sentiment | 100 % | 54E | P, four heads | -0.0 [-0.7, +0.7] | level |
| MOSEI, own | sentiment | 100 % | 54E | P | -1.0 [-1.6, -0.3] | worse |
| MOSEI, own | sentiment | 100 % | 54E | SimCLR | -1.4 [-2.2, -0.5] | worse |
| MOSEI, own | sentiment | 100 % | 54E | CoMM | +3.1 [+1.8, +4.3] | better |
| MOSEI, own | sentiment | 100 % | 54E | FactorCL | -0.1 [-1.0, +0.9] | level |
| MOSEI, own | sentiment | 100 % | 54E | CLIP-style | +1.4 [+0.4, +2.4] | better |
| MOSEI, own | sentiment | 100 % | 54E | GMC | +1.4 [+0.5, +2.4] | better |
| MOSEI, own | sentiment | 100 % | 54Em5 | P, four heads | +1.0 [+0.1, +1.8] | better |
| MOSEI, own | sentiment | 100 % | 54Em5 | P | +0.0 [-0.7, +0.7] | level |
| MOSEI, own | sentiment | 100 % | 54Em5 | SimCLR | -0.4 [-1.1, +0.3] | level |
| MOSEI, own | sentiment | 100 % | 54Em5 | CoMM | +4.1 [+2.7, +5.6] | better |
| MOSEI, own | sentiment | 100 % | 54Em5 | FactorCL | +0.9 [+0.1, +1.8] | better |
| MOSEI, own | sentiment | 100 % | 54Em5 | CLIP-style | +2.4 [+1.3, +3.5] | better |
| MOSEI, own | sentiment | 100 % | 54Em5 | GMC | +2.4 [+1.5, +3.3] | better |
| MOSEI, own | happy | 100 % | A1 | P, four heads | +1.0 [+0.1, +1.8] | better |
| MOSEI, own | happy | 100 % | A1 | P | -0.2 [-1.0, +0.6] | level |
| MOSEI, own | happy | 100 % | A1 | SimCLR | -1.1 [-1.9, -0.1] | worse |
| MOSEI, own | happy | 100 % | A1 | CoMM | +3.3 [+2.0, +4.6] | better |
| MOSEI, own | happy | 100 % | A1 | FactorCL | +1.8 [+0.6, +3.1] | better |
| MOSEI, own | happy | 100 % | A1 | CLIP-style | +2.4 [+1.3, +3.5] | better |
| MOSEI, own | happy | 100 % | A1 | GMC | +4.0 [+2.8, +5.3] | better |
| MOSEI, own | happy | 100 % | A1m5 | P, four heads | -0.0 [-0.9, +0.9] | level |
| MOSEI, own | happy | 100 % | A1m5 | P | -1.2 [-2.0, -0.3] | level |
| MOSEI, own | happy | 100 % | A1m5 | SimCLR | -2.0 [-2.9, -1.2] | worse |
| MOSEI, own | happy | 100 % | A1m5 | CoMM | +2.3 [+1.1, +3.6] | better |
| MOSEI, own | happy | 100 % | A1m5 | FactorCL | +0.8 [-0.4, +2.0] | level |
| MOSEI, own | happy | 100 % | A1m5 | CLIP-style | +1.4 [+0.2, +2.5] | better |
| MOSEI, own | happy | 100 % | A1m5 | GMC | +3.0 [+1.6, +4.3] | better |
| MOSEI, own | happy | 100 % | 54E | P, four heads | +0.5 [-0.4, +1.3] | level |
| MOSEI, own | happy | 100 % | 54E | P | -0.7 [-1.5, +0.1] | level |
| MOSEI, own | happy | 100 % | 54E | SimCLR | -1.6 [-2.4, -0.7] | worse |
| MOSEI, own | happy | 100 % | 54E | CoMM | +2.8 [+1.5, +4.2] | better |
| MOSEI, own | happy | 100 % | 54E | FactorCL | +1.3 [+0.1, +2.5] | better |
| MOSEI, own | happy | 100 % | 54E | CLIP-style | +1.9 [+0.7, +3.1] | better |
| MOSEI, own | happy | 100 % | 54E | GMC | +3.5 [+2.1, +4.8] | better |
| MOSEI, own | happy | 100 % | 54Em5 | P, four heads | +0.3 [-0.6, +1.2] | level |
| MOSEI, own | happy | 100 % | 54Em5 | P | -0.9 [-1.7, -0.1] | worse |
| MOSEI, own | happy | 100 % | 54Em5 | SimCLR | -1.7 [-2.6, -0.9] | worse |
| MOSEI, own | happy | 100 % | 54Em5 | CoMM | +2.6 [+1.3, +3.9] | better |
| MOSEI, own | happy | 100 % | 54Em5 | FactorCL | +1.1 [+0.0, +2.3] | better |
| MOSEI, own | happy | 100 % | 54Em5 | CLIP-style | +1.7 [+0.5, +2.9] | better |
| MOSEI, own | happy | 100 % | 54Em5 | GMC | +3.3 [+2.0, +4.6] | better |
| MOSEI, own | sad | 100 % | A1 | P, four heads | +0.2 [-0.8, +1.2] | level |
| MOSEI, own | sad | 100 % | A1 | P | -0.6 [-1.6, +0.4] | level |
| MOSEI, own | sad | 100 % | A1 | SimCLR | -1.2 [-2.4, +0.0] | level |
| MOSEI, own | sad | 100 % | A1 | CoMM | +1.5 [+0.0, +2.8] | better |
| MOSEI, own | sad | 100 % | A1 | FactorCL | +0.5 [-0.7, +1.8] | level |
| MOSEI, own | sad | 100 % | A1 | CLIP-style | +1.6 [+0.5, +2.7] | better |
| MOSEI, own | sad | 100 % | A1 | GMC | +1.9 [+0.5, +3.2] | better |
| MOSEI, own | sad | 100 % | A1m5 | P, four heads | +0.3 [-0.7, +1.3] | level |
| MOSEI, own | sad | 100 % | A1m5 | P | -0.5 [-1.6, +0.5] | level |
| MOSEI, own | sad | 100 % | A1m5 | SimCLR | -1.1 [-2.4, +0.0] | level |
| MOSEI, own | sad | 100 % | A1m5 | CoMM | +1.6 [+0.1, +2.9] | better |
| MOSEI, own | sad | 100 % | A1m5 | FactorCL | +0.6 [-0.6, +1.8] | level |
| MOSEI, own | sad | 100 % | A1m5 | CLIP-style | +1.7 [+0.6, +2.8] | better |
| MOSEI, own | sad | 100 % | A1m5 | GMC | +2.0 [+0.5, +3.4] | better |
| MOSEI, own | sad | 100 % | 54E | P, four heads | +0.5 [-0.5, +1.6] | level |
| MOSEI, own | sad | 100 % | 54E | P | -0.3 [-1.3, +0.8] | level |
| MOSEI, own | sad | 100 % | 54E | SimCLR | -0.9 [-2.1, +0.3] | level |
| MOSEI, own | sad | 100 % | 54E | CoMM | +1.8 [+0.5, +3.0] | better |
| MOSEI, own | sad | 100 % | 54E | FactorCL | +0.8 [-0.5, +2.1] | level |
| MOSEI, own | sad | 100 % | 54E | CLIP-style | +1.9 [+0.7, +3.1] | better |
| MOSEI, own | sad | 100 % | 54E | GMC | +2.2 [+0.8, +3.6] | better |
| MOSEI, own | sad | 100 % | 54Em5 | P, four heads | +0.2 [-1.0, +1.2] | level |
| MOSEI, own | sad | 100 % | 54Em5 | P | -0.7 [-1.7, +0.4] | level |
| MOSEI, own | sad | 100 % | 54Em5 | SimCLR | -1.3 [-2.5, +0.0] | level |
| MOSEI, own | sad | 100 % | 54Em5 | CoMM | +1.4 [+0.1, +2.7] | better |
| MOSEI, own | sad | 100 % | 54Em5 | FactorCL | +0.4 [-0.8, +1.6] | level |
| MOSEI, own | sad | 100 % | 54Em5 | CLIP-style | +1.6 [+0.3, +2.7] | better |
| MOSEI, own | sad | 100 % | 54Em5 | GMC | +1.8 [+0.5, +3.1] | better |
| MOSEI, own | anger | 100 % | A1 | P, four heads | +0.7 [-0.5, +1.9] | level |
| MOSEI, own | anger | 100 % | A1 | P | -1.2 [-2.5, +0.2] | level |
| MOSEI, own | anger | 100 % | A1 | SimCLR | -1.2 [-2.7, +0.3] | level |
| MOSEI, own | anger | 100 % | A1 | CoMM | +0.2 [-1.4, +1.9] | level |
| MOSEI, own | anger | 100 % | A1 | FactorCL | -0.2 [-1.6, +1.3] | level |
| MOSEI, own | anger | 100 % | A1 | CLIP-style | +1.0 [-0.8, +2.8] | level |
| MOSEI, own | anger | 100 % | A1 | GMC | +1.6 [-0.2, +3.1] | level |
| MOSEI, own | anger | 100 % | A1m5 | P, four heads | +0.5 [-0.8, +1.8] | level |
| MOSEI, own | anger | 100 % | A1m5 | P | -1.5 [-2.5, -0.3] | worse |
| MOSEI, own | anger | 100 % | A1m5 | SimCLR | -1.5 [-2.8, -0.2] | worse |
| MOSEI, own | anger | 100 % | A1m5 | CoMM | -0.0 [-1.8, +1.8] | level |
| MOSEI, own | anger | 100 % | A1m5 | FactorCL | -0.4 [-1.8, +1.0] | level |
| MOSEI, own | anger | 100 % | A1m5 | CLIP-style | +0.8 [-0.9, +2.3] | level |
| MOSEI, own | anger | 100 % | A1m5 | GMC | +1.3 [-0.4, +2.8] | level |
| MOSEI, own | anger | 100 % | 54E | P, four heads | +1.2 [-0.2, +2.7] | level |
| MOSEI, own | anger | 100 % | 54E | P | -0.7 [-1.9, +0.7] | level |
| MOSEI, own | anger | 100 % | 54E | SimCLR | -0.7 [-2.1, +0.7] | level |
| MOSEI, own | anger | 100 % | 54E | CoMM | +0.8 [-1.1, +2.6] | level |
| MOSEI, own | anger | 100 % | 54E | FactorCL | +0.4 [-0.9, +1.7] | level |
| MOSEI, own | anger | 100 % | 54E | CLIP-style | +1.6 [-0.3, +3.5] | level |
| MOSEI, own | anger | 100 % | 54E | GMC | +2.1 [+0.4, +3.8] | better |
| MOSEI, own | anger | 100 % | 54Em5 | P, four heads | +1.8 [+0.3, +3.3] | better |
| MOSEI, own | anger | 100 % | 54Em5 | P | -0.1 [-1.4, +1.1] | level |
| MOSEI, own | anger | 100 % | 54Em5 | SimCLR | -0.1 [-1.5, +1.0] | level |
| MOSEI, own | anger | 100 % | 54Em5 | CoMM | +1.3 [-0.5, +3.2] | level |
| MOSEI, own | anger | 100 % | 54Em5 | FactorCL | +0.9 [-0.4, +2.2] | level |
| MOSEI, own | anger | 100 % | 54Em5 | CLIP-style | +2.1 [+0.3, +3.8] | better |
| MOSEI, own | anger | 100 % | 54Em5 | GMC | +2.6 [+1.0, +4.1] | better |
| MOSEI, own | surprise | 100 % | A1 | P, four heads | -1.4 [-2.6, -0.2] | level |
| MOSEI, own | surprise | 100 % | A1 | P | -2.3 [-3.6, -1.0] | worse |
| MOSEI, own | surprise | 100 % | A1 | SimCLR | -2.0 [-3.4, -0.6] | worse |
| MOSEI, own | surprise | 100 % | A1 | CoMM | -0.1 [-2.0, +1.7] | level |
| MOSEI, own | surprise | 100 % | A1 | FactorCL | -0.2 [-1.8, +1.3] | level |
| MOSEI, own | surprise | 100 % | A1 | CLIP-style | -1.1 [-2.6, +0.4] | level |
| MOSEI, own | surprise | 100 % | A1 | GMC | -0.2 [-1.6, +1.3] | level |
| MOSEI, own | surprise | 100 % | A1m5 | P, four heads | -0.0 [-1.3, +1.4] | level |
| MOSEI, own | surprise | 100 % | A1m5 | P | -1.0 [-2.2, +0.4] | level |
| MOSEI, own | surprise | 100 % | A1m5 | SimCLR | -0.6 [-2.0, +0.8] | level |
| MOSEI, own | surprise | 100 % | A1m5 | CoMM | +1.2 [-0.4, +3.0] | level |
| MOSEI, own | surprise | 100 % | A1m5 | FactorCL | +1.2 [-0.3, +2.7] | level |
| MOSEI, own | surprise | 100 % | A1m5 | CLIP-style | +0.2 [-1.2, +1.8] | level |
| MOSEI, own | surprise | 100 % | A1m5 | GMC | +1.2 [-0.4, +2.8] | level |
| MOSEI, own | surprise | 100 % | 54E | P, four heads | -1.7 [-2.9, -0.4] | worse |
| MOSEI, own | surprise | 100 % | 54E | P | -2.6 [-3.8, -1.4] | worse |
| MOSEI, own | surprise | 100 % | 54E | SimCLR | -2.3 [-3.6, -1.0] | worse |
| MOSEI, own | surprise | 100 % | 54E | CoMM | -0.4 [-2.1, +1.2] | level |
| MOSEI, own | surprise | 100 % | 54E | FactorCL | -0.5 [-1.9, +0.9] | level |
| MOSEI, own | surprise | 100 % | 54E | CLIP-style | -1.4 [-2.9, -0.0] | worse |
| MOSEI, own | surprise | 100 % | 54E | GMC | -0.5 [-1.9, +1.0] | level |
| MOSEI, own | surprise | 100 % | 54Em5 | P, four heads | -0.0 [-1.4, +1.4] | level |
| MOSEI, own | surprise | 100 % | 54Em5 | P | -1.0 [-2.3, +0.4] | level |
| MOSEI, own | surprise | 100 % | 54Em5 | SimCLR | -0.6 [-2.1, +0.9] | level |
| MOSEI, own | surprise | 100 % | 54Em5 | CoMM | +1.2 [-0.4, +2.9] | level |
| MOSEI, own | surprise | 100 % | 54Em5 | FactorCL | +1.2 [-0.3, +2.7] | level |
| MOSEI, own | surprise | 100 % | 54Em5 | CLIP-style | +0.2 [-1.2, +1.7] | level |
| MOSEI, own | surprise | 100 % | 54Em5 | GMC | +1.2 [-0.3, +2.8] | level |
| MOSEI, own | disgust | 100 % | A1 | P, four heads | +0.5 [-0.5, +1.5] | level |
| MOSEI, own | disgust | 100 % | A1 | P | -0.2 [-1.4, +1.0] | level |
| MOSEI, own | disgust | 100 % | A1 | SimCLR | -0.5 [-1.6, +0.7] | level |
| MOSEI, own | disgust | 100 % | A1 | CoMM | +1.4 [-0.1, +3.1] | level |
| MOSEI, own | disgust | 100 % | A1 | FactorCL | +0.3 [-1.1, +1.6] | level |
| MOSEI, own | disgust | 100 % | A1 | CLIP-style | +1.1 [-0.3, +2.6] | level |
| MOSEI, own | disgust | 100 % | A1 | GMC | +1.8 [+0.5, +3.2] | better |
| MOSEI, own | disgust | 100 % | A1m5 | P, four heads | +1.4 [+0.3, +2.4] | better |
| MOSEI, own | disgust | 100 % | A1m5 | P | +0.6 [-0.3, +1.5] | level |
| MOSEI, own | disgust | 100 % | A1m5 | SimCLR | +0.4 [-0.6, +1.4] | level |
| MOSEI, own | disgust | 100 % | A1m5 | CoMM | +2.3 [+0.5, +4.1] | better |
| MOSEI, own | disgust | 100 % | A1m5 | FactorCL | +1.1 [-0.1, +2.3] | level |
| MOSEI, own | disgust | 100 % | A1m5 | CLIP-style | +2.0 [+0.6, +3.3] | better |
| MOSEI, own | disgust | 100 % | A1m5 | GMC | +2.6 [+1.4, +3.9] | better |
| MOSEI, own | disgust | 100 % | 54E | P, four heads | +1.2 [+0.0, +2.3] | better |
| MOSEI, own | disgust | 100 % | 54E | P | +0.4 [-0.6, +1.5] | level |
| MOSEI, own | disgust | 100 % | 54E | SimCLR | +0.2 [-0.6, +1.1] | level |
| MOSEI, own | disgust | 100 % | 54E | CoMM | +2.1 [+0.3, +4.1] | better |
| MOSEI, own | disgust | 100 % | 54E | FactorCL | +1.0 [-0.2, +2.2] | level |
| MOSEI, own | disgust | 100 % | 54E | CLIP-style | +1.8 [+0.4, +3.2] | better |
| MOSEI, own | disgust | 100 % | 54E | GMC | +2.5 [+1.3, +3.7] | better |
| MOSEI, own | disgust | 100 % | 54Em5 | P, four heads | +0.4 [-0.8, +1.7] | level |
| MOSEI, own | disgust | 100 % | 54Em5 | P | -0.4 [-1.4, +0.7] | level |
| MOSEI, own | disgust | 100 % | 54Em5 | SimCLR | -0.6 [-1.5, +0.5] | level |
| MOSEI, own | disgust | 100 % | 54Em5 | CoMM | +1.3 [-0.4, +3.3] | level |
| MOSEI, own | disgust | 100 % | 54Em5 | FactorCL | +0.2 [-1.1, +1.4] | level |
| MOSEI, own | disgust | 100 % | 54Em5 | CLIP-style | +1.0 [-0.3, +2.4] | level |
| MOSEI, own | disgust | 100 % | 54Em5 | GMC | +1.7 [+0.4, +3.0] | better |
| MOSEI, own | fear | 100 % | A1 | P, four heads | +2.0 [+0.5, +3.5] | better |
| MOSEI, own | fear | 100 % | A1 | P | +1.3 [-0.2, +2.8] | level |
| MOSEI, own | fear | 100 % | A1 | SimCLR | +0.8 [-1.0, +2.4] | level |
| MOSEI, own | fear | 100 % | A1 | CoMM | +4.1 [+2.1, +5.7] | better |
| MOSEI, own | fear | 100 % | A1 | FactorCL | +3.0 [+1.3, +4.6] | better |
| MOSEI, own | fear | 100 % | A1 | CLIP-style | +2.1 [+0.3, +3.9] | better |
| MOSEI, own | fear | 100 % | A1 | GMC | +4.6 [+2.6, +6.7] | better |
| MOSEI, own | fear | 100 % | A1m5 | P, four heads | +0.6 [-0.8, +2.0] | level |
| MOSEI, own | fear | 100 % | A1m5 | P | -0.1 [-1.9, +1.6] | level |
| MOSEI, own | fear | 100 % | A1m5 | SimCLR | -0.6 [-2.3, +1.1] | level |
| MOSEI, own | fear | 100 % | A1m5 | CoMM | +2.6 [+0.6, +4.5] | better |
| MOSEI, own | fear | 100 % | A1m5 | FactorCL | +1.6 [-0.2, +3.6] | level |
| MOSEI, own | fear | 100 % | A1m5 | CLIP-style | +0.7 [-1.0, +2.5] | level |
| MOSEI, own | fear | 100 % | A1m5 | GMC | +3.2 [+1.1, +5.3] | better |
| MOSEI, own | fear | 100 % | 54E | P, four heads | +1.3 [-0.4, +2.9] | level |
| MOSEI, own | fear | 100 % | 54E | P | +0.6 [-1.0, +2.2] | level |
| MOSEI, own | fear | 100 % | 54E | SimCLR | +0.0 [-1.8, +2.0] | level |
| MOSEI, own | fear | 100 % | 54E | CoMM | +3.3 [+1.2, +5.1] | better |
| MOSEI, own | fear | 100 % | 54E | FactorCL | +2.2 [+0.5, +4.0] | better |
| MOSEI, own | fear | 100 % | 54E | CLIP-style | +1.4 [-0.4, +3.1] | level |
| MOSEI, own | fear | 100 % | 54E | GMC | +3.9 [+1.7, +6.0] | better |
| MOSEI, own | fear | 100 % | 54Em5 | P, four heads | -1.7 [-3.4, +0.0] | level |
| MOSEI, own | fear | 100 % | 54Em5 | P | -2.4 [-4.0, -0.7] | worse |
| MOSEI, own | fear | 100 % | 54Em5 | SimCLR | -2.9 [-4.7, -1.0] | worse |
| MOSEI, own | fear | 100 % | 54Em5 | CoMM | +0.3 [-1.7, +2.4] | level |
| MOSEI, own | fear | 100 % | 54Em5 | FactorCL | -0.7 [-2.6, +1.2] | level |
| MOSEI, own | fear | 100 % | 54Em5 | CLIP-style | -1.6 [-3.4, +0.2] | level |
| MOSEI, own | fear | 100 % | 54Em5 | GMC | +0.9 [-1.3, +3.2] | level |
| MOSEI, own | sentiment | 5-10 % | A1 | P, four heads | +0.5 [+0.1, +1.0] | better |
| MOSEI, own | sentiment | 5-10 % | A1 | P | -1.3 [-1.8, -0.7] | worse |
| MOSEI, own | sentiment | 5-10 % | A1 | SimCLR | -1.6 [-2.2, -1.0] | worse |
| MOSEI, own | sentiment | 5-10 % | A1 | CoMM | +1.5 [+0.6, +2.5] | better |
| MOSEI, own | sentiment | 5-10 % | A1 | FactorCL | -0.5 [-1.2, +0.3] | level |
| MOSEI, own | sentiment | 5-10 % | A1 | CLIP-style | +1.2 [+0.5, +1.9] | better |
| MOSEI, own | sentiment | 5-10 % | A1 | GMC | +2.3 [+1.6, +3.0] | better |
| MOSEI, own | sentiment | 5-10 % | A1m5 | P, four heads | +0.4 [-0.0, +0.8] | level |
| MOSEI, own | sentiment | 5-10 % | A1m5 | P | -1.4 [-1.9, -0.8] | worse |
| MOSEI, own | sentiment | 5-10 % | A1m5 | SimCLR | -1.7 [-2.4, -1.1] | worse |
| MOSEI, own | sentiment | 5-10 % | A1m5 | CoMM | +1.4 [+0.5, +2.3] | better |
| MOSEI, own | sentiment | 5-10 % | A1m5 | FactorCL | -0.6 [-1.3, +0.2] | level |
| MOSEI, own | sentiment | 5-10 % | A1m5 | CLIP-style | +1.1 [+0.3, +1.8] | better |
| MOSEI, own | sentiment | 5-10 % | A1m5 | GMC | +2.2 [+1.5, +2.8] | better |
| MOSEI, own | sentiment | 5-10 % | 54E | P, four heads | -1.1 [-1.8, -0.4] | worse |
| MOSEI, own | sentiment | 5-10 % | 54E | P | -2.9 [-3.9, -1.9] | worse |
| MOSEI, own | sentiment | 5-10 % | 54E | SimCLR | -3.2 [-4.3, -2.2] | worse |
| MOSEI, own | sentiment | 5-10 % | 54E | CoMM | -0.1 [-1.1, +0.9] | level |
| MOSEI, own | sentiment | 5-10 % | 54E | FactorCL | -2.1 [-3.2, -0.9] | worse |
| MOSEI, own | sentiment | 5-10 % | 54E | CLIP-style | -0.4 [-1.4, +0.5] | level |
| MOSEI, own | sentiment | 5-10 % | 54E | GMC | +0.6 [-0.3, +1.7] | level |
| MOSEI, own | sentiment | 5-10 % | 54Em5 | P, four heads | -0.1 [-0.7, +0.5] | level |
| MOSEI, own | sentiment | 5-10 % | 54Em5 | P | -1.9 [-2.8, -1.1] | worse |
| MOSEI, own | sentiment | 5-10 % | 54Em5 | SimCLR | -2.2 [-3.2, -1.3] | worse |
| MOSEI, own | sentiment | 5-10 % | 54Em5 | CoMM | +0.9 [-0.1, +1.9] | level |
| MOSEI, own | sentiment | 5-10 % | 54Em5 | FactorCL | -1.1 [-2.0, -0.1] | worse |
| MOSEI, own | sentiment | 5-10 % | 54Em5 | CLIP-style | +0.6 [-0.3, +1.5] | level |
| MOSEI, own | sentiment | 5-10 % | 54Em5 | GMC | +1.7 [+0.8, +2.6] | better |
| MOSEI, own | happy | 5-10 % | A1 | P, four heads | +0.7 [+0.0, +1.3] | level |
| MOSEI, own | happy | 5-10 % | A1 | P | -2.2 [-3.0, -1.4] | worse |
| MOSEI, own | happy | 5-10 % | A1 | SimCLR | -2.7 [-3.5, -1.8] | worse |
| MOSEI, own | happy | 5-10 % | A1 | CoMM | -0.1 [-1.0, +0.8] | level |
| MOSEI, own | happy | 5-10 % | A1 | FactorCL | -1.3 [-2.2, -0.4] | worse |
| MOSEI, own | happy | 5-10 % | A1 | CLIP-style | -0.1 [-1.0, +0.8] | level |
| MOSEI, own | happy | 5-10 % | A1 | GMC | +2.8 [+2.0, +3.8] | better |
| MOSEI, own | happy | 5-10 % | A1m5 | P, four heads | +0.4 [-0.2, +1.0] | level |
| MOSEI, own | happy | 5-10 % | A1m5 | P | -2.4 [-3.2, -1.7] | worse |
| MOSEI, own | happy | 5-10 % | A1m5 | SimCLR | -3.0 [-3.8, -2.1] | worse |
| MOSEI, own | happy | 5-10 % | A1m5 | CoMM | -0.4 [-1.3, +0.5] | level |
| MOSEI, own | happy | 5-10 % | A1m5 | FactorCL | -1.5 [-2.5, -0.6] | worse |
| MOSEI, own | happy | 5-10 % | A1m5 | CLIP-style | -0.4 [-1.4, +0.6] | level |
| MOSEI, own | happy | 5-10 % | A1m5 | GMC | +2.6 [+1.6, +3.7] | better |
| MOSEI, own | happy | 5-10 % | 54E | P, four heads | +0.2 [-0.5, +0.9] | level |
| MOSEI, own | happy | 5-10 % | 54E | P | -2.6 [-3.4, -1.8] | worse |
| MOSEI, own | happy | 5-10 % | 54E | SimCLR | -3.1 [-4.0, -2.2] | worse |
| MOSEI, own | happy | 5-10 % | 54E | CoMM | -0.5 [-1.4, +0.4] | level |
| MOSEI, own | happy | 5-10 % | 54E | FactorCL | -1.7 [-2.6, -0.7] | worse |
| MOSEI, own | happy | 5-10 % | 54E | CLIP-style | -0.5 [-1.4, +0.4] | level |
| MOSEI, own | happy | 5-10 % | 54E | GMC | +2.4 [+1.4, +3.5] | better |
| MOSEI, own | happy | 5-10 % | 54Em5 | P, four heads | -0.9 [-1.8, -0.1] | worse |
| MOSEI, own | happy | 5-10 % | 54Em5 | P | -3.7 [-4.8, -2.7] | worse |
| MOSEI, own | happy | 5-10 % | 54Em5 | SimCLR | -4.3 [-5.4, -3.1] | worse |
| MOSEI, own | happy | 5-10 % | 54Em5 | CoMM | -1.7 [-2.7, -0.6] | worse |
| MOSEI, own | happy | 5-10 % | 54Em5 | FactorCL | -2.8 [-3.9, -1.7] | worse |
| MOSEI, own | happy | 5-10 % | 54Em5 | CLIP-style | -1.7 [-2.7, -0.6] | worse |
| MOSEI, own | happy | 5-10 % | 54Em5 | GMC | +1.3 [+0.1, +2.5] | level |
| MOSEI, own | sad | 5-10 % | A1 | P, four heads | +0.6 [+0.0, +1.2] | better |
| MOSEI, own | sad | 5-10 % | A1 | P | -2.3 [-3.1, -1.5] | worse |
| MOSEI, own | sad | 5-10 % | A1 | SimCLR | -2.0 [-2.9, -1.0] | worse |
| MOSEI, own | sad | 5-10 % | A1 | CoMM | -1.1 [-2.1, -0.0] | worse |
| MOSEI, own | sad | 5-10 % | A1 | FactorCL | -2.0 [-3.0, -1.0] | worse |
| MOSEI, own | sad | 5-10 % | A1 | CLIP-style | -1.0 [-1.8, -0.2] | worse |
| MOSEI, own | sad | 5-10 % | A1 | GMC | +0.7 [-0.0, +1.5] | level |
| MOSEI, own | sad | 5-10 % | A1m5 | P, four heads | +0.2 [-0.4, +0.8] | level |
| MOSEI, own | sad | 5-10 % | A1m5 | P | -2.7 [-3.5, -2.0] | worse |
| MOSEI, own | sad | 5-10 % | A1m5 | SimCLR | -2.4 [-3.3, -1.5] | worse |
| MOSEI, own | sad | 5-10 % | A1m5 | CoMM | -1.5 [-2.6, -0.5] | level |
| MOSEI, own | sad | 5-10 % | A1m5 | FactorCL | -2.4 [-3.4, -1.4] | worse |
| MOSEI, own | sad | 5-10 % | A1m5 | CLIP-style | -1.4 [-2.3, -0.6] | level |
| MOSEI, own | sad | 5-10 % | A1m5 | GMC | +0.3 [-0.6, +1.2] | level |
| MOSEI, own | sad | 5-10 % | 54E | P, four heads | -0.2 [-1.1, +0.7] | level |
| MOSEI, own | sad | 5-10 % | 54E | P | -3.1 [-4.1, -2.1] | worse |
| MOSEI, own | sad | 5-10 % | 54E | SimCLR | -2.8 [-3.9, -1.6] | worse |
| MOSEI, own | sad | 5-10 % | 54E | CoMM | -1.8 [-2.9, -0.8] | worse |
| MOSEI, own | sad | 5-10 % | 54E | FactorCL | -2.8 [-3.9, -1.7] | worse |
| MOSEI, own | sad | 5-10 % | 54E | CLIP-style | -1.7 [-2.9, -0.7] | worse |
| MOSEI, own | sad | 5-10 % | 54E | GMC | -0.1 [-1.0, +0.9] | level |
| MOSEI, own | sad | 5-10 % | 54Em5 | P, four heads | +1.1 [+0.4, +1.7] | better |
| MOSEI, own | sad | 5-10 % | 54Em5 | P | -1.9 [-2.6, -1.2] | worse |
| MOSEI, own | sad | 5-10 % | 54Em5 | SimCLR | -1.6 [-2.4, -0.8] | worse |
| MOSEI, own | sad | 5-10 % | 54Em5 | CoMM | -0.6 [-1.7, +0.3] | level |
| MOSEI, own | sad | 5-10 % | 54Em5 | FactorCL | -1.6 [-2.6, -0.6] | worse |
| MOSEI, own | sad | 5-10 % | 54Em5 | CLIP-style | -0.5 [-1.5, +0.3] | level |
| MOSEI, own | sad | 5-10 % | 54Em5 | GMC | +1.1 [+0.3, +2.0] | better |
| MOSEI, own | anger | 5-10 % | A1 | P, four heads | +0.2 [-0.4, +0.9] | level |
| MOSEI, own | anger | 5-10 % | A1 | P | -1.7 [-2.7, -0.7] | worse |
| MOSEI, own | anger | 5-10 % | A1 | SimCLR | -0.1 [-1.2, +0.9] | level |
| MOSEI, own | anger | 5-10 % | A1 | CoMM | -1.4 [-2.4, -0.3] | worse |
| MOSEI, own | anger | 5-10 % | A1 | FactorCL | -1.0 [-2.0, +0.0] | level |
| MOSEI, own | anger | 5-10 % | A1 | CLIP-style | -0.8 [-2.0, +0.5] | level |
| MOSEI, own | anger | 5-10 % | A1 | GMC | +0.6 [-0.3, +1.6] | level |
| MOSEI, own | anger | 5-10 % | A1m5 | P, four heads | -0.1 [-0.8, +0.6] | level |
| MOSEI, own | anger | 5-10 % | A1m5 | P | -2.1 [-3.0, -1.1] | worse |
| MOSEI, own | anger | 5-10 % | A1m5 | SimCLR | -0.5 [-1.5, +0.5] | level |
| MOSEI, own | anger | 5-10 % | A1m5 | CoMM | -1.7 [-3.0, -0.5] | worse |
| MOSEI, own | anger | 5-10 % | A1m5 | FactorCL | -1.3 [-2.2, -0.4] | worse |
| MOSEI, own | anger | 5-10 % | A1m5 | CLIP-style | -1.1 [-2.2, +0.0] | level |
| MOSEI, own | anger | 5-10 % | A1m5 | GMC | +0.3 [-0.8, +1.3] | level |
| MOSEI, own | anger | 5-10 % | 54E | P, four heads | +0.0 [-0.8, +0.9] | level |
| MOSEI, own | anger | 5-10 % | 54E | P | -1.9 [-3.2, -0.6] | worse |
| MOSEI, own | anger | 5-10 % | 54E | SimCLR | -0.3 [-1.7, +1.2] | level |
| MOSEI, own | anger | 5-10 % | 54E | CoMM | -1.5 [-2.7, -0.3] | worse |
| MOSEI, own | anger | 5-10 % | 54E | FactorCL | -1.1 [-2.2, +0.0] | level |
| MOSEI, own | anger | 5-10 % | 54E | CLIP-style | -0.9 [-2.0, +0.3] | level |
| MOSEI, own | anger | 5-10 % | 54E | GMC | +0.5 [-0.5, +1.5] | level |
| MOSEI, own | anger | 5-10 % | 54Em5 | P, four heads | -1.4 [-2.1, -0.7] | worse |
| MOSEI, own | anger | 5-10 % | 54Em5 | P | -3.3 [-4.4, -2.1] | worse |
| MOSEI, own | anger | 5-10 % | 54Em5 | SimCLR | -1.7 [-3.0, -0.5] | worse |
| MOSEI, own | anger | 5-10 % | 54Em5 | CoMM | -2.9 [-4.4, -1.6] | worse |
| MOSEI, own | anger | 5-10 % | 54Em5 | FactorCL | -2.6 [-3.5, -1.6] | worse |
| MOSEI, own | anger | 5-10 % | 54Em5 | CLIP-style | -2.3 [-3.3, -1.4] | worse |
| MOSEI, own | anger | 5-10 % | 54Em5 | GMC | -1.0 [-2.2, +0.1] | level |
| MOSEI, own | surprise | 5-10 % | A1 | P, four heads | +0.0 [-0.5, +0.7] | level |
| MOSEI, own | surprise | 5-10 % | A1 | P | -1.9 [-2.6, -1.1] | worse |
| MOSEI, own | surprise | 5-10 % | A1 | SimCLR | -1.6 [-2.5, -0.7] | worse |
| MOSEI, own | surprise | 5-10 % | A1 | CoMM | -0.3 [-1.4, +0.8] | level |
| MOSEI, own | surprise | 5-10 % | A1 | FactorCL | -1.1 [-2.1, -0.2] | worse |
| MOSEI, own | surprise | 5-10 % | A1 | CLIP-style | -0.5 [-1.4, +0.4] | level |
| MOSEI, own | surprise | 5-10 % | A1 | GMC | +0.6 [-0.4, +1.6] | level |
| MOSEI, own | surprise | 5-10 % | A1m5 | P, four heads | +0.3 [-0.4, +1.0] | level |
| MOSEI, own | surprise | 5-10 % | A1m5 | P | -1.7 [-2.4, -0.9] | worse |
| MOSEI, own | surprise | 5-10 % | A1m5 | SimCLR | -1.4 [-2.2, -0.4] | worse |
| MOSEI, own | surprise | 5-10 % | A1m5 | CoMM | -0.1 [-1.3, +1.1] | level |
| MOSEI, own | surprise | 5-10 % | A1m5 | FactorCL | -0.9 [-1.9, +0.1] | level |
| MOSEI, own | surprise | 5-10 % | A1m5 | CLIP-style | -0.3 [-1.2, +0.6] | level |
| MOSEI, own | surprise | 5-10 % | A1m5 | GMC | +0.8 [-0.2, +1.9] | level |
| MOSEI, own | surprise | 5-10 % | 54E | P, four heads | +1.0 [+0.3, +1.7] | better |
| MOSEI, own | surprise | 5-10 % | 54E | P | -1.0 [-1.6, -0.2] | worse |
| MOSEI, own | surprise | 5-10 % | 54E | SimCLR | -0.7 [-1.5, +0.2] | level |
| MOSEI, own | surprise | 5-10 % | 54E | CoMM | +0.6 [-0.6, +1.8] | level |
| MOSEI, own | surprise | 5-10 % | 54E | FactorCL | -0.2 [-1.2, +0.8] | level |
| MOSEI, own | surprise | 5-10 % | 54E | CLIP-style | +0.4 [-0.5, +1.4] | level |
| MOSEI, own | surprise | 5-10 % | 54E | GMC | +1.5 [+0.6, +2.5] | better |
| MOSEI, own | surprise | 5-10 % | 54Em5 | P, four heads | +0.2 [-0.5, +1.0] | level |
| MOSEI, own | surprise | 5-10 % | 54Em5 | P | -1.7 [-2.4, -0.9] | worse |
| MOSEI, own | surprise | 5-10 % | 54Em5 | SimCLR | -1.4 [-2.2, -0.5] | worse |
| MOSEI, own | surprise | 5-10 % | 54Em5 | CoMM | -0.1 [-1.2, +1.0] | level |
| MOSEI, own | surprise | 5-10 % | 54Em5 | FactorCL | -0.9 [-1.9, +0.1] | level |
| MOSEI, own | surprise | 5-10 % | 54Em5 | CLIP-style | -0.3 [-1.2, +0.6] | level |
| MOSEI, own | surprise | 5-10 % | 54Em5 | GMC | +0.8 [-0.1, +1.8] | level |
| MOSEI, own | disgust | 5-10 % | A1 | P, four heads | +0.2 [-0.5, +0.9] | level |
| MOSEI, own | disgust | 5-10 % | A1 | P | -2.7 [-3.9, -1.5] | worse |
| MOSEI, own | disgust | 5-10 % | A1 | SimCLR | -2.7 [-4.1, -1.5] | worse |
| MOSEI, own | disgust | 5-10 % | A1 | CoMM | -0.4 [-1.7, +0.9] | level |
| MOSEI, own | disgust | 5-10 % | A1 | FactorCL | -0.9 [-2.1, +0.2] | level |
| MOSEI, own | disgust | 5-10 % | A1 | CLIP-style | -1.3 [-2.5, -0.1] | worse |
| MOSEI, own | disgust | 5-10 % | A1 | GMC | +1.6 [+0.4, +2.7] | better |
| MOSEI, own | disgust | 5-10 % | A1m5 | P, four heads | +0.4 [-0.3, +1.2] | level |
| MOSEI, own | disgust | 5-10 % | A1m5 | P | -2.4 [-3.4, -1.6] | worse |
| MOSEI, own | disgust | 5-10 % | A1m5 | SimCLR | -2.4 [-3.6, -1.4] | worse |
| MOSEI, own | disgust | 5-10 % | A1m5 | CoMM | -0.1 [-1.4, +1.1] | level |
| MOSEI, own | disgust | 5-10 % | A1m5 | FactorCL | -0.7 [-1.8, +0.5] | level |
| MOSEI, own | disgust | 5-10 % | A1m5 | CLIP-style | -1.0 [-2.2, +0.1] | level |
| MOSEI, own | disgust | 5-10 % | A1m5 | GMC | +1.9 [+0.9, +2.9] | better |
| MOSEI, own | disgust | 5-10 % | 54E | P, four heads | +0.1 [-0.6, +0.8] | level |
| MOSEI, own | disgust | 5-10 % | 54E | P | -2.7 [-3.9, -1.6] | worse |
| MOSEI, own | disgust | 5-10 % | 54E | SimCLR | -2.8 [-4.1, -1.5] | worse |
| MOSEI, own | disgust | 5-10 % | 54E | CoMM | -0.4 [-1.7, +0.7] | level |
| MOSEI, own | disgust | 5-10 % | 54E | FactorCL | -1.0 [-2.2, +0.1] | level |
| MOSEI, own | disgust | 5-10 % | 54E | CLIP-style | -1.3 [-2.7, -0.1] | worse |
| MOSEI, own | disgust | 5-10 % | 54E | GMC | +1.5 [+0.4, +2.6] | better |
| MOSEI, own | disgust | 5-10 % | 54Em5 | P, four heads | +0.6 [-0.1, +1.3] | level |
| MOSEI, own | disgust | 5-10 % | 54Em5 | P | -2.3 [-3.4, -1.2] | worse |
| MOSEI, own | disgust | 5-10 % | 54Em5 | SimCLR | -2.3 [-3.6, -1.1] | worse |
| MOSEI, own | disgust | 5-10 % | 54Em5 | CoMM | +0.0 [-1.2, +1.2] | level |
| MOSEI, own | disgust | 5-10 % | 54Em5 | FactorCL | -0.5 [-1.7, +0.6] | level |
| MOSEI, own | disgust | 5-10 % | 54Em5 | CLIP-style | -0.9 [-2.1, +0.4] | level |
| MOSEI, own | disgust | 5-10 % | 54Em5 | GMC | +2.0 [+0.9, +3.0] | better |
| MOSEI, own | fear | 5-10 % | A1 | P, four heads | -0.1 [-1.0, +0.7] | level |
| MOSEI, own | fear | 5-10 % | A1 | P | -1.6 [-2.4, -0.8] | worse |
| MOSEI, own | fear | 5-10 % | A1 | SimCLR | -2.4 [-3.5, -1.3] | worse |
| MOSEI, own | fear | 5-10 % | A1 | CoMM | +0.2 [-1.3, +1.5] | level |
| MOSEI, own | fear | 5-10 % | A1 | FactorCL | -1.8 [-3.2, -0.5] | worse |
| MOSEI, own | fear | 5-10 % | A1 | CLIP-style | -1.7 [-3.0, -0.4] | worse |
| MOSEI, own | fear | 5-10 % | A1 | GMC | +1.1 [+0.0, +2.3] | level |
| MOSEI, own | fear | 5-10 % | A1m5 | P, four heads | +0.0 [-0.9, +0.9] | level |
| MOSEI, own | fear | 5-10 % | A1m5 | P | -1.5 [-2.4, -0.5] | worse |
| MOSEI, own | fear | 5-10 % | A1m5 | SimCLR | -2.3 [-3.5, -1.1] | worse |
| MOSEI, own | fear | 5-10 % | A1m5 | CoMM | +0.3 [-1.0, +1.6] | level |
| MOSEI, own | fear | 5-10 % | A1m5 | FactorCL | -1.6 [-2.9, -0.4] | worse |
| MOSEI, own | fear | 5-10 % | A1m5 | CLIP-style | -1.6 [-2.7, -0.4] | worse |
| MOSEI, own | fear | 5-10 % | A1m5 | GMC | +1.3 [+0.2, +2.5] | better |
| MOSEI, own | fear | 5-10 % | 54E | P, four heads | -0.2 [-1.1, +0.7] | level |
| MOSEI, own | fear | 5-10 % | 54E | P | -1.7 [-2.5, -0.7] | worse |
| MOSEI, own | fear | 5-10 % | 54E | SimCLR | -2.5 [-3.7, -1.3] | worse |
| MOSEI, own | fear | 5-10 % | 54E | CoMM | +0.1 [-1.3, +1.5] | level |
| MOSEI, own | fear | 5-10 % | 54E | FactorCL | -1.8 [-3.3, -0.6] | worse |
| MOSEI, own | fear | 5-10 % | 54E | CLIP-style | -1.8 [-3.0, -0.5] | worse |
| MOSEI, own | fear | 5-10 % | 54E | GMC | +1.1 [-0.0, +2.3] | level |
| MOSEI, own | fear | 5-10 % | 54Em5 | P, four heads | -0.6 [-1.5, +0.3] | level |
| MOSEI, own | fear | 5-10 % | 54Em5 | P | -2.1 [-3.1, -1.1] | worse |
| MOSEI, own | fear | 5-10 % | 54Em5 | SimCLR | -2.9 [-4.1, -1.8] | worse |
| MOSEI, own | fear | 5-10 % | 54Em5 | CoMM | -0.3 [-1.6, +1.0] | level |
| MOSEI, own | fear | 5-10 % | 54Em5 | FactorCL | -2.2 [-3.5, -1.1] | worse |
| MOSEI, own | fear | 5-10 % | 54Em5 | CLIP-style | -2.2 [-3.3, -1.1] | worse |
| MOSEI, own | fear | 5-10 % | 54Em5 | GMC | +0.7 [-0.5, +1.9] | level |
| MOSEI, FactorCL | sentiment | 100 % | A1 | P, four heads | -0.5 [-1.3, +0.3] | level |
| MOSEI, FactorCL | sentiment | 100 % | A1 | P | -0.7 [-1.5, +0.1] | level |
| MOSEI, FactorCL | sentiment | 100 % | A1 | SimCLR | -0.1 [-1.0, +0.8] | level |
| MOSEI, FactorCL | sentiment | 100 % | A1 | FactorCL | +0.8 [-0.2, +1.7] | level |
| MOSEI, FactorCL | sentiment | 100 % | A1 | CLIP-style | +6.6 [+5.1, +8.0] | better |
| MOSEI, FactorCL | sentiment | 100 % | A1 | GMC | -0.6 [-1.6, +0.3] | level |
| MOSEI, FactorCL | sentiment | 100 % | A1m5 | P, four heads | -0.8 [-1.6, +0.0] | level |
| MOSEI, FactorCL | sentiment | 100 % | A1m5 | P | -1.0 [-1.9, -0.1] | worse |
| MOSEI, FactorCL | sentiment | 100 % | A1m5 | SimCLR | -0.4 [-1.4, +0.6] | level |
| MOSEI, FactorCL | sentiment | 100 % | A1m5 | FactorCL | +0.5 [-0.5, +1.5] | level |
| MOSEI, FactorCL | sentiment | 100 % | A1m5 | CLIP-style | +6.3 [+4.9, +7.8] | better |
| MOSEI, FactorCL | sentiment | 100 % | A1m5 | GMC | -0.9 [-1.9, +0.1] | level |
| MOSEI, FactorCL | sentiment | 100 % | 54E | P, four heads | -1.6 [-2.5, -0.6] | worse |
| MOSEI, FactorCL | sentiment | 100 % | 54E | P | -1.8 [-2.8, -0.8] | worse |
| MOSEI, FactorCL | sentiment | 100 % | 54E | SimCLR | -1.2 [-2.2, -0.1] | worse |
| MOSEI, FactorCL | sentiment | 100 % | 54E | FactorCL | -0.3 [-1.1, +0.5] | level |
| MOSEI, FactorCL | sentiment | 100 % | 54E | CLIP-style | +5.5 [+4.1, +6.9] | better |
| MOSEI, FactorCL | sentiment | 100 % | 54E | GMC | -1.7 [-2.8, -0.6] | worse |
| MOSEI, FactorCL | sentiment | 100 % | 54Em5 | P, four heads | -2.2 [-3.2, -1.1] | worse |
| MOSEI, FactorCL | sentiment | 100 % | 54Em5 | P | -2.4 [-3.4, -1.4] | worse |
| MOSEI, FactorCL | sentiment | 100 % | 54Em5 | SimCLR | -1.8 [-2.7, -0.8] | worse |
| MOSEI, FactorCL | sentiment | 100 % | 54Em5 | FactorCL | -0.9 [-1.8, +0.0] | level |
| MOSEI, FactorCL | sentiment | 100 % | 54Em5 | CLIP-style | +4.9 [+3.6, +6.2] | better |
| MOSEI, FactorCL | sentiment | 100 % | 54Em5 | GMC | -2.3 [-3.4, -1.2] | worse |
| MOSEI, FactorCL | happy | 100 % | A1 | P, four heads | +0.5 [-0.4, +1.4] | level |
| MOSEI, FactorCL | happy | 100 % | A1 | P | +0.5 [-0.4, +1.4] | level |
| MOSEI, FactorCL | happy | 100 % | A1 | SimCLR | +0.2 [-1.0, +1.3] | level |
| MOSEI, FactorCL | happy | 100 % | A1 | FactorCL | +2.4 [+1.2, +3.5] | better |
| MOSEI, FactorCL | happy | 100 % | A1 | CLIP-style | +8.1 [+6.2, +10.0] | better |
| MOSEI, FactorCL | happy | 100 % | A1 | GMC | +1.7 [+0.5, +2.8] | better |
| MOSEI, FactorCL | happy | 100 % | A1m5 | P, four heads | +0.0 [-0.8, +0.8] | level |
| MOSEI, FactorCL | happy | 100 % | A1m5 | P | -0.0 [-1.0, +0.9] | level |
| MOSEI, FactorCL | happy | 100 % | A1m5 | SimCLR | -0.3 [-1.6, +0.9] | level |
| MOSEI, FactorCL | happy | 100 % | A1m5 | FactorCL | +1.9 [+0.7, +3.1] | better |
| MOSEI, FactorCL | happy | 100 % | A1m5 | CLIP-style | +7.6 [+5.8, +9.4] | better |
| MOSEI, FactorCL | happy | 100 % | A1m5 | GMC | +1.2 [-0.0, +2.4] | level |
| MOSEI, FactorCL | happy | 100 % | 54E | P, four heads | -0.8 [-2.0, +0.3] | level |
| MOSEI, FactorCL | happy | 100 % | 54E | P | -0.9 [-2.0, +0.3] | level |
| MOSEI, FactorCL | happy | 100 % | 54E | SimCLR | -1.1 [-2.3, -0.0] | level |
| MOSEI, FactorCL | happy | 100 % | 54E | FactorCL | +1.0 [-0.3, +2.3] | level |
| MOSEI, FactorCL | happy | 100 % | 54E | CLIP-style | +6.8 [+4.8, +8.6] | better |
| MOSEI, FactorCL | happy | 100 % | 54E | GMC | +0.3 [-1.1, +1.6] | level |
| MOSEI, FactorCL | happy | 100 % | 54Em5 | P, four heads | -1.2 [-2.4, +0.0] | level |
| MOSEI, FactorCL | happy | 100 % | 54Em5 | P | -1.3 [-2.3, -0.2] | worse |
| MOSEI, FactorCL | happy | 100 % | 54Em5 | SimCLR | -1.5 [-2.7, -0.4] | level |
| MOSEI, FactorCL | happy | 100 % | 54Em5 | FactorCL | +0.6 [-0.6, +2.0] | level |
| MOSEI, FactorCL | happy | 100 % | 54Em5 | CLIP-style | +6.4 [+4.5, +8.2] | better |
| MOSEI, FactorCL | happy | 100 % | 54Em5 | GMC | -0.0 [-1.3, +1.2] | level |
| MOSEI, FactorCL | sad | 100 % | A1 | P, four heads | +0.5 [-0.4, +1.4] | level |
| MOSEI, FactorCL | sad | 100 % | A1 | P | -0.3 [-1.2, +0.6] | level |
| MOSEI, FactorCL | sad | 100 % | A1 | SimCLR | +0.1 [-0.9, +1.3] | level |
| MOSEI, FactorCL | sad | 100 % | A1 | FactorCL | +1.2 [-0.0, +2.7] | level |
| MOSEI, FactorCL | sad | 100 % | A1 | CLIP-style | +6.6 [+4.9, +8.2] | better |
| MOSEI, FactorCL | sad | 100 % | A1 | GMC | +1.0 [-0.1, +2.3] | level |
| MOSEI, FactorCL | sad | 100 % | A1m5 | P, four heads | +0.4 [-0.6, +1.3] | level |
| MOSEI, FactorCL | sad | 100 % | A1m5 | P | -0.4 [-1.4, +0.6] | level |
| MOSEI, FactorCL | sad | 100 % | A1m5 | SimCLR | +0.0 [-1.1, +1.2] | level |
| MOSEI, FactorCL | sad | 100 % | A1m5 | FactorCL | +1.1 [-0.2, +2.5] | level |
| MOSEI, FactorCL | sad | 100 % | A1m5 | CLIP-style | +6.4 [+4.5, +8.2] | better |
| MOSEI, FactorCL | sad | 100 % | A1m5 | GMC | +0.9 [-0.3, +2.0] | level |
| MOSEI, FactorCL | sad | 100 % | 54E | P, four heads | -0.9 [-2.1, +0.2] | level |
| MOSEI, FactorCL | sad | 100 % | 54E | P | -1.7 [-2.8, -0.7] | worse |
| MOSEI, FactorCL | sad | 100 % | 54E | SimCLR | -1.2 [-2.4, -0.1] | worse |
| MOSEI, FactorCL | sad | 100 % | 54E | FactorCL | -0.1 [-1.4, +1.3] | level |
| MOSEI, FactorCL | sad | 100 % | 54E | CLIP-style | +5.2 [+3.4, +7.0] | better |
| MOSEI, FactorCL | sad | 100 % | 54E | GMC | -0.4 [-1.5, +0.8] | level |
| MOSEI, FactorCL | sad | 100 % | 54Em5 | P, four heads | -1.0 [-2.0, +0.1] | level |
| MOSEI, FactorCL | sad | 100 % | 54Em5 | P | -1.8 [-2.9, -0.7] | worse |
| MOSEI, FactorCL | sad | 100 % | 54Em5 | SimCLR | -1.3 [-2.5, -0.1] | worse |
| MOSEI, FactorCL | sad | 100 % | 54Em5 | FactorCL | -0.2 [-1.6, +1.2] | level |
| MOSEI, FactorCL | sad | 100 % | 54Em5 | CLIP-style | +5.1 [+3.4, +6.6] | better |
| MOSEI, FactorCL | sad | 100 % | 54Em5 | GMC | -0.4 [-1.5, +0.6] | level |
| MOSEI, FactorCL | anger | 100 % | A1 | P, four heads | +1.2 [-0.2, +2.6] | level |
| MOSEI, FactorCL | anger | 100 % | A1 | P | +0.6 [-0.6, +1.9] | level |
| MOSEI, FactorCL | anger | 100 % | A1 | SimCLR | +0.6 [-0.8, +2.1] | level |
| MOSEI, FactorCL | anger | 100 % | A1 | FactorCL | +1.6 [+0.1, +3.3] | better |
| MOSEI, FactorCL | anger | 100 % | A1 | CLIP-style | +5.4 [+3.5, +7.5] | better |
| MOSEI, FactorCL | anger | 100 % | A1 | GMC | +1.0 [-0.6, +2.6] | level |
| MOSEI, FactorCL | anger | 100 % | A1m5 | P, four heads | +1.3 [+0.1, +2.7] | level |
| MOSEI, FactorCL | anger | 100 % | A1m5 | P | +0.8 [-0.5, +2.0] | level |
| MOSEI, FactorCL | anger | 100 % | A1m5 | SimCLR | +0.7 [-0.7, +2.2] | level |
| MOSEI, FactorCL | anger | 100 % | A1m5 | FactorCL | +1.8 [+0.2, +3.3] | better |
| MOSEI, FactorCL | anger | 100 % | A1m5 | CLIP-style | +5.6 [+3.7, +7.5] | better |
| MOSEI, FactorCL | anger | 100 % | A1m5 | GMC | +1.1 [-0.5, +2.7] | level |
| MOSEI, FactorCL | anger | 100 % | 54E | P, four heads | -0.3 [-1.8, +1.3] | level |
| MOSEI, FactorCL | anger | 100 % | 54E | P | -0.9 [-2.3, +0.5] | level |
| MOSEI, FactorCL | anger | 100 % | 54E | SimCLR | -0.9 [-2.5, +0.8] | level |
| MOSEI, FactorCL | anger | 100 % | 54E | FactorCL | +0.1 [-1.5, +1.6] | level |
| MOSEI, FactorCL | anger | 100 % | 54E | CLIP-style | +3.9 [+2.0, +5.9] | better |
| MOSEI, FactorCL | anger | 100 % | 54E | GMC | -0.5 [-2.0, +1.0] | level |
| MOSEI, FactorCL | anger | 100 % | 54Em5 | P, four heads | -0.1 [-1.5, +1.3] | level |
| MOSEI, FactorCL | anger | 100 % | 54Em5 | P | -0.7 [-1.9, +0.6] | level |
| MOSEI, FactorCL | anger | 100 % | 54Em5 | SimCLR | -0.7 [-2.3, +0.9] | level |
| MOSEI, FactorCL | anger | 100 % | 54Em5 | FactorCL | +0.4 [-1.3, +2.2] | level |
| MOSEI, FactorCL | anger | 100 % | 54Em5 | CLIP-style | +4.2 [+2.1, +6.2] | better |
| MOSEI, FactorCL | anger | 100 % | 54Em5 | GMC | -0.3 [-1.9, +1.3] | level |
| MOSEI, FactorCL | surprise | 100 % | A1 | P, four heads | +0.2 [-1.1, +1.5] | level |
| MOSEI, FactorCL | surprise | 100 % | A1 | P | -0.7 [-1.9, +0.5] | level |
| MOSEI, FactorCL | surprise | 100 % | A1 | SimCLR | -0.9 [-2.2, +0.5] | level |
| MOSEI, FactorCL | surprise | 100 % | A1 | FactorCL | +1.8 [+0.1, +3.5] | better |
| MOSEI, FactorCL | surprise | 100 % | A1 | CLIP-style | +6.1 [+4.1, +8.1] | better |
| MOSEI, FactorCL | surprise | 100 % | A1 | GMC | +1.5 [+0.1, +2.9] | level |
| MOSEI, FactorCL | surprise | 100 % | A1m5 | P, four heads | +0.3 [-1.1, +1.6] | level |
| MOSEI, FactorCL | surprise | 100 % | A1m5 | P | -0.7 [-2.1, +0.7] | level |
| MOSEI, FactorCL | surprise | 100 % | A1m5 | SimCLR | -0.8 [-2.3, +0.6] | level |
| MOSEI, FactorCL | surprise | 100 % | A1m5 | FactorCL | +1.9 [+0.1, +3.5] | better |
| MOSEI, FactorCL | surprise | 100 % | A1m5 | CLIP-style | +6.1 [+4.1, +8.0] | better |
| MOSEI, FactorCL | surprise | 100 % | A1m5 | GMC | +1.6 [-0.1, +3.1] | level |
| MOSEI, FactorCL | surprise | 100 % | 54E | P, four heads | -0.5 [-1.9, +0.7] | level |
| MOSEI, FactorCL | surprise | 100 % | 54E | P | -1.5 [-2.7, -0.2] | worse |
| MOSEI, FactorCL | surprise | 100 % | 54E | SimCLR | -1.6 [-2.8, -0.3] | worse |
| MOSEI, FactorCL | surprise | 100 % | 54E | FactorCL | +1.1 [-0.5, +2.7] | level |
| MOSEI, FactorCL | surprise | 100 % | 54E | CLIP-style | +5.3 [+3.2, +7.4] | better |
| MOSEI, FactorCL | surprise | 100 % | 54E | GMC | +0.7 [-0.8, +2.3] | level |
| MOSEI, FactorCL | surprise | 100 % | 54Em5 | P, four heads | +0.8 [-0.7, +2.3] | level |
| MOSEI, FactorCL | surprise | 100 % | 54Em5 | P | -0.1 [-1.6, +1.3] | level |
| MOSEI, FactorCL | surprise | 100 % | 54Em5 | SimCLR | -0.3 [-1.8, +1.2] | level |
| MOSEI, FactorCL | surprise | 100 % | 54Em5 | FactorCL | +2.4 [+0.6, +4.3] | better |
| MOSEI, FactorCL | surprise | 100 % | 54Em5 | CLIP-style | +6.6 [+4.6, +8.7] | better |
| MOSEI, FactorCL | surprise | 100 % | 54Em5 | GMC | +2.1 [+0.6, +3.5] | better |
| MOSEI, FactorCL | disgust | 100 % | A1 | P, four heads | -0.6 [-1.6, +0.5] | level |
| MOSEI, FactorCL | disgust | 100 % | A1 | P | -0.5 [-1.3, +0.5] | level |
| MOSEI, FactorCL | disgust | 100 % | A1 | SimCLR | -0.9 [-1.9, +0.0] | level |
| MOSEI, FactorCL | disgust | 100 % | A1 | FactorCL | +0.9 [-0.4, +2.2] | level |
| MOSEI, FactorCL | disgust | 100 % | A1 | CLIP-style | +7.6 [+5.9, +9.2] | better |
| MOSEI, FactorCL | disgust | 100 % | A1 | GMC | -0.4 [-1.5, +0.8] | level |
| MOSEI, FactorCL | disgust | 100 % | A1m5 | P, four heads | -0.6 [-1.5, +0.2] | level |
| MOSEI, FactorCL | disgust | 100 % | A1m5 | P | -0.5 [-1.5, +0.4] | level |
| MOSEI, FactorCL | disgust | 100 % | A1m5 | SimCLR | -1.0 [-2.1, +0.1] | level |
| MOSEI, FactorCL | disgust | 100 % | A1m5 | FactorCL | +0.8 [-0.4, +2.0] | level |
| MOSEI, FactorCL | disgust | 100 % | A1m5 | CLIP-style | +7.5 [+5.8, +9.0] | better |
| MOSEI, FactorCL | disgust | 100 % | A1m5 | GMC | -0.5 [-1.6, +0.7] | level |
| MOSEI, FactorCL | disgust | 100 % | 54E | P, four heads | -0.5 [-1.6, +0.7] | level |
| MOSEI, FactorCL | disgust | 100 % | 54E | P | -0.4 [-1.5, +0.7] | level |
| MOSEI, FactorCL | disgust | 100 % | 54E | SimCLR | -0.8 [-1.8, +0.2] | level |
| MOSEI, FactorCL | disgust | 100 % | 54E | FactorCL | +1.0 [-0.1, +2.2] | level |
| MOSEI, FactorCL | disgust | 100 % | 54E | CLIP-style | +7.7 [+6.0, +9.2] | better |
| MOSEI, FactorCL | disgust | 100 % | 54E | GMC | -0.3 [-1.6, +1.0] | level |
| MOSEI, FactorCL | disgust | 100 % | 54Em5 | P, four heads | -1.1 [-2.2, +0.1] | level |
| MOSEI, FactorCL | disgust | 100 % | 54Em5 | P | -1.0 [-2.0, -0.1] | worse |
| MOSEI, FactorCL | disgust | 100 % | 54Em5 | SimCLR | -1.5 [-2.6, -0.4] | worse |
| MOSEI, FactorCL | disgust | 100 % | 54Em5 | FactorCL | +0.3 [-0.6, +1.3] | level |
| MOSEI, FactorCL | disgust | 100 % | 54Em5 | CLIP-style | +7.0 [+5.5, +8.4] | better |
| MOSEI, FactorCL | disgust | 100 % | 54Em5 | GMC | -0.9 [-2.2, +0.2] | level |
| MOSEI, FactorCL | fear | 100 % | A1 | P, four heads | +1.3 [-0.3, +2.7] | level |
| MOSEI, FactorCL | fear | 100 % | A1 | P | +1.4 [-0.5, +3.3] | level |
| MOSEI, FactorCL | fear | 100 % | A1 | SimCLR | +1.3 [-0.5, +3.0] | level |
| MOSEI, FactorCL | fear | 100 % | A1 | FactorCL | -0.7 [-2.3, +1.0] | level |
| MOSEI, FactorCL | fear | 100 % | A1 | CLIP-style | +0.5 [-1.7, +2.8] | level |
| MOSEI, FactorCL | fear | 100 % | A1 | GMC | +1.3 [-0.2, +2.8] | level |
| MOSEI, FactorCL | fear | 100 % | A1m5 | P, four heads | +1.0 [-0.7, +2.4] | level |
| MOSEI, FactorCL | fear | 100 % | A1m5 | P | +1.1 [-0.8, +2.9] | level |
| MOSEI, FactorCL | fear | 100 % | A1m5 | SimCLR | +1.0 [-1.0, +2.8] | level |
| MOSEI, FactorCL | fear | 100 % | A1m5 | FactorCL | -1.0 [-2.6, +0.5] | level |
| MOSEI, FactorCL | fear | 100 % | A1m5 | CLIP-style | +0.2 [-1.8, +2.3] | level |
| MOSEI, FactorCL | fear | 100 % | A1m5 | GMC | +1.0 [-0.6, +2.6] | level |
| MOSEI, FactorCL | fear | 100 % | 54E | P, four heads | +0.9 [-0.4, +2.2] | level |
| MOSEI, FactorCL | fear | 100 % | 54E | P | +1.0 [-0.4, +2.5] | level |
| MOSEI, FactorCL | fear | 100 % | 54E | SimCLR | +0.9 [-0.8, +2.6] | level |
| MOSEI, FactorCL | fear | 100 % | 54E | FactorCL | -1.0 [-2.6, +0.6] | level |
| MOSEI, FactorCL | fear | 100 % | 54E | CLIP-style | +0.2 [-1.7, +2.2] | level |
| MOSEI, FactorCL | fear | 100 % | 54E | GMC | +0.9 [-0.5, +2.5] | level |
| MOSEI, FactorCL | fear | 100 % | 54Em5 | P, four heads | +1.5 [-0.0, +3.0] | level |
| MOSEI, FactorCL | fear | 100 % | 54Em5 | P | +1.6 [-0.0, +3.2] | level |
| MOSEI, FactorCL | fear | 100 % | 54Em5 | SimCLR | +1.5 [-0.2, +3.2] | level |
| MOSEI, FactorCL | fear | 100 % | 54Em5 | FactorCL | -0.5 [-1.8, +1.0] | level |
| MOSEI, FactorCL | fear | 100 % | 54Em5 | CLIP-style | +0.8 [-1.1, +2.9] | level |
| MOSEI, FactorCL | fear | 100 % | 54Em5 | GMC | +1.5 [+0.2, +3.0] | better |
| MOSEI, FactorCL | sentiment | 5-10 % | A1 | P, four heads | -0.6 [-1.2, -0.1] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | A1 | P | -2.3 [-3.0, -1.6] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | A1 | SimCLR | -1.5 [-2.3, -0.7] | level |
| MOSEI, FactorCL | sentiment | 5-10 % | A1 | FactorCL | -0.1 [-1.1, +0.9] | level |
| MOSEI, FactorCL | sentiment | 5-10 % | A1 | CLIP-style | +6.9 [+5.7, +7.9] | better |
| MOSEI, FactorCL | sentiment | 5-10 % | A1 | GMC | -1.8 [-2.5, -1.0] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | A1m5 | P, four heads | -1.3 [-2.0, -0.7] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | A1m5 | P | -3.1 [-3.8, -2.3] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | A1m5 | SimCLR | -2.2 [-3.1, -1.4] | level |
| MOSEI, FactorCL | sentiment | 5-10 % | A1m5 | FactorCL | -0.8 [-1.8, +0.2] | level |
| MOSEI, FactorCL | sentiment | 5-10 % | A1m5 | CLIP-style | +6.1 [+4.9, +7.3] | better |
| MOSEI, FactorCL | sentiment | 5-10 % | A1m5 | GMC | -2.5 [-3.3, -1.6] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | 54E | P, four heads | -1.2 [-1.9, -0.4] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | 54E | P | -2.9 [-3.7, -2.1] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | 54E | SimCLR | -2.0 [-2.9, -1.2] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | 54E | FactorCL | -0.7 [-1.4, +0.0] | level |
| MOSEI, FactorCL | sentiment | 5-10 % | 54E | CLIP-style | +6.3 [+5.2, +7.6] | better |
| MOSEI, FactorCL | sentiment | 5-10 % | 54E | GMC | -2.3 [-3.3, -1.4] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | 54Em5 | P, four heads | -1.4 [-2.2, -0.6] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | 54Em5 | P | -3.1 [-3.9, -2.3] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | 54Em5 | SimCLR | -2.3 [-3.2, -1.3] | worse |
| MOSEI, FactorCL | sentiment | 5-10 % | 54Em5 | FactorCL | -0.9 [-1.6, -0.2] | level |
| MOSEI, FactorCL | sentiment | 5-10 % | 54Em5 | CLIP-style | +6.1 [+4.9, +7.2] | better |
| MOSEI, FactorCL | sentiment | 5-10 % | 54Em5 | GMC | -2.6 [-3.4, -1.7] | worse |
| MOSEI, FactorCL | happy | 5-10 % | A1 | P, four heads | +0.7 [+0.0, +1.3] | level |
| MOSEI, FactorCL | happy | 5-10 % | A1 | P | -1.7 [-2.5, -0.9] | worse |
| MOSEI, FactorCL | happy | 5-10 % | A1 | SimCLR | -1.2 [-2.1, -0.3] | level |
| MOSEI, FactorCL | happy | 5-10 % | A1 | FactorCL | +1.0 [-0.0, +2.0] | level |
| MOSEI, FactorCL | happy | 5-10 % | A1 | CLIP-style | +7.3 [+5.9, +8.6] | better |
| MOSEI, FactorCL | happy | 5-10 % | A1 | GMC | +0.3 [-0.6, +1.3] | level |
| MOSEI, FactorCL | happy | 5-10 % | A1m5 | P, four heads | +0.1 [-0.5, +0.7] | level |
| MOSEI, FactorCL | happy | 5-10 % | A1m5 | P | -2.3 [-3.1, -1.5] | worse |
| MOSEI, FactorCL | happy | 5-10 % | A1m5 | SimCLR | -1.8 [-2.8, -0.8] | level |
| MOSEI, FactorCL | happy | 5-10 % | A1m5 | FactorCL | +0.4 [-0.6, +1.4] | level |
| MOSEI, FactorCL | happy | 5-10 % | A1m5 | CLIP-style | +6.7 [+5.3, +8.0] | better |
| MOSEI, FactorCL | happy | 5-10 % | A1m5 | GMC | -0.3 [-1.2, +0.6] | level |
| MOSEI, FactorCL | happy | 5-10 % | 54E | P, four heads | -0.3 [-1.0, +0.5] | level |
| MOSEI, FactorCL | happy | 5-10 % | 54E | P | -2.6 [-3.5, -1.8] | worse |
| MOSEI, FactorCL | happy | 5-10 % | 54E | SimCLR | -2.1 [-3.0, -1.3] | worse |
| MOSEI, FactorCL | happy | 5-10 % | 54E | FactorCL | +0.0 [-0.9, +1.0] | level |
| MOSEI, FactorCL | happy | 5-10 % | 54E | CLIP-style | +6.4 [+5.0, +7.7] | better |
| MOSEI, FactorCL | happy | 5-10 % | 54E | GMC | -0.6 [-1.6, +0.4] | level |
| MOSEI, FactorCL | happy | 5-10 % | 54Em5 | P, four heads | -1.2 [-2.0, -0.3] | worse |
| MOSEI, FactorCL | happy | 5-10 % | 54Em5 | P | -3.5 [-4.4, -2.6] | worse |
| MOSEI, FactorCL | happy | 5-10 % | 54Em5 | SimCLR | -3.0 [-4.0, -2.0] | worse |
| MOSEI, FactorCL | happy | 5-10 % | 54Em5 | FactorCL | -0.8 [-1.8, +0.1] | level |
| MOSEI, FactorCL | happy | 5-10 % | 54Em5 | CLIP-style | +5.5 [+4.1, +6.8] | better |
| MOSEI, FactorCL | happy | 5-10 % | 54Em5 | GMC | -1.5 [-2.5, -0.6] | worse |
| MOSEI, FactorCL | sad | 5-10 % | A1 | P, four heads | +0.4 [-0.2, +1.0] | level |
| MOSEI, FactorCL | sad | 5-10 % | A1 | P | -2.3 [-3.1, -1.4] | worse |
| MOSEI, FactorCL | sad | 5-10 % | A1 | SimCLR | -1.8 [-2.6, -0.9] | worse |
| MOSEI, FactorCL | sad | 5-10 % | A1 | FactorCL | -0.8 [-1.8, +0.3] | level |
| MOSEI, FactorCL | sad | 5-10 % | A1 | CLIP-style | +4.7 [+3.5, +5.8] | better |
| MOSEI, FactorCL | sad | 5-10 % | A1 | GMC | -0.8 [-1.8, +0.0] | level |
| MOSEI, FactorCL | sad | 5-10 % | A1m5 | P, four heads | -0.2 [-0.8, +0.4] | level |
| MOSEI, FactorCL | sad | 5-10 % | A1m5 | P | -2.8 [-3.7, -2.0] | worse |
| MOSEI, FactorCL | sad | 5-10 % | A1m5 | SimCLR | -2.3 [-3.2, -1.4] | worse |
| MOSEI, FactorCL | sad | 5-10 % | A1m5 | FactorCL | -1.3 [-2.4, -0.3] | worse |
| MOSEI, FactorCL | sad | 5-10 % | A1m5 | CLIP-style | +4.1 [+3.0, +5.1] | better |
| MOSEI, FactorCL | sad | 5-10 % | A1m5 | GMC | -1.4 [-2.3, -0.5] | worse |
| MOSEI, FactorCL | sad | 5-10 % | 54E | P, four heads | +0.1 [-0.6, +0.8] | level |
| MOSEI, FactorCL | sad | 5-10 % | 54E | P | -2.5 [-3.3, -1.7] | worse |
| MOSEI, FactorCL | sad | 5-10 % | 54E | SimCLR | -2.0 [-3.0, -1.1] | worse |
| MOSEI, FactorCL | sad | 5-10 % | 54E | FactorCL | -1.1 [-1.9, -0.1] | worse |
| MOSEI, FactorCL | sad | 5-10 % | 54E | CLIP-style | +4.4 [+3.2, +5.5] | better |
| MOSEI, FactorCL | sad | 5-10 % | 54E | GMC | -1.1 [-2.0, -0.2] | worse |
| MOSEI, FactorCL | sad | 5-10 % | 54Em5 | P, four heads | +0.6 [-0.1, +1.4] | level |
| MOSEI, FactorCL | sad | 5-10 % | 54Em5 | P | -2.0 [-2.8, -1.2] | worse |
| MOSEI, FactorCL | sad | 5-10 % | 54Em5 | SimCLR | -1.5 [-2.5, -0.5] | worse |
| MOSEI, FactorCL | sad | 5-10 % | 54Em5 | FactorCL | -0.5 [-1.4, +0.3] | level |
| MOSEI, FactorCL | sad | 5-10 % | 54Em5 | CLIP-style | +4.9 [+3.7, +6.0] | better |
| MOSEI, FactorCL | sad | 5-10 % | 54Em5 | GMC | -0.6 [-1.4, +0.3] | level |
| MOSEI, FactorCL | anger | 5-10 % | A1 | P, four heads | +0.6 [-0.1, +1.4] | level |
| MOSEI, FactorCL | anger | 5-10 % | A1 | P | -2.2 [-3.3, -1.2] | worse |
| MOSEI, FactorCL | anger | 5-10 % | A1 | SimCLR | -1.7 [-2.7, -0.7] | worse |
| MOSEI, FactorCL | anger | 5-10 % | A1 | FactorCL | -0.9 [-2.1, +0.2] | level |
| MOSEI, FactorCL | anger | 5-10 % | A1 | CLIP-style | +4.0 [+2.7, +5.3] | better |
| MOSEI, FactorCL | anger | 5-10 % | A1 | GMC | -1.4 [-2.6, -0.3] | level |
| MOSEI, FactorCL | anger | 5-10 % | A1m5 | P, four heads | -0.0 [-0.7, +0.7] | level |
| MOSEI, FactorCL | anger | 5-10 % | A1m5 | P | -2.9 [-4.0, -1.7] | worse |
| MOSEI, FactorCL | anger | 5-10 % | A1m5 | SimCLR | -2.4 [-3.5, -1.3] | worse |
| MOSEI, FactorCL | anger | 5-10 % | A1m5 | FactorCL | -1.6 [-2.9, -0.3] | worse |
| MOSEI, FactorCL | anger | 5-10 % | A1m5 | CLIP-style | +3.3 [+2.1, +4.5] | better |
| MOSEI, FactorCL | anger | 5-10 % | A1m5 | GMC | -2.1 [-3.3, -0.9] | worse |
| MOSEI, FactorCL | anger | 5-10 % | 54E | P, four heads | +1.1 [+0.1, +2.3] | better |
| MOSEI, FactorCL | anger | 5-10 % | 54E | P | -1.7 [-2.5, -0.8] | worse |
| MOSEI, FactorCL | anger | 5-10 % | 54E | SimCLR | -1.2 [-2.2, -0.0] | worse |
| MOSEI, FactorCL | anger | 5-10 % | 54E | FactorCL | -0.4 [-1.2, +0.5] | level |
| MOSEI, FactorCL | anger | 5-10 % | 54E | CLIP-style | +4.5 [+3.0, +6.0] | better |
| MOSEI, FactorCL | anger | 5-10 % | 54E | GMC | -0.9 [-1.9, +0.1] | level |
| MOSEI, FactorCL | anger | 5-10 % | 54Em5 | P, four heads | +1.4 [+0.3, +2.6] | better |
| MOSEI, FactorCL | anger | 5-10 % | 54Em5 | P | -1.5 [-2.5, -0.4] | worse |
| MOSEI, FactorCL | anger | 5-10 % | 54Em5 | SimCLR | -1.0 [-2.3, +0.5] | level |
| MOSEI, FactorCL | anger | 5-10 % | 54Em5 | FactorCL | -0.2 [-0.9, +0.7] | level |
| MOSEI, FactorCL | anger | 5-10 % | 54Em5 | CLIP-style | +4.7 [+3.3, +6.1] | better |
| MOSEI, FactorCL | anger | 5-10 % | 54Em5 | GMC | -0.7 [-1.9, +0.6] | level |
| MOSEI, FactorCL | surprise | 5-10 % | A1 | P, four heads | +0.6 [-0.2, +1.4] | level |
| MOSEI, FactorCL | surprise | 5-10 % | A1 | P | -1.9 [-3.1, -0.7] | worse |
| MOSEI, FactorCL | surprise | 5-10 % | A1 | SimCLR | -2.9 [-4.0, -1.9] | worse |
| MOSEI, FactorCL | surprise | 5-10 % | A1 | FactorCL | -1.3 [-2.5, -0.1] | worse |
| MOSEI, FactorCL | surprise | 5-10 % | A1 | CLIP-style | +3.7 [+2.6, +4.7] | better |
| MOSEI, FactorCL | surprise | 5-10 % | A1 | GMC | -0.0 [-1.0, +0.9] | level |
| MOSEI, FactorCL | surprise | 5-10 % | A1m5 | P, four heads | +0.5 [-0.3, +1.3] | level |
| MOSEI, FactorCL | surprise | 5-10 % | A1m5 | P | -1.9 [-3.1, -0.9] | worse |
| MOSEI, FactorCL | surprise | 5-10 % | A1m5 | SimCLR | -3.0 [-4.1, -2.0] | worse |
| MOSEI, FactorCL | surprise | 5-10 % | A1m5 | FactorCL | -1.4 [-2.6, -0.2] | worse |
| MOSEI, FactorCL | surprise | 5-10 % | A1m5 | CLIP-style | +3.6 [+2.5, +4.6] | better |
| MOSEI, FactorCL | surprise | 5-10 % | A1m5 | GMC | -0.1 [-1.2, +0.8] | level |
| MOSEI, FactorCL | surprise | 5-10 % | 54E | P, four heads | +0.5 [-0.4, +1.4] | level |
| MOSEI, FactorCL | surprise | 5-10 % | 54E | P | -2.0 [-3.1, -0.8] | worse |
| MOSEI, FactorCL | surprise | 5-10 % | 54E | SimCLR | -3.0 [-4.0, -2.0] | worse |
| MOSEI, FactorCL | surprise | 5-10 % | 54E | FactorCL | -1.4 [-2.5, -0.3] | worse |
| MOSEI, FactorCL | surprise | 5-10 % | 54E | CLIP-style | +3.6 [+2.5, +4.7] | better |
| MOSEI, FactorCL | surprise | 5-10 % | 54E | GMC | -0.1 [-1.2, +0.8] | level |
| MOSEI, FactorCL | surprise | 5-10 % | 54Em5 | P, four heads | +1.1 [+0.2, +1.9] | better |
| MOSEI, FactorCL | surprise | 5-10 % | 54Em5 | P | -1.4 [-2.4, -0.4] | worse |
| MOSEI, FactorCL | surprise | 5-10 % | 54Em5 | SimCLR | -2.4 [-3.4, -1.5] | worse |
| MOSEI, FactorCL | surprise | 5-10 % | 54Em5 | FactorCL | -0.8 [-1.9, +0.3] | level |
| MOSEI, FactorCL | surprise | 5-10 % | 54Em5 | CLIP-style | +4.2 [+3.1, +5.3] | better |
| MOSEI, FactorCL | surprise | 5-10 % | 54Em5 | GMC | +0.5 [-0.4, +1.2] | level |
| MOSEI, FactorCL | disgust | 5-10 % | A1 | P, four heads | +0.0 [-0.6, +0.6] | level |
| MOSEI, FactorCL | disgust | 5-10 % | A1 | P | -2.9 [-3.7, -2.1] | worse |
| MOSEI, FactorCL | disgust | 5-10 % | A1 | SimCLR | -2.3 [-3.1, -1.5] | worse |
| MOSEI, FactorCL | disgust | 5-10 % | A1 | FactorCL | -1.6 [-2.6, -0.5] | worse |
| MOSEI, FactorCL | disgust | 5-10 % | A1 | CLIP-style | +7.1 [+5.8, +8.3] | better |
| MOSEI, FactorCL | disgust | 5-10 % | A1 | GMC | -0.8 [-1.8, +0.2] | level |
| MOSEI, FactorCL | disgust | 5-10 % | A1m5 | P, four heads | -0.3 [-0.9, +0.3] | level |
| MOSEI, FactorCL | disgust | 5-10 % | A1m5 | P | -3.2 [-4.1, -2.3] | worse |
| MOSEI, FactorCL | disgust | 5-10 % | A1m5 | SimCLR | -2.6 [-3.5, -1.7] | worse |
| MOSEI, FactorCL | disgust | 5-10 % | A1m5 | FactorCL | -1.9 [-3.0, -0.8] | worse |
| MOSEI, FactorCL | disgust | 5-10 % | A1m5 | CLIP-style | +6.8 [+5.4, +8.0] | better |
| MOSEI, FactorCL | disgust | 5-10 % | A1m5 | GMC | -1.1 [-2.2, -0.1] | worse |
| MOSEI, FactorCL | disgust | 5-10 % | 54E | P, four heads | +1.3 [+0.3, +2.2] | better |
| MOSEI, FactorCL | disgust | 5-10 % | 54E | P | -1.6 [-2.4, -0.9] | worse |
| MOSEI, FactorCL | disgust | 5-10 % | 54E | SimCLR | -1.0 [-2.1, +0.0] | level |
| MOSEI, FactorCL | disgust | 5-10 % | 54E | FactorCL | -0.3 [-0.9, +0.3] | level |
| MOSEI, FactorCL | disgust | 5-10 % | 54E | CLIP-style | +8.4 [+6.7, +9.8] | better |
| MOSEI, FactorCL | disgust | 5-10 % | 54E | GMC | +0.5 [-0.6, +1.5] | level |
| MOSEI, FactorCL | disgust | 5-10 % | 54Em5 | P, four heads | +1.3 [+0.5, +2.1] | better |
| MOSEI, FactorCL | disgust | 5-10 % | 54Em5 | P | -1.6 [-2.4, -0.9] | worse |
| MOSEI, FactorCL | disgust | 5-10 % | 54Em5 | SimCLR | -1.0 [-1.9, -0.2] | level |
| MOSEI, FactorCL | disgust | 5-10 % | 54Em5 | FactorCL | -0.3 [-1.0, +0.5] | level |
| MOSEI, FactorCL | disgust | 5-10 % | 54Em5 | CLIP-style | +8.4 [+6.8, +9.7] | better |
| MOSEI, FactorCL | disgust | 5-10 % | 54Em5 | GMC | +0.5 [-0.5, +1.5] | level |
| MOSEI, FactorCL | fear | 5-10 % | A1 | P, four heads | -0.1 [-0.8, +0.6] | level |
| MOSEI, FactorCL | fear | 5-10 % | A1 | P | -1.4 [-2.4, -0.3] | worse |
| MOSEI, FactorCL | fear | 5-10 % | A1 | SimCLR | -1.9 [-3.1, -0.6] | worse |
| MOSEI, FactorCL | fear | 5-10 % | A1 | FactorCL | -6.5 [-8.1, -4.8] | worse |
| MOSEI, FactorCL | fear | 5-10 % | A1 | CLIP-style | -2.4 [-3.6, -1.2] | worse |
| MOSEI, FactorCL | fear | 5-10 % | A1 | GMC | -0.9 [-1.9, +0.2] | level |
| MOSEI, FactorCL | fear | 5-10 % | A1m5 | P, four heads | +0.2 [-0.6, +1.0] | level |
| MOSEI, FactorCL | fear | 5-10 % | A1m5 | P | -1.0 [-2.1, -0.0] | worse |
| MOSEI, FactorCL | fear | 5-10 % | A1m5 | SimCLR | -1.5 [-2.7, -0.3] | worse |
| MOSEI, FactorCL | fear | 5-10 % | A1m5 | FactorCL | -6.1 [-7.8, -4.5] | worse |
| MOSEI, FactorCL | fear | 5-10 % | A1m5 | CLIP-style | -2.0 [-3.2, -0.8] | worse |
| MOSEI, FactorCL | fear | 5-10 % | A1m5 | GMC | -0.5 [-1.5, +0.6] | level |
| MOSEI, FactorCL | fear | 5-10 % | 54E | P, four heads | +3.5 [+2.3, +4.6] | better |
| MOSEI, FactorCL | fear | 5-10 % | 54E | P | +2.2 [+1.1, +3.3] | better |
| MOSEI, FactorCL | fear | 5-10 % | 54E | SimCLR | +1.8 [+0.7, +2.9] | better |
| MOSEI, FactorCL | fear | 5-10 % | 54E | FactorCL | -2.8 [-4.1, -1.6] | worse |
| MOSEI, FactorCL | fear | 5-10 % | 54E | CLIP-style | +1.2 [+0.2, +2.2] | better |
| MOSEI, FactorCL | fear | 5-10 % | 54E | GMC | +2.8 [+1.7, +3.8] | better |
| MOSEI, FactorCL | fear | 5-10 % | 54Em5 | P, four heads | +3.7 [+2.5, +4.9] | better |
| MOSEI, FactorCL | fear | 5-10 % | 54Em5 | P | +2.5 [+1.4, +3.7] | better |
| MOSEI, FactorCL | fear | 5-10 % | 54Em5 | SimCLR | +2.0 [+0.9, +3.2] | better |
| MOSEI, FactorCL | fear | 5-10 % | 54Em5 | FactorCL | -2.6 [-3.8, -1.6] | worse |
| MOSEI, FactorCL | fear | 5-10 % | 54Em5 | CLIP-style | +1.4 [+0.4, +2.5] | better |
| MOSEI, FactorCL | fear | 5-10 % | 54Em5 | GMC | +3.0 [+1.9, +4.1] | better |
| MOSEI, CoMM | sentiment | 100 % | A1 | P, four heads | +1.8 [+0.8, +2.8] | better |
| MOSEI, CoMM | sentiment | 100 % | A1 | P | +0.2 [-0.7, +1.0] | level |
| MOSEI, CoMM | sentiment | 100 % | A1 | SimCLR | +0.0 [-0.8, +0.8] | level |
| MOSEI, CoMM | sentiment | 100 % | A1 | CoMM | +0.8 [-0.2, +1.9] | level |
| MOSEI, CoMM | sentiment | 100 % | A1 | CLIP-style | +10.7 [+9.1, +12.2] | better |
| MOSEI, CoMM | sentiment | 100 % | A1 | GMC | +5.1 [+3.8, +6.3] | better |
| MOSEI, CoMM | sentiment | 100 % | A1m5 | P, four heads | +1.8 [+0.8, +2.7] | better |
| MOSEI, CoMM | sentiment | 100 % | A1m5 | P | +0.1 [-0.8, +0.9] | level |
| MOSEI, CoMM | sentiment | 100 % | A1m5 | SimCLR | -0.0 [-0.8, +0.7] | level |
| MOSEI, CoMM | sentiment | 100 % | A1m5 | CoMM | +0.8 [-0.3, +1.8] | level |
| MOSEI, CoMM | sentiment | 100 % | A1m5 | CLIP-style | +10.7 [+9.1, +12.1] | better |
| MOSEI, CoMM | sentiment | 100 % | A1m5 | GMC | +5.1 [+3.8, +6.3] | better |
| MOSEI, CoMM | sentiment | 100 % | 54E | P, four heads | +2.0 [+1.1, +3.0] | better |
| MOSEI, CoMM | sentiment | 100 % | 54E | P | +0.4 [-0.5, +1.3] | level |
| MOSEI, CoMM | sentiment | 100 % | 54E | SimCLR | +0.2 [-0.5, +0.9] | level |
| MOSEI, CoMM | sentiment | 100 % | 54E | CoMM | +1.0 [-0.0, +2.1] | level |
| MOSEI, CoMM | sentiment | 100 % | 54E | CLIP-style | +10.9 [+9.4, +12.4] | better |
| MOSEI, CoMM | sentiment | 100 % | 54E | GMC | +5.3 [+4.1, +6.5] | better |
| MOSEI, CoMM | sentiment | 100 % | 54Em5 | P, four heads | +1.5 [+0.4, +2.5] | better |
| MOSEI, CoMM | sentiment | 100 % | 54Em5 | P | -0.1 [-1.0, +0.7] | level |
| MOSEI, CoMM | sentiment | 100 % | 54Em5 | SimCLR | -0.3 [-1.0, +0.4] | level |
| MOSEI, CoMM | sentiment | 100 % | 54Em5 | CoMM | +0.5 [-0.5, +1.5] | level |
| MOSEI, CoMM | sentiment | 100 % | 54Em5 | CLIP-style | +10.4 [+8.8, +11.8] | better |
| MOSEI, CoMM | sentiment | 100 % | 54Em5 | GMC | +4.8 [+3.5, +6.0] | better |
| MOSEI, CoMM | happy | 100 % | A1 | P, four heads | +1.1 [+0.2, +2.1] | better |
| MOSEI, CoMM | happy | 100 % | A1 | P | +0.1 [-0.9, +1.0] | level |
| MOSEI, CoMM | happy | 100 % | A1 | SimCLR | +1.5 [+0.6, +2.4] | better |
| MOSEI, CoMM | happy | 100 % | A1 | CoMM | +1.0 [-0.2, +2.0] | level |
| MOSEI, CoMM | happy | 100 % | A1 | CLIP-style | +11.9 [+9.8, +14.1] | better |
| MOSEI, CoMM | happy | 100 % | A1 | GMC | +3.9 [+2.4, +5.2] | better |
| MOSEI, CoMM | happy | 100 % | A1m5 | P, four heads | +1.6 [+0.5, +2.6] | better |
| MOSEI, CoMM | happy | 100 % | A1m5 | P | +0.5 [-0.5, +1.6] | level |
| MOSEI, CoMM | happy | 100 % | A1m5 | SimCLR | +2.0 [+0.9, +3.0] | better |
| MOSEI, CoMM | happy | 100 % | A1m5 | CoMM | +1.4 [+0.1, +2.7] | better |
| MOSEI, CoMM | happy | 100 % | A1m5 | CLIP-style | +12.4 [+10.3, +14.4] | better |
| MOSEI, CoMM | happy | 100 % | A1m5 | GMC | +4.3 [+2.8, +5.7] | better |
| MOSEI, CoMM | happy | 100 % | 54E | P, four heads | +0.8 [-0.4, +1.8] | level |
| MOSEI, CoMM | happy | 100 % | 54E | P | -0.3 [-1.4, +0.7] | level |
| MOSEI, CoMM | happy | 100 % | 54E | SimCLR | +1.1 [+0.2, +2.0] | better |
| MOSEI, CoMM | happy | 100 % | 54E | CoMM | +0.6 [-0.7, +1.8] | level |
| MOSEI, CoMM | happy | 100 % | 54E | CLIP-style | +11.6 [+9.5, +13.5] | better |
| MOSEI, CoMM | happy | 100 % | 54E | GMC | +3.5 [+2.1, +4.8] | better |
| MOSEI, CoMM | happy | 100 % | 54Em5 | P, four heads | +0.2 [-1.3, +1.5] | level |
| MOSEI, CoMM | happy | 100 % | 54Em5 | P | -0.9 [-2.3, +0.4] | level |
| MOSEI, CoMM | happy | 100 % | 54Em5 | SimCLR | +0.5 [-0.7, +1.7] | level |
| MOSEI, CoMM | happy | 100 % | 54Em5 | CoMM | +0.0 [-1.4, +1.4] | level |
| MOSEI, CoMM | happy | 100 % | 54Em5 | CLIP-style | +10.9 [+9.0, +12.7] | better |
| MOSEI, CoMM | happy | 100 % | 54Em5 | GMC | +2.9 [+1.3, +4.4] | level |
| MOSEI, CoMM | sad | 100 % | A1 | P, four heads | +0.3 [-0.7, +1.4] | level |
| MOSEI, CoMM | sad | 100 % | A1 | P | -0.0 [-1.3, +1.1] | level |
| MOSEI, CoMM | sad | 100 % | A1 | SimCLR | -0.3 [-1.7, +1.0] | level |
| MOSEI, CoMM | sad | 100 % | A1 | CoMM | +1.1 [-0.2, +2.4] | level |
| MOSEI, CoMM | sad | 100 % | A1 | CLIP-style | +7.1 [+5.3, +9.0] | better |
| MOSEI, CoMM | sad | 100 % | A1 | GMC | +2.9 [+1.1, +4.8] | better |
| MOSEI, CoMM | sad | 100 % | A1m5 | P, four heads | +0.7 [-0.6, +1.8] | level |
| MOSEI, CoMM | sad | 100 % | A1m5 | P | +0.3 [-1.0, +1.4] | level |
| MOSEI, CoMM | sad | 100 % | A1m5 | SimCLR | -0.0 [-1.4, +1.3] | level |
| MOSEI, CoMM | sad | 100 % | A1m5 | CoMM | +1.4 [-0.1, +2.8] | level |
| MOSEI, CoMM | sad | 100 % | A1m5 | CLIP-style | +7.4 [+5.6, +9.3] | better |
| MOSEI, CoMM | sad | 100 % | A1m5 | GMC | +3.2 [+1.6, +4.7] | better |
| MOSEI, CoMM | sad | 100 % | 54E | P, four heads | +0.9 [-0.3, +2.1] | level |
| MOSEI, CoMM | sad | 100 % | 54E | P | +0.5 [-0.7, +1.7] | level |
| MOSEI, CoMM | sad | 100 % | 54E | SimCLR | +0.2 [-0.9, +1.3] | level |
| MOSEI, CoMM | sad | 100 % | 54E | CoMM | +1.6 [+0.1, +3.1] | better |
| MOSEI, CoMM | sad | 100 % | 54E | CLIP-style | +7.6 [+5.7, +9.4] | better |
| MOSEI, CoMM | sad | 100 % | 54E | GMC | +3.4 [+1.8, +5.1] | better |
| MOSEI, CoMM | sad | 100 % | 54Em5 | P, four heads | -0.1 [-1.4, +1.4] | level |
| MOSEI, CoMM | sad | 100 % | 54Em5 | P | -0.4 [-1.8, +0.8] | level |
| MOSEI, CoMM | sad | 100 % | 54Em5 | SimCLR | -0.7 [-1.9, +0.4] | level |
| MOSEI, CoMM | sad | 100 % | 54Em5 | CoMM | +0.7 [-0.9, +2.1] | level |
| MOSEI, CoMM | sad | 100 % | 54Em5 | CLIP-style | +6.7 [+5.0, +8.3] | better |
| MOSEI, CoMM | sad | 100 % | 54Em5 | GMC | +2.5 [+0.8, +4.1] | level |
| MOSEI, CoMM | anger | 100 % | A1 | P, four heads | -0.2 [-1.6, +1.4] | level |
| MOSEI, CoMM | anger | 100 % | A1 | P | +0.2 [-1.5, +1.8] | level |
| MOSEI, CoMM | anger | 100 % | A1 | SimCLR | -0.2 [-1.6, +1.1] | level |
| MOSEI, CoMM | anger | 100 % | A1 | CoMM | +0.2 [-1.4, +1.8] | level |
| MOSEI, CoMM | anger | 100 % | A1 | CLIP-style | +7.5 [+5.1, +9.9] | better |
| MOSEI, CoMM | anger | 100 % | A1 | GMC | +3.5 [+1.0, +6.0] | better |
| MOSEI, CoMM | anger | 100 % | A1m5 | P, four heads | +0.5 [-1.1, +2.4] | level |
| MOSEI, CoMM | anger | 100 % | A1m5 | P | +0.9 [-1.1, +2.8] | level |
| MOSEI, CoMM | anger | 100 % | A1m5 | SimCLR | +0.5 [-1.1, +1.9] | level |
| MOSEI, CoMM | anger | 100 % | A1m5 | CoMM | +0.9 [-0.9, +2.6] | level |
| MOSEI, CoMM | anger | 100 % | A1m5 | CLIP-style | +8.2 [+5.8, +10.5] | better |
| MOSEI, CoMM | anger | 100 % | A1m5 | GMC | +4.2 [+1.8, +6.6] | better |
| MOSEI, CoMM | anger | 100 % | 54E | P, four heads | +0.1 [-1.7, +2.0] | level |
| MOSEI, CoMM | anger | 100 % | 54E | P | +0.5 [-1.4, +2.4] | level |
| MOSEI, CoMM | anger | 100 % | 54E | SimCLR | +0.1 [-1.3, +1.5] | level |
| MOSEI, CoMM | anger | 100 % | 54E | CoMM | +0.5 [-1.3, +2.3] | level |
| MOSEI, CoMM | anger | 100 % | 54E | CLIP-style | +7.8 [+5.5, +10.1] | better |
| MOSEI, CoMM | anger | 100 % | 54E | GMC | +3.8 [+1.6, +5.9] | better |
| MOSEI, CoMM | anger | 100 % | 54Em5 | P, four heads | -0.1 [-2.0, +1.9] | level |
| MOSEI, CoMM | anger | 100 % | 54Em5 | P | +0.2 [-1.7, +2.2] | level |
| MOSEI, CoMM | anger | 100 % | 54Em5 | SimCLR | -0.1 [-1.4, +1.2] | level |
| MOSEI, CoMM | anger | 100 % | 54Em5 | CoMM | +0.3 [-1.6, +2.3] | level |
| MOSEI, CoMM | anger | 100 % | 54Em5 | CLIP-style | +7.6 [+5.2, +9.9] | better |
| MOSEI, CoMM | anger | 100 % | 54Em5 | GMC | +3.6 [+1.3, +5.8] | better |
| MOSEI, CoMM | surprise | 100 % | A1 | P, four heads | -0.5 [-1.7, +0.6] | level |
| MOSEI, CoMM | surprise | 100 % | A1 | P | -1.9 [-3.3, -0.5] | worse |
| MOSEI, CoMM | surprise | 100 % | A1 | SimCLR | -0.9 [-2.5, +0.5] | level |
| MOSEI, CoMM | surprise | 100 % | A1 | CoMM | -1.3 [-2.9, +0.2] | level |
| MOSEI, CoMM | surprise | 100 % | A1 | CLIP-style | +5.2 [+2.9, +7.6] | better |
| MOSEI, CoMM | surprise | 100 % | A1 | GMC | +2.9 [+0.8, +4.9] | better |
| MOSEI, CoMM | surprise | 100 % | A1m5 | P, four heads | -1.6 [-3.0, -0.1] | level |
| MOSEI, CoMM | surprise | 100 % | A1m5 | P | -2.9 [-4.7, -1.3] | worse |
| MOSEI, CoMM | surprise | 100 % | A1m5 | SimCLR | -2.0 [-3.8, -0.3] | worse |
| MOSEI, CoMM | surprise | 100 % | A1m5 | CoMM | -2.3 [-4.0, -0.7] | worse |
| MOSEI, CoMM | surprise | 100 % | A1m5 | CLIP-style | +4.2 [+1.8, +6.6] | better |
| MOSEI, CoMM | surprise | 100 % | A1m5 | GMC | +1.8 [-0.3, +3.9] | level |
| MOSEI, CoMM | surprise | 100 % | 54E | P, four heads | -1.5 [-3.1, +0.0] | level |
| MOSEI, CoMM | surprise | 100 % | 54E | P | -2.9 [-4.4, -1.3] | worse |
| MOSEI, CoMM | surprise | 100 % | 54E | SimCLR | -1.9 [-3.4, -0.3] | worse |
| MOSEI, CoMM | surprise | 100 % | 54E | CoMM | -2.3 [-4.1, -0.6] | worse |
| MOSEI, CoMM | surprise | 100 % | 54E | CLIP-style | +4.3 [+1.9, +6.8] | better |
| MOSEI, CoMM | surprise | 100 % | 54E | GMC | +1.9 [-0.1, +3.7] | level |
| MOSEI, CoMM | surprise | 100 % | 54Em5 | P, four heads | -0.1 [-1.6, +1.3] | level |
| MOSEI, CoMM | surprise | 100 % | 54Em5 | P | -1.4 [-2.9, +0.1] | level |
| MOSEI, CoMM | surprise | 100 % | 54Em5 | SimCLR | -0.5 [-2.1, +0.9] | level |
| MOSEI, CoMM | surprise | 100 % | 54Em5 | CoMM | -0.8 [-2.5, +0.8] | level |
| MOSEI, CoMM | surprise | 100 % | 54Em5 | CLIP-style | +5.7 [+3.6, +8.0] | better |
| MOSEI, CoMM | surprise | 100 % | 54Em5 | GMC | +3.3 [+1.4, +5.3] | better |
| MOSEI, CoMM | disgust | 100 % | A1 | P, four heads | +0.4 [-1.0, +1.8] | level |
| MOSEI, CoMM | disgust | 100 % | A1 | P | +0.0 [-1.2, +1.4] | level |
| MOSEI, CoMM | disgust | 100 % | A1 | SimCLR | -0.3 [-1.5, +0.8] | level |
| MOSEI, CoMM | disgust | 100 % | A1 | CoMM | -0.5 [-1.7, +0.7] | level |
| MOSEI, CoMM | disgust | 100 % | A1 | CLIP-style | +8.5 [+6.7, +10.2] | better |
| MOSEI, CoMM | disgust | 100 % | A1 | GMC | +4.2 [+2.6, +5.7] | better |
| MOSEI, CoMM | disgust | 100 % | A1m5 | P, four heads | +0.8 [-0.5, +2.1] | level |
| MOSEI, CoMM | disgust | 100 % | A1m5 | P | +0.4 [-0.6, +1.5] | level |
| MOSEI, CoMM | disgust | 100 % | A1m5 | SimCLR | +0.1 [-1.2, +1.3] | level |
| MOSEI, CoMM | disgust | 100 % | A1m5 | CoMM | -0.1 [-1.2, +1.2] | level |
| MOSEI, CoMM | disgust | 100 % | A1m5 | CLIP-style | +8.9 [+7.1, +10.5] | better |
| MOSEI, CoMM | disgust | 100 % | A1m5 | GMC | +4.7 [+2.9, +6.3] | better |
| MOSEI, CoMM | disgust | 100 % | 54E | P, four heads | +0.6 [-1.2, +2.3] | level |
| MOSEI, CoMM | disgust | 100 % | 54E | P | +0.2 [-1.0, +1.5] | level |
| MOSEI, CoMM | disgust | 100 % | 54E | SimCLR | -0.1 [-1.2, +0.8] | level |
| MOSEI, CoMM | disgust | 100 % | 54E | CoMM | -0.3 [-1.4, +0.9] | level |
| MOSEI, CoMM | disgust | 100 % | 54E | CLIP-style | +8.7 [+6.9, +10.5] | better |
| MOSEI, CoMM | disgust | 100 % | 54E | GMC | +4.5 [+2.9, +6.0] | better |
| MOSEI, CoMM | disgust | 100 % | 54Em5 | P, four heads | -0.1 [-1.6, +1.4] | level |
| MOSEI, CoMM | disgust | 100 % | 54Em5 | P | -0.4 [-1.7, +1.0] | level |
| MOSEI, CoMM | disgust | 100 % | 54Em5 | SimCLR | -0.8 [-1.7, +0.2] | level |
| MOSEI, CoMM | disgust | 100 % | 54Em5 | CoMM | -0.9 [-2.1, +0.4] | level |
| MOSEI, CoMM | disgust | 100 % | 54Em5 | CLIP-style | +8.0 [+6.1, +9.8] | better |
| MOSEI, CoMM | disgust | 100 % | 54Em5 | GMC | +3.8 [+2.2, +5.3] | better |
| MOSEI, CoMM | fear | 100 % | A1 | P, four heads | +1.6 [+0.2, +3.0] | better |
| MOSEI, CoMM | fear | 100 % | A1 | P | +0.8 [-0.8, +2.4] | level |
| MOSEI, CoMM | fear | 100 % | A1 | SimCLR | +0.1 [-1.7, +1.9] | level |
| MOSEI, CoMM | fear | 100 % | A1 | CoMM | -1.0 [-2.7, +0.8] | level |
| MOSEI, CoMM | fear | 100 % | A1 | CLIP-style | +0.3 [-1.7, +2.3] | level |
| MOSEI, CoMM | fear | 100 % | A1 | GMC | +0.6 [-1.1, +2.3] | level |
| MOSEI, CoMM | fear | 100 % | A1m5 | P, four heads | +2.2 [+0.5, +4.0] | better |
| MOSEI, CoMM | fear | 100 % | A1m5 | P | +1.4 [-0.4, +3.5] | level |
| MOSEI, CoMM | fear | 100 % | A1m5 | SimCLR | +0.7 [-1.0, +2.5] | level |
| MOSEI, CoMM | fear | 100 % | A1m5 | CoMM | -0.3 [-1.9, +1.4] | level |
| MOSEI, CoMM | fear | 100 % | A1m5 | CLIP-style | +0.9 [-1.1, +3.0] | level |
| MOSEI, CoMM | fear | 100 % | A1m5 | GMC | +1.2 [-0.6, +3.0] | level |
| MOSEI, CoMM | fear | 100 % | 54E | P, four heads | +1.6 [-0.1, +3.5] | level |
| MOSEI, CoMM | fear | 100 % | 54E | P | +0.8 [-0.9, +2.8] | level |
| MOSEI, CoMM | fear | 100 % | 54E | SimCLR | +0.1 [-1.8, +2.0] | level |
| MOSEI, CoMM | fear | 100 % | 54E | CoMM | -0.9 [-2.5, +0.8] | level |
| MOSEI, CoMM | fear | 100 % | 54E | CLIP-style | +0.3 [-1.6, +2.3] | level |
| MOSEI, CoMM | fear | 100 % | 54E | GMC | +0.6 [-1.1, +2.3] | level |
| MOSEI, CoMM | fear | 100 % | 54Em5 | P, four heads | +2.1 [+0.3, +4.0] | better |
| MOSEI, CoMM | fear | 100 % | 54Em5 | P | +1.3 [-0.8, +3.3] | level |
| MOSEI, CoMM | fear | 100 % | 54Em5 | SimCLR | +0.6 [-1.4, +2.6] | level |
| MOSEI, CoMM | fear | 100 % | 54Em5 | CoMM | -0.4 [-2.3, +1.3] | level |
| MOSEI, CoMM | fear | 100 % | 54Em5 | CLIP-style | +0.8 [-0.9, +2.5] | level |
| MOSEI, CoMM | fear | 100 % | 54Em5 | GMC | +1.1 [-0.4, +2.6] | level |
| MOSEI, CoMM | sentiment | 5-10 % | A1 | P, four heads | +0.7 [+0.1, +1.3] | better |
| MOSEI, CoMM | sentiment | 5-10 % | A1 | P | -1.9 [-2.6, -1.3] | worse |
| MOSEI, CoMM | sentiment | 5-10 % | A1 | SimCLR | -2.2 [-2.9, -1.4] | worse |
| MOSEI, CoMM | sentiment | 5-10 % | A1 | CoMM | -1.4 [-2.2, -0.7] | worse |
| MOSEI, CoMM | sentiment | 5-10 % | A1 | CLIP-style | +10.9 [+9.6, +12.0] | better |
| MOSEI, CoMM | sentiment | 5-10 % | A1 | GMC | +3.5 [+2.4, +4.6] | better |
| MOSEI, CoMM | sentiment | 5-10 % | A1m5 | P, four heads | +1.3 [+0.5, +1.9] | better |
| MOSEI, CoMM | sentiment | 5-10 % | A1m5 | P | -1.4 [-2.0, -0.8] | worse |
| MOSEI, CoMM | sentiment | 5-10 % | A1m5 | SimCLR | -1.6 [-2.3, -1.0] | worse |
| MOSEI, CoMM | sentiment | 5-10 % | A1m5 | CoMM | -0.9 [-1.7, -0.1] | worse |
| MOSEI, CoMM | sentiment | 5-10 % | A1m5 | CLIP-style | +11.4 [+10.1, +12.7] | better |
| MOSEI, CoMM | sentiment | 5-10 % | A1m5 | GMC | +4.0 [+3.0, +5.1] | better |
| MOSEI, CoMM | sentiment | 5-10 % | 54E | P, four heads | +2.0 [+1.2, +2.7] | better |
| MOSEI, CoMM | sentiment | 5-10 % | 54E | P | -0.7 [-1.3, -0.0] | worse |
| MOSEI, CoMM | sentiment | 5-10 % | 54E | SimCLR | -0.9 [-1.5, -0.2] | worse |
| MOSEI, CoMM | sentiment | 5-10 % | 54E | CoMM | -0.2 [-1.0, +0.7] | level |
| MOSEI, CoMM | sentiment | 5-10 % | 54E | CLIP-style | +12.1 [+10.8, +13.3] | better |
| MOSEI, CoMM | sentiment | 5-10 % | 54E | GMC | +4.7 [+3.7, +5.7] | better |
| MOSEI, CoMM | sentiment | 5-10 % | 54Em5 | P, four heads | +1.1 [+0.3, +1.8] | better |
| MOSEI, CoMM | sentiment | 5-10 % | 54Em5 | P | -1.6 [-2.2, -1.0] | worse |
| MOSEI, CoMM | sentiment | 5-10 % | 54Em5 | SimCLR | -1.8 [-2.4, -1.2] | worse |
| MOSEI, CoMM | sentiment | 5-10 % | 54Em5 | CoMM | -1.1 [-1.9, -0.2] | worse |
| MOSEI, CoMM | sentiment | 5-10 % | 54Em5 | CLIP-style | +11.2 [+10.0, +12.4] | better |
| MOSEI, CoMM | sentiment | 5-10 % | 54Em5 | GMC | +3.8 [+2.8, +4.8] | better |
| MOSEI, CoMM | happy | 5-10 % | A1 | P, four heads | +1.5 [+0.8, +2.2] | better |
| MOSEI, CoMM | happy | 5-10 % | A1 | P | -1.6 [-2.4, -0.8] | worse |
| MOSEI, CoMM | happy | 5-10 % | A1 | SimCLR | -1.2 [-2.1, -0.4] | worse |
| MOSEI, CoMM | happy | 5-10 % | A1 | CoMM | -1.7 [-2.7, -0.7] | worse |
| MOSEI, CoMM | happy | 5-10 % | A1 | CLIP-style | +10.5 [+9.0, +12.1] | better |
| MOSEI, CoMM | happy | 5-10 % | A1 | GMC | +1.4 [+0.1, +2.6] | level |
| MOSEI, CoMM | happy | 5-10 % | A1m5 | P, four heads | +1.8 [+1.0, +2.6] | better |
| MOSEI, CoMM | happy | 5-10 % | A1m5 | P | -1.4 [-2.3, -0.4] | level |
| MOSEI, CoMM | happy | 5-10 % | A1m5 | SimCLR | -1.0 [-1.9, +0.0] | level |
| MOSEI, CoMM | happy | 5-10 % | A1m5 | CoMM | -1.4 [-2.6, -0.1] | worse |
| MOSEI, CoMM | happy | 5-10 % | A1m5 | CLIP-style | +10.8 [+9.1, +12.2] | better |
| MOSEI, CoMM | happy | 5-10 % | A1m5 | GMC | +1.6 [+0.4, +2.9] | level |
| MOSEI, CoMM | happy | 5-10 % | 54E | P, four heads | +1.4 [+0.7, +2.2] | better |
| MOSEI, CoMM | happy | 5-10 % | 54E | P | -1.7 [-2.6, -0.8] | worse |
| MOSEI, CoMM | happy | 5-10 % | 54E | SimCLR | -1.3 [-2.0, -0.5] | worse |
| MOSEI, CoMM | happy | 5-10 % | 54E | CoMM | -1.8 [-2.9, -0.5] | worse |
| MOSEI, CoMM | happy | 5-10 % | 54E | CLIP-style | +10.5 [+8.9, +11.9] | better |
| MOSEI, CoMM | happy | 5-10 % | 54E | GMC | +1.3 [+0.2, +2.4] | level |
| MOSEI, CoMM | happy | 5-10 % | 54Em5 | P, four heads | +0.6 [-0.3, +1.6] | level |
| MOSEI, CoMM | happy | 5-10 % | 54Em5 | P | -2.5 [-3.5, -1.5] | worse |
| MOSEI, CoMM | happy | 5-10 % | 54Em5 | SimCLR | -2.1 [-3.0, -1.1] | worse |
| MOSEI, CoMM | happy | 5-10 % | 54Em5 | CoMM | -2.5 [-3.8, -1.3] | worse |
| MOSEI, CoMM | happy | 5-10 % | 54Em5 | CLIP-style | +9.7 [+8.2, +11.0] | better |
| MOSEI, CoMM | happy | 5-10 % | 54Em5 | GMC | +0.5 [-0.8, +1.7] | level |
| MOSEI, CoMM | sad | 5-10 % | A1 | P, four heads | +0.4 [-0.3, +1.1] | level |
| MOSEI, CoMM | sad | 5-10 % | A1 | P | -2.4 [-3.4, -1.6] | worse |
| MOSEI, CoMM | sad | 5-10 % | A1 | SimCLR | -3.1 [-4.1, -2.1] | worse |
| MOSEI, CoMM | sad | 5-10 % | A1 | CoMM | -2.3 [-3.4, -1.3] | worse |
| MOSEI, CoMM | sad | 5-10 % | A1 | CLIP-style | +5.5 [+4.2, +6.7] | better |
| MOSEI, CoMM | sad | 5-10 % | A1 | GMC | +0.8 [-0.4, +1.8] | level |
| MOSEI, CoMM | sad | 5-10 % | A1m5 | P, four heads | +1.0 [+0.2, +1.8] | better |
| MOSEI, CoMM | sad | 5-10 % | A1m5 | P | -1.9 [-2.8, -1.0] | worse |
| MOSEI, CoMM | sad | 5-10 % | A1m5 | SimCLR | -2.6 [-3.5, -1.6] | worse |
| MOSEI, CoMM | sad | 5-10 % | A1m5 | CoMM | -1.8 [-2.9, -0.7] | worse |
| MOSEI, CoMM | sad | 5-10 % | A1m5 | CLIP-style | +6.0 [+4.6, +7.3] | better |
| MOSEI, CoMM | sad | 5-10 % | A1m5 | GMC | +1.3 [+0.3, +2.3] | better |
| MOSEI, CoMM | sad | 5-10 % | 54E | P, four heads | +1.3 [+0.4, +2.1] | better |
| MOSEI, CoMM | sad | 5-10 % | 54E | P | -1.6 [-2.4, -0.8] | worse |
| MOSEI, CoMM | sad | 5-10 % | 54E | SimCLR | -2.3 [-3.2, -1.4] | worse |
| MOSEI, CoMM | sad | 5-10 % | 54E | CoMM | -1.5 [-2.6, -0.4] | worse |
| MOSEI, CoMM | sad | 5-10 % | 54E | CLIP-style | +6.3 [+5.1, +7.4] | better |
| MOSEI, CoMM | sad | 5-10 % | 54E | GMC | +1.6 [+0.7, +2.6] | level |
| MOSEI, CoMM | sad | 5-10 % | 54Em5 | P, four heads | +0.6 [-0.2, +1.4] | level |
| MOSEI, CoMM | sad | 5-10 % | 54Em5 | P | -2.3 [-3.3, -1.4] | worse |
| MOSEI, CoMM | sad | 5-10 % | 54Em5 | SimCLR | -3.0 [-3.9, -1.9] | worse |
| MOSEI, CoMM | sad | 5-10 % | 54Em5 | CoMM | -2.2 [-3.4, -1.1] | worse |
| MOSEI, CoMM | sad | 5-10 % | 54Em5 | CLIP-style | +5.6 [+4.4, +6.9] | better |
| MOSEI, CoMM | sad | 5-10 % | 54Em5 | GMC | +0.9 [-0.3, +2.1] | level |
| MOSEI, CoMM | anger | 5-10 % | A1 | P, four heads | -0.1 [-0.9, +0.8] | level |
| MOSEI, CoMM | anger | 5-10 % | A1 | P | -2.0 [-3.0, -0.8] | worse |
| MOSEI, CoMM | anger | 5-10 % | A1 | SimCLR | -2.9 [-4.1, -1.7] | worse |
| MOSEI, CoMM | anger | 5-10 % | A1 | CoMM | -1.6 [-2.8, -0.2] | worse |
| MOSEI, CoMM | anger | 5-10 % | A1 | CLIP-style | +4.9 [+3.7, +6.2] | better |
| MOSEI, CoMM | anger | 5-10 % | A1 | GMC | +0.7 [-0.7, +2.2] | level |
| MOSEI, CoMM | anger | 5-10 % | A1m5 | P, four heads | +0.7 [-0.2, +1.6] | level |
| MOSEI, CoMM | anger | 5-10 % | A1m5 | P | -1.2 [-2.3, +0.0] | level |
| MOSEI, CoMM | anger | 5-10 % | A1m5 | SimCLR | -2.1 [-3.2, -1.0] | worse |
| MOSEI, CoMM | anger | 5-10 % | A1m5 | CoMM | -0.8 [-2.2, +0.7] | level |
| MOSEI, CoMM | anger | 5-10 % | A1m5 | CLIP-style | +5.7 [+4.5, +7.0] | better |
| MOSEI, CoMM | anger | 5-10 % | A1m5 | GMC | +1.5 [-0.0, +2.9] | level |
| MOSEI, CoMM | anger | 5-10 % | 54E | P, four heads | +0.3 [-0.6, +1.4] | level |
| MOSEI, CoMM | anger | 5-10 % | 54E | P | -1.5 [-2.6, -0.3] | worse |
| MOSEI, CoMM | anger | 5-10 % | 54E | SimCLR | -2.4 [-3.4, -1.5] | worse |
| MOSEI, CoMM | anger | 5-10 % | 54E | CoMM | -1.1 [-2.4, +0.4] | level |
| MOSEI, CoMM | anger | 5-10 % | 54E | CLIP-style | +5.4 [+4.0, +6.7] | better |
| MOSEI, CoMM | anger | 5-10 % | 54E | GMC | +1.2 [-0.2, +2.5] | level |
| MOSEI, CoMM | anger | 5-10 % | 54Em5 | P, four heads | +0.8 [-0.4, +2.2] | level |
| MOSEI, CoMM | anger | 5-10 % | 54Em5 | P | -1.0 [-2.1, +0.1] | level |
| MOSEI, CoMM | anger | 5-10 % | 54Em5 | SimCLR | -1.9 [-2.8, -1.0] | level |
| MOSEI, CoMM | anger | 5-10 % | 54Em5 | CoMM | -0.6 [-1.9, +0.7] | level |
| MOSEI, CoMM | anger | 5-10 % | 54Em5 | CLIP-style | +5.9 [+4.6, +7.2] | better |
| MOSEI, CoMM | anger | 5-10 % | 54Em5 | GMC | +1.7 [+0.2, +3.0] | better |
| MOSEI, CoMM | surprise | 5-10 % | A1 | P, four heads | +0.5 [-0.2, +1.2] | level |
| MOSEI, CoMM | surprise | 5-10 % | A1 | P | -1.6 [-2.5, -0.7] | worse |
| MOSEI, CoMM | surprise | 5-10 % | A1 | SimCLR | -1.9 [-3.0, -0.6] | worse |
| MOSEI, CoMM | surprise | 5-10 % | A1 | CoMM | -2.2 [-3.1, -1.2] | worse |
| MOSEI, CoMM | surprise | 5-10 % | A1 | CLIP-style | +4.9 [+3.6, +6.3] | better |
| MOSEI, CoMM | surprise | 5-10 % | A1 | GMC | +3.2 [+2.0, +4.4] | better |
| MOSEI, CoMM | surprise | 5-10 % | A1m5 | P, four heads | +0.1 [-0.6, +0.7] | level |
| MOSEI, CoMM | surprise | 5-10 % | A1m5 | P | -2.0 [-2.8, -1.2] | worse |
| MOSEI, CoMM | surprise | 5-10 % | A1m5 | SimCLR | -2.3 [-3.4, -1.2] | worse |
| MOSEI, CoMM | surprise | 5-10 % | A1m5 | CoMM | -2.6 [-3.6, -1.5] | worse |
| MOSEI, CoMM | surprise | 5-10 % | A1m5 | CLIP-style | +4.5 [+3.1, +5.9] | better |
| MOSEI, CoMM | surprise | 5-10 % | A1m5 | GMC | +2.8 [+1.7, +3.8] | better |
| MOSEI, CoMM | surprise | 5-10 % | 54E | P, four heads | +0.2 [-0.7, +0.9] | level |
| MOSEI, CoMM | surprise | 5-10 % | 54E | P | -1.9 [-2.8, -1.0] | worse |
| MOSEI, CoMM | surprise | 5-10 % | 54E | SimCLR | -2.2 [-3.3, -1.2] | worse |
| MOSEI, CoMM | surprise | 5-10 % | 54E | CoMM | -2.5 [-3.5, -1.7] | worse |
| MOSEI, CoMM | surprise | 5-10 % | 54E | CLIP-style | +4.6 [+3.2, +6.1] | better |
| MOSEI, CoMM | surprise | 5-10 % | 54E | GMC | +2.8 [+1.6, +4.1] | better |
| MOSEI, CoMM | surprise | 5-10 % | 54Em5 | P, four heads | +0.6 [-0.3, +1.5] | level |
| MOSEI, CoMM | surprise | 5-10 % | 54Em5 | P | -1.5 [-2.4, -0.6] | worse |
| MOSEI, CoMM | surprise | 5-10 % | 54Em5 | SimCLR | -1.7 [-2.9, -0.6] | level |
| MOSEI, CoMM | surprise | 5-10 % | 54Em5 | CoMM | -2.1 [-3.0, -1.1] | worse |
| MOSEI, CoMM | surprise | 5-10 % | 54Em5 | CLIP-style | +5.1 [+3.5, +6.6] | better |
| MOSEI, CoMM | surprise | 5-10 % | 54Em5 | GMC | +3.3 [+2.0, +4.6] | better |
| MOSEI, CoMM | disgust | 5-10 % | A1 | P, four heads | -0.4 [-1.2, +0.4] | level |
| MOSEI, CoMM | disgust | 5-10 % | A1 | P | -2.2 [-3.1, -1.2] | worse |
| MOSEI, CoMM | disgust | 5-10 % | A1 | SimCLR | -3.2 [-4.4, -2.1] | worse |
| MOSEI, CoMM | disgust | 5-10 % | A1 | CoMM | -3.2 [-4.3, -2.1] | worse |
| MOSEI, CoMM | disgust | 5-10 % | A1 | CLIP-style | +8.9 [+7.5, +10.2] | better |
| MOSEI, CoMM | disgust | 5-10 % | A1 | GMC | +1.3 [-0.3, +2.8] | level |
| MOSEI, CoMM | disgust | 5-10 % | A1m5 | P, four heads | +0.9 [+0.1, +1.9] | level |
| MOSEI, CoMM | disgust | 5-10 % | A1m5 | P | -0.8 [-1.8, +0.3] | level |
| MOSEI, CoMM | disgust | 5-10 % | A1m5 | SimCLR | -1.9 [-2.8, -1.0] | worse |
| MOSEI, CoMM | disgust | 5-10 % | A1m5 | CoMM | -1.8 [-3.0, -0.6] | worse |
| MOSEI, CoMM | disgust | 5-10 % | A1m5 | CLIP-style | +10.3 [+8.8, +11.5] | better |
| MOSEI, CoMM | disgust | 5-10 % | A1m5 | GMC | +2.7 [+1.7, +3.6] | better |
| MOSEI, CoMM | disgust | 5-10 % | 54E | P, four heads | +1.7 [+0.7, +2.7] | better |
| MOSEI, CoMM | disgust | 5-10 % | 54E | P | -0.1 [-1.1, +1.1] | level |
| MOSEI, CoMM | disgust | 5-10 % | 54E | SimCLR | -1.2 [-2.1, -0.3] | level |
| MOSEI, CoMM | disgust | 5-10 % | 54E | CoMM | -1.1 [-2.3, +0.1] | level |
| MOSEI, CoMM | disgust | 5-10 % | 54E | CLIP-style | +11.0 [+9.5, +12.3] | better |
| MOSEI, CoMM | disgust | 5-10 % | 54E | GMC | +3.4 [+2.3, +4.4] | better |
| MOSEI, CoMM | disgust | 5-10 % | 54Em5 | P, four heads | +1.3 [+0.2, +2.4] | better |
| MOSEI, CoMM | disgust | 5-10 % | 54Em5 | P | -0.4 [-1.5, +0.8] | level |
| MOSEI, CoMM | disgust | 5-10 % | 54Em5 | SimCLR | -1.5 [-2.3, -0.7] | worse |
| MOSEI, CoMM | disgust | 5-10 % | 54Em5 | CoMM | -1.5 [-2.7, -0.2] | worse |
| MOSEI, CoMM | disgust | 5-10 % | 54Em5 | CLIP-style | +10.6 [+9.1, +12.1] | better |
| MOSEI, CoMM | disgust | 5-10 % | 54Em5 | GMC | +3.0 [+2.0, +4.0] | better |
| MOSEI, CoMM | fear | 5-10 % | A1 | P, four heads | +0.4 [-0.6, +1.4] | level |
| MOSEI, CoMM | fear | 5-10 % | A1 | P | -1.3 [-2.4, -0.0] | worse |
| MOSEI, CoMM | fear | 5-10 % | A1 | SimCLR | -1.3 [-2.6, -0.1] | worse |
| MOSEI, CoMM | fear | 5-10 % | A1 | CoMM | -3.0 [-4.2, -1.9] | worse |
| MOSEI, CoMM | fear | 5-10 % | A1 | CLIP-style | -3.2 [-4.5, -1.8] | worse |
| MOSEI, CoMM | fear | 5-10 % | A1 | GMC | -2.7 [-4.1, -1.5] | worse |
| MOSEI, CoMM | fear | 5-10 % | A1m5 | P, four heads | +1.5 [+0.6, +2.6] | level |
| MOSEI, CoMM | fear | 5-10 % | A1m5 | P | -0.2 [-1.2, +1.1] | level |
| MOSEI, CoMM | fear | 5-10 % | A1m5 | SimCLR | -0.2 [-1.4, +1.1] | level |
| MOSEI, CoMM | fear | 5-10 % | A1m5 | CoMM | -1.9 [-3.1, -0.6] | worse |
| MOSEI, CoMM | fear | 5-10 % | A1m5 | CLIP-style | -2.0 [-3.3, -0.8] | worse |
| MOSEI, CoMM | fear | 5-10 % | A1m5 | GMC | -1.6 [-2.9, -0.4] | worse |
| MOSEI, CoMM | fear | 5-10 % | 54E | P, four heads | +2.8 [+1.5, +4.2] | better |
| MOSEI, CoMM | fear | 5-10 % | 54E | P | +1.2 [-0.0, +2.6] | level |
| MOSEI, CoMM | fear | 5-10 % | 54E | SimCLR | +1.2 [-0.2, +2.6] | level |
| MOSEI, CoMM | fear | 5-10 % | 54E | CoMM | -0.5 [-1.6, +0.5] | level |
| MOSEI, CoMM | fear | 5-10 % | 54E | CLIP-style | -0.7 [-1.9, +0.4] | level |
| MOSEI, CoMM | fear | 5-10 % | 54E | GMC | -0.2 [-1.2, +0.5] | level |
| MOSEI, CoMM | fear | 5-10 % | 54Em5 | P, four heads | +3.2 [+1.7, +4.8] | better |
| MOSEI, CoMM | fear | 5-10 % | 54Em5 | P | +1.6 [+0.2, +3.1] | better |
| MOSEI, CoMM | fear | 5-10 % | 54Em5 | SimCLR | +1.6 [+0.1, +3.1] | better |
| MOSEI, CoMM | fear | 5-10 % | 54Em5 | CoMM | -0.2 [-1.3, +1.1] | level |
| MOSEI, CoMM | fear | 5-10 % | 54Em5 | CLIP-style | -0.3 [-1.5, +0.9] | level |
| MOSEI, CoMM | fear | 5-10 % | 54Em5 | GMC | +0.1 [-0.9, +1.1] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1 | P, four heads | +0.2 [-0.6, +1.0] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1 | P | -0.4 [-1.1, +0.4] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1 | SimCLR | -1.4 [-2.3, -0.6] | worse |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1 | CoMM | +4.3 [+3.0, +5.8] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1 | FactorCL | +0.9 [+0.1, +1.8] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1 | CLIP-style | +2.7 [+1.7, +3.8] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1 | GMC | +3.0 [+1.9, +4.0] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1m5 | P, four heads | +0.0 [-0.7, +0.8] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1m5 | P | -0.5 [-1.4, +0.3] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1m5 | SimCLR | -1.6 [-2.6, -0.6] | worse |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1m5 | CoMM | +4.2 [+2.9, +5.5] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1m5 | FactorCL | +0.8 [-0.2, +1.6] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1m5 | CLIP-style | +2.6 [+1.5, +3.5] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | A1m5 | GMC | +2.8 [+1.6, +3.9] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54E | P, four heads | +0.2 [-0.5, +1.0] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54E | P | -0.3 [-1.1, +0.5] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54E | SimCLR | -1.3 [-2.2, -0.5] | worse |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54E | CoMM | +4.4 [+2.9, +6.0] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54E | FactorCL | +1.0 [+0.1, +1.9] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54E | CLIP-style | +2.8 [+1.6, +3.9] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54E | GMC | +3.0 [+2.0, +4.1] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54Em5 | P, four heads | -0.0 [-0.8, +0.8] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54Em5 | P | -0.6 [-1.4, +0.3] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54Em5 | SimCLR | -1.6 [-2.5, -0.7] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54Em5 | CoMM | +4.1 [+2.7, +5.6] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54Em5 | FactorCL | +0.7 [-0.3, +1.6] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54Em5 | CLIP-style | +2.5 [+1.4, +3.6] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 100 % | 54Em5 | GMC | +2.8 [+1.7, +3.9] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1 | P, four heads | +0.2 [-0.4, +0.8] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1 | P | +0.2 [-0.4, +0.8] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1 | SimCLR | -2.4 [-3.4, -1.3] | worse |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1 | CoMM | +2.2 [+1.0, +3.6] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1 | FactorCL | -0.1 [-1.0, +0.9] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1 | CLIP-style | +1.1 [+0.1, +2.3] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1 | GMC | +2.5 [+1.7, +3.4] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1m5 | P, four heads | -0.1 [-0.6, +0.4] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1m5 | P | -0.1 [-0.6, +0.4] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1m5 | SimCLR | -2.6 [-3.6, -1.7] | worse |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1m5 | CoMM | +2.0 [+0.9, +3.1] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1m5 | FactorCL | -0.3 [-1.2, +0.5] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1m5 | CLIP-style | +0.9 [-0.1, +1.8] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | A1m5 | GMC | +2.3 [+1.5, +3.2] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54E | P, four heads | +0.3 [-0.4, +1.0] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54E | P | +0.3 [-0.4, +1.0] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54E | SimCLR | -2.3 [-3.2, -1.1] | worse |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54E | CoMM | +2.4 [+1.2, +3.6] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54E | FactorCL | +0.0 [-0.9, +1.0] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54E | CLIP-style | +1.2 [+0.2, +2.4] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54E | GMC | +2.7 [+1.8, +3.5] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54Em5 | P, four heads | -0.1 [-0.7, +0.7] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54Em5 | P | -0.1 [-0.7, +0.7] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54Em5 | SimCLR | -2.6 [-3.7, -1.4] | worse |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54Em5 | CoMM | +2.0 [+0.7, +3.3] | better |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54Em5 | FactorCL | -0.3 [-1.4, +0.9] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54Em5 | CLIP-style | +0.9 [-0.3, +2.1] | level |
| MOSEI non-neutral, own | non-neutral sentiment | 5-10 % | 54Em5 | GMC | +2.3 [+1.5, +3.3] | better |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1 | P, four heads | -0.6 [-1.6, +0.2] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1 | P | -1.0 [-1.9, -0.2] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1 | SimCLR | -1.6 [-2.6, -0.6] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1 | FactorCL | +2.3 [+1.0, +3.6] | better |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1 | CLIP-style | +9.5 [+7.9, +11.1] | better |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1 | GMC | -0.7 [-1.7, +0.3] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1m5 | P, four heads | -0.6 [-1.7, +0.4] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1m5 | P | -1.0 [-1.9, -0.1] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1m5 | SimCLR | -1.6 [-2.6, -0.6] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1m5 | FactorCL | +2.3 [+1.1, +3.6] | better |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1m5 | CLIP-style | +9.5 [+7.8, +11.1] | better |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | A1m5 | GMC | -0.7 [-1.7, +0.3] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54E | P, four heads | -2.2 [-3.5, -1.2] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54E | P | -2.7 [-3.7, -1.8] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54E | SimCLR | -3.2 [-4.4, -2.1] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54E | FactorCL | +0.6 [-0.5, +1.8] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54E | CLIP-style | +7.9 [+6.2, +9.5] | better |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54E | GMC | -2.3 [-3.5, -1.2] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54Em5 | P, four heads | -2.1 [-3.4, -0.9] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54Em5 | P | -2.5 [-3.7, -1.5] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54Em5 | SimCLR | -3.1 [-4.2, -2.0] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54Em5 | FactorCL | +0.8 [-0.3, +2.0] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54Em5 | CLIP-style | +8.0 [+6.4, +9.6] | better |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 100 % | 54Em5 | GMC | -2.2 [-3.4, -1.0] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1 | P, four heads | -0.9 [-1.5, -0.2] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1 | P | -3.3 [-4.0, -2.6] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1 | SimCLR | -3.6 [-4.3, -2.8] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1 | FactorCL | -0.2 [-1.3, +0.9] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1 | CLIP-style | +8.9 [+7.4, +10.2] | better |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1 | GMC | -1.7 [-2.6, -0.9] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1m5 | P, four heads | -1.2 [-1.9, -0.7] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1m5 | P | -3.7 [-4.5, -3.0] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1m5 | SimCLR | -3.9 [-4.7, -3.1] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1m5 | FactorCL | -0.6 [-1.7, +0.5] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1m5 | CLIP-style | +8.5 [+7.1, +9.8] | better |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | A1m5 | GMC | -2.1 [-2.9, -1.3] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54E | P, four heads | -0.5 [-1.4, +0.4] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54E | P | -3.0 [-3.7, -2.2] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54E | SimCLR | -3.2 [-4.3, -2.2] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54E | FactorCL | +0.1 [-0.6, +0.9] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54E | CLIP-style | +9.2 [+7.6, +10.7] | better |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54E | GMC | -1.4 [-2.3, -0.4] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54Em5 | P, four heads | -0.4 [-1.3, +0.4] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54Em5 | P | -2.9 [-3.6, -2.3] | worse |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54Em5 | SimCLR | -3.1 [-4.0, -2.3] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54Em5 | FactorCL | +0.2 [-0.7, +1.1] | level |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54Em5 | CLIP-style | +9.3 [+7.8, +10.6] | better |
| MOSEI non-neutral, FactorCL | non-neutral sentiment | 5-10 % | 54Em5 | GMC | -1.3 [-2.2, -0.5] | worse |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1 | P, four heads | +1.4 [+0.4, +2.3] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1 | P | +0.1 [-0.7, +1.0] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1 | SimCLR | -0.1 [-1.0, +0.8] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1 | CoMM | +0.8 [-0.3, +1.9] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1 | CLIP-style | +14.4 [+12.5, +16.3] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1 | GMC | +8.5 [+6.8, +10.4] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1m5 | P, four heads | +1.1 [+0.2, +2.1] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1m5 | P | -0.1 [-0.9, +0.8] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1m5 | SimCLR | -0.3 [-1.4, +0.6] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1m5 | CoMM | +0.6 [-0.5, +1.7] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1m5 | CLIP-style | +14.1 [+12.3, +16.2] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | A1m5 | GMC | +8.3 [+6.6, +10.3] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54E | P, four heads | +1.4 [+0.4, +2.4] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54E | P | +0.1 [-0.7, +1.1] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54E | SimCLR | -0.1 [-0.9, +0.7] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54E | CoMM | +0.8 [-0.2, +1.9] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54E | CLIP-style | +14.4 [+12.6, +16.3] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54E | GMC | +8.6 [+7.0, +10.4] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54Em5 | P, four heads | +1.2 [+0.0, +2.3] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54Em5 | P | -0.0 [-0.9, +0.9] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54Em5 | SimCLR | -0.3 [-1.1, +0.5] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54Em5 | CoMM | +0.6 [-0.5, +1.7] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54Em5 | CLIP-style | +14.2 [+12.5, +16.0] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 100 % | 54Em5 | GMC | +8.4 [+6.7, +10.1] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1 | P, four heads | +0.3 [-0.4, +1.0] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1 | P | -1.7 [-2.4, -1.0] | worse |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1 | SimCLR | -2.0 [-2.8, -1.2] | worse |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1 | CoMM | -0.9 [-1.8, +0.0] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1 | CLIP-style | +14.5 [+13.1, +15.9] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1 | GMC | +6.3 [+5.0, +7.8] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1m5 | P, four heads | +0.7 [-0.1, +1.6] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1m5 | P | -1.2 [-1.8, -0.5] | worse |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1m5 | SimCLR | -1.5 [-2.4, -0.8] | worse |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1m5 | CoMM | -0.4 [-1.4, +0.7] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1m5 | CLIP-style | +15.0 [+13.6, +16.4] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | A1m5 | GMC | +6.8 [+5.5, +8.3] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54E | P, four heads | +0.6 [-0.3, +1.5] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54E | P | -1.3 [-2.1, -0.7] | worse |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54E | SimCLR | -1.7 [-2.4, -1.1] | worse |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54E | CoMM | -0.6 [-1.5, +0.4] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54E | CLIP-style | +14.8 [+13.4, +16.2] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54E | GMC | +6.7 [+5.5, +8.0] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54Em5 | P, four heads | -0.5 [-1.4, +0.4] | level |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54Em5 | P | -2.4 [-3.2, -1.7] | worse |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54Em5 | SimCLR | -2.8 [-3.5, -2.1] | worse |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54Em5 | CoMM | -1.7 [-2.6, -0.6] | worse |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54Em5 | CLIP-style | +13.7 [+12.3, +15.1] | better |
| MOSEI non-neutral, CoMM | non-neutral sentiment | 5-10 % | 54Em5 | GMC | +5.6 [+4.4, +6.9] | better |
| UR-FUNNY, own | humor | 100 % | A1 | P, four heads | +0.8 [-0.5, +2.1] | level |
| UR-FUNNY, own | humor | 100 % | A1 | P | +0.8 [-0.5, +2.1] | level |
| UR-FUNNY, own | humor | 100 % | A1 | SimCLR | +0.7 [-0.6, +2.1] | level |
| UR-FUNNY, own | humor | 100 % | A1 | CoMM | +1.0 [-0.6, +2.5] | level |
| UR-FUNNY, own | humor | 100 % | A1 | FactorCL | +1.0 [-0.8, +2.9] | level |
| UR-FUNNY, own | humor | 100 % | A1 | CLIP-style | +3.7 [+1.7, +5.8] | better |
| UR-FUNNY, own | humor | 100 % | A1 | GMC | +4.0 [+1.8, +6.3] | better |
| UR-FUNNY, own | humor | 100 % | A1m5 | P, four heads | +0.0 [-1.1, +1.2] | level |
| UR-FUNNY, own | humor | 100 % | A1m5 | P | +0.0 [-1.1, +1.2] | level |
| UR-FUNNY, own | humor | 100 % | A1m5 | SimCLR | -0.1 [-1.4, +1.1] | level |
| UR-FUNNY, own | humor | 100 % | A1m5 | CoMM | +0.2 [-1.4, +1.8] | level |
| UR-FUNNY, own | humor | 100 % | A1m5 | FactorCL | +0.3 [-1.6, +2.3] | level |
| UR-FUNNY, own | humor | 100 % | A1m5 | CLIP-style | +2.9 [+0.9, +4.8] | better |
| UR-FUNNY, own | humor | 100 % | A1m5 | GMC | +3.2 [+1.2, +5.4] | better |
| UR-FUNNY, own | humor | 100 % | 54E | P, four heads | +0.9 [-0.4, +2.2] | level |
| UR-FUNNY, own | humor | 100 % | 54E | P | +0.9 [-0.4, +2.2] | level |
| UR-FUNNY, own | humor | 100 % | 54E | SimCLR | +0.8 [-0.5, +2.1] | level |
| UR-FUNNY, own | humor | 100 % | 54E | CoMM | +1.0 [-0.5, +2.7] | level |
| UR-FUNNY, own | humor | 100 % | 54E | FactorCL | +1.1 [-0.5, +2.9] | level |
| UR-FUNNY, own | humor | 100 % | 54E | CLIP-style | +3.7 [+1.9, +5.6] | better |
| UR-FUNNY, own | humor | 100 % | 54E | GMC | +4.1 [+1.8, +6.2] | better |
| UR-FUNNY, own | humor | 100 % | 54Em5 | P, four heads | +0.4 [-0.8, +1.6] | level |
| UR-FUNNY, own | humor | 100 % | 54Em5 | P | +0.4 [-0.8, +1.6] | level |
| UR-FUNNY, own | humor | 100 % | 54Em5 | SimCLR | +0.2 [-1.0, +1.5] | level |
| UR-FUNNY, own | humor | 100 % | 54Em5 | CoMM | +0.5 [-1.1, +2.0] | level |
| UR-FUNNY, own | humor | 100 % | 54Em5 | FactorCL | +0.6 [-1.2, +2.5] | level |
| UR-FUNNY, own | humor | 100 % | 54Em5 | CLIP-style | +3.2 [+1.2, +5.2] | better |
| UR-FUNNY, own | humor | 100 % | 54Em5 | GMC | +3.6 [+1.4, +5.8] | better |
| UR-FUNNY, own | humor | 5-10 % | A1 | P, four heads | -0.0 [-0.6, +0.6] | level |
| UR-FUNNY, own | humor | 5-10 % | A1 | P | -0.4 [-1.0, +0.3] | level |
| UR-FUNNY, own | humor | 5-10 % | A1 | SimCLR | +0.0 [-0.6, +0.7] | level |
| UR-FUNNY, own | humor | 5-10 % | A1 | CoMM | -0.1 [-1.0, +0.8] | level |
| UR-FUNNY, own | humor | 5-10 % | A1 | FactorCL | -0.2 [-1.4, +0.9] | level |
| UR-FUNNY, own | humor | 5-10 % | A1 | CLIP-style | +2.3 [+0.9, +3.8] | better |
| UR-FUNNY, own | humor | 5-10 % | A1 | GMC | +3.9 [+2.4, +5.2] | better |
| UR-FUNNY, own | humor | 5-10 % | A1m5 | P, four heads | +0.1 [-0.4, +0.7] | level |
| UR-FUNNY, own | humor | 5-10 % | A1m5 | P | -0.2 [-0.8, +0.4] | level |
| UR-FUNNY, own | humor | 5-10 % | A1m5 | SimCLR | +0.2 [-0.4, +0.8] | level |
| UR-FUNNY, own | humor | 5-10 % | A1m5 | CoMM | +0.1 [-0.9, +1.0] | level |
| UR-FUNNY, own | humor | 5-10 % | A1m5 | FactorCL | -0.1 [-1.2, +1.1] | level |
| UR-FUNNY, own | humor | 5-10 % | A1m5 | CLIP-style | +2.5 [+1.0, +3.9] | better |
| UR-FUNNY, own | humor | 5-10 % | A1m5 | GMC | +4.0 [+2.6, +5.4] | better |
| UR-FUNNY, own | humor | 5-10 % | 54E | P, four heads | +0.3 [-0.3, +0.8] | level |
| UR-FUNNY, own | humor | 5-10 % | 54E | P | -0.1 [-0.7, +0.6] | level |
| UR-FUNNY, own | humor | 5-10 % | 54E | SimCLR | +0.3 [-0.4, +1.0] | level |
| UR-FUNNY, own | humor | 5-10 % | 54E | CoMM | +0.2 [-0.8, +1.2] | level |
| UR-FUNNY, own | humor | 5-10 % | 54E | FactorCL | +0.1 [-1.0, +1.2] | level |
| UR-FUNNY, own | humor | 5-10 % | 54E | CLIP-style | +2.6 [+1.2, +4.1] | better |
| UR-FUNNY, own | humor | 5-10 % | 54E | GMC | +4.1 [+2.7, +5.5] | better |
| UR-FUNNY, own | humor | 5-10 % | 54Em5 | P, four heads | +0.1 [-0.6, +0.7] | level |
| UR-FUNNY, own | humor | 5-10 % | 54Em5 | P | -0.3 [-0.9, +0.4] | level |
| UR-FUNNY, own | humor | 5-10 % | 54Em5 | SimCLR | +0.1 [-0.6, +0.8] | level |
| UR-FUNNY, own | humor | 5-10 % | 54Em5 | CoMM | -0.0 [-1.0, +0.9] | level |
| UR-FUNNY, own | humor | 5-10 % | 54Em5 | FactorCL | -0.1 [-1.3, +1.0] | level |
| UR-FUNNY, own | humor | 5-10 % | 54Em5 | CLIP-style | +2.4 [+1.0, +3.9] | better |
| UR-FUNNY, own | humor | 5-10 % | 54Em5 | GMC | +3.9 [+2.5, +5.3] | better |
| UR-FUNNY, FactorCL | humor | 100 % | A1 | P, four heads | -0.6 [-2.0, +0.8] | level |
| UR-FUNNY, FactorCL | humor | 100 % | A1 | P | +0.0 [-1.5, +1.4] | level |
| UR-FUNNY, FactorCL | humor | 100 % | A1 | SimCLR | -0.4 [-2.0, +1.2] | level |
| UR-FUNNY, FactorCL | humor | 100 % | A1 | FactorCL | -1.1 [-2.9, +0.7] | level |
| UR-FUNNY, FactorCL | humor | 100 % | A1 | CLIP-style | +4.4 [+2.1, +6.6] | better |
| UR-FUNNY, FactorCL | humor | 100 % | A1 | GMC | +1.0 [-1.0, +2.9] | level |
| UR-FUNNY, FactorCL | humor | 100 % | A1m5 | P, four heads | +0.0 [-1.6, +1.5] | level |
| UR-FUNNY, FactorCL | humor | 100 % | A1m5 | P | +0.6 [-1.0, +2.0] | level |
| UR-FUNNY, FactorCL | humor | 100 % | A1m5 | SimCLR | +0.2 [-1.6, +1.8] | level |
| UR-FUNNY, FactorCL | humor | 100 % | A1m5 | FactorCL | -0.5 [-2.4, +1.3] | level |
| UR-FUNNY, FactorCL | humor | 100 % | A1m5 | CLIP-style | +5.0 [+2.4, +7.2] | better |
| UR-FUNNY, FactorCL | humor | 100 % | A1m5 | GMC | +1.6 [-0.5, +3.6] | level |
| UR-FUNNY, FactorCL | humor | 100 % | 54E | P, four heads | -0.3 [-1.9, +1.3] | level |
| UR-FUNNY, FactorCL | humor | 100 % | 54E | P | +0.3 [-1.3, +1.8] | level |
| UR-FUNNY, FactorCL | humor | 100 % | 54E | SimCLR | -0.1 [-1.6, +1.5] | level |
| UR-FUNNY, FactorCL | humor | 100 % | 54E | FactorCL | -0.8 [-2.7, +1.2] | level |
| UR-FUNNY, FactorCL | humor | 100 % | 54E | CLIP-style | +4.7 [+2.4, +7.0] | better |
| UR-FUNNY, FactorCL | humor | 100 % | 54E | GMC | +1.3 [-0.9, +3.4] | level |
| UR-FUNNY, FactorCL | humor | 100 % | 54Em5 | P, four heads | -1.8 [-3.6, -0.1] | worse |
| UR-FUNNY, FactorCL | humor | 100 % | 54Em5 | P | -1.2 [-2.9, +0.5] | level |
| UR-FUNNY, FactorCL | humor | 100 % | 54Em5 | SimCLR | -1.6 [-3.2, -0.2] | worse |
| UR-FUNNY, FactorCL | humor | 100 % | 54Em5 | FactorCL | -2.3 [-4.3, -0.3] | worse |
| UR-FUNNY, FactorCL | humor | 100 % | 54Em5 | CLIP-style | +3.2 [+0.7, +5.4] | better |
| UR-FUNNY, FactorCL | humor | 100 % | 54Em5 | GMC | -0.2 [-2.5, +1.9] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1 | P, four heads | +0.4 [-0.4, +1.2] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1 | P | -0.7 [-1.6, +0.4] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1 | SimCLR | -1.6 [-2.6, -0.4] | worse |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1 | FactorCL | -1.5 [-2.7, -0.3] | worse |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1 | CLIP-style | +2.6 [+1.2, +4.0] | better |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1 | GMC | +1.2 [-0.1, +2.4] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1m5 | P, four heads | +0.1 [-0.7, +0.9] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1m5 | P | -0.9 [-1.9, +0.2] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1m5 | SimCLR | -1.8 [-2.8, -0.7] | worse |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1m5 | FactorCL | -1.7 [-3.0, -0.4] | worse |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1m5 | CLIP-style | +2.4 [+0.8, +3.9] | better |
| UR-FUNNY, FactorCL | humor | 5-10 % | A1m5 | GMC | +0.9 [-0.4, +2.3] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54E | P, four heads | +1.4 [+0.2, +2.6] | better |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54E | P | +0.4 [-0.7, +1.4] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54E | SimCLR | -0.5 [-1.6, +0.6] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54E | FactorCL | -0.4 [-1.7, +0.8] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54E | CLIP-style | +3.7 [+2.1, +5.2] | better |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54E | GMC | +2.2 [+0.8, +3.6] | better |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54Em5 | P, four heads | +1.4 [+0.1, +2.5] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54Em5 | P | +0.4 [-0.7, +1.4] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54Em5 | SimCLR | -0.6 [-1.7, +0.5] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54Em5 | FactorCL | -0.4 [-1.6, +0.8] | level |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54Em5 | CLIP-style | +3.6 [+2.1, +5.1] | better |
| UR-FUNNY, FactorCL | humor | 5-10 % | 54Em5 | GMC | +2.2 [+0.8, +3.5] | better |
| UR-FUNNY, CoMM | humor | 100 % | A1 | P, four heads | +0.8 [-0.5, +2.3] | level |
| UR-FUNNY, CoMM | humor | 100 % | A1 | P | +0.5 [-0.8, +1.9] | level |
| UR-FUNNY, CoMM | humor | 100 % | A1 | SimCLR | +0.5 [-1.0, +2.1] | level |
| UR-FUNNY, CoMM | humor | 100 % | A1 | CoMM | -0.6 [-2.3, +1.0] | level |
| UR-FUNNY, CoMM | humor | 100 % | A1 | CLIP-style | +3.5 [+1.4, +5.7] | better |
| UR-FUNNY, CoMM | humor | 100 % | A1 | GMC | +4.6 [+2.6, +6.8] | better |
| UR-FUNNY, CoMM | humor | 100 % | A1m5 | P, four heads | -0.2 [-1.6, +1.1] | level |
| UR-FUNNY, CoMM | humor | 100 % | A1m5 | P | -0.5 [-1.9, +0.8] | level |
| UR-FUNNY, CoMM | humor | 100 % | A1m5 | SimCLR | -0.5 [-2.1, +1.1] | level |
| UR-FUNNY, CoMM | humor | 100 % | A1m5 | CoMM | -1.7 [-3.4, +0.0] | level |
| UR-FUNNY, CoMM | humor | 100 % | A1m5 | CLIP-style | +2.5 [+0.1, +4.7] | better |
| UR-FUNNY, CoMM | humor | 100 % | A1m5 | GMC | +3.5 [+1.4, +5.9] | better |
| UR-FUNNY, CoMM | humor | 100 % | 54E | P, four heads | +0.5 [-1.1, +2.1] | level |
| UR-FUNNY, CoMM | humor | 100 % | 54E | P | +0.2 [-1.4, +1.8] | level |
| UR-FUNNY, CoMM | humor | 100 % | 54E | SimCLR | +0.2 [-1.3, +1.7] | level |
| UR-FUNNY, CoMM | humor | 100 % | 54E | CoMM | -1.0 [-2.7, +0.8] | level |
| UR-FUNNY, CoMM | humor | 100 % | 54E | CLIP-style | +3.2 [+0.8, +5.5] | better |
| UR-FUNNY, CoMM | humor | 100 % | 54E | GMC | +4.2 [+2.0, +6.5] | better |
| UR-FUNNY, CoMM | humor | 100 % | 54Em5 | P, four heads | +0.4 [-1.1, +1.8] | level |
| UR-FUNNY, CoMM | humor | 100 % | 54Em5 | P | +0.1 [-1.4, +1.6] | level |
| UR-FUNNY, CoMM | humor | 100 % | 54Em5 | SimCLR | +0.1 [-1.5, +1.7] | level |
| UR-FUNNY, CoMM | humor | 100 % | 54Em5 | CoMM | -1.1 [-3.0, +0.6] | level |
| UR-FUNNY, CoMM | humor | 100 % | 54Em5 | CLIP-style | +3.1 [+0.6, +5.5] | better |
| UR-FUNNY, CoMM | humor | 100 % | 54Em5 | GMC | +4.2 [+1.7, +6.4] | better |
| UR-FUNNY, CoMM | humor | 5-10 % | A1 | P, four heads | +0.3 [-0.5, +1.0] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | A1 | P | +0.0 [-0.9, +1.1] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | A1 | SimCLR | -0.1 [-1.3, +1.2] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | A1 | CoMM | -0.5 [-1.8, +0.7] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | A1 | CLIP-style | +3.2 [+1.6, +4.7] | better |
| UR-FUNNY, CoMM | humor | 5-10 % | A1 | GMC | +4.4 [+2.9, +5.9] | better |
| UR-FUNNY, CoMM | humor | 5-10 % | A1m5 | P, four heads | -0.1 [-0.9, +0.8] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | A1m5 | P | -0.3 [-1.3, +0.7] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | A1m5 | SimCLR | -0.4 [-1.6, +0.8] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | A1m5 | CoMM | -0.9 [-2.1, +0.3] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | A1m5 | CLIP-style | +2.9 [+1.0, +4.6] | better |
| UR-FUNNY, CoMM | humor | 5-10 % | A1m5 | GMC | +4.0 [+2.6, +5.5] | better |
| UR-FUNNY, CoMM | humor | 5-10 % | 54E | P, four heads | -0.8 [-1.8, +0.4] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | 54E | P | -1.0 [-2.2, +0.4] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | 54E | SimCLR | -1.1 [-2.1, -0.1] | worse |
| UR-FUNNY, CoMM | humor | 5-10 % | 54E | CoMM | -1.6 [-2.6, -0.6] | worse |
| UR-FUNNY, CoMM | humor | 5-10 % | 54E | CLIP-style | +2.2 [+0.4, +3.9] | better |
| UR-FUNNY, CoMM | humor | 5-10 % | 54E | GMC | +3.3 [+1.9, +5.0] | better |
| UR-FUNNY, CoMM | humor | 5-10 % | 54Em5 | P, four heads | -0.6 [-1.6, +0.3] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | 54Em5 | P | -0.9 [-1.9, +0.2] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | 54Em5 | SimCLR | -1.0 [-2.1, +0.2] | level |
| UR-FUNNY, CoMM | humor | 5-10 % | 54Em5 | CoMM | -1.4 [-2.7, -0.3] | worse |
| UR-FUNNY, CoMM | humor | 5-10 % | 54Em5 | CLIP-style | +2.3 [+0.6, +3.7] | better |
| UR-FUNNY, CoMM | humor | 5-10 % | 54Em5 | GMC | +3.4 [+2.1, +4.8] | better |
| MOSI, FactorCL | sentiment | 100 % | A1 | P, four heads | +2.1 [-1.0, +5.2] | level |
| MOSI, FactorCL | sentiment | 100 % | A1 | P | +0.7 [-2.2, +3.8] | level |
| MOSI, FactorCL | sentiment | 100 % | A1 | SimCLR | -1.7 [-4.4, +1.0] | level |
| MOSI, FactorCL | sentiment | 100 % | A1 | FactorCL | -8.9 [-12.2, -5.8] | worse |
| MOSI, FactorCL | sentiment | 100 % | A1 | CLIP-style | +1.9 [-2.8, +6.4] | level |
| MOSI, FactorCL | sentiment | 100 % | A1 | GMC | -3.6 [-6.5, -0.6] | level |
| MOSI, FactorCL | sentiment | 100 % | A1m5 | P, four heads | -1.5 [-4.6, +1.7] | level |
| MOSI, FactorCL | sentiment | 100 % | A1m5 | P | -2.9 [-5.6, -0.2] | worse |
| MOSI, FactorCL | sentiment | 100 % | A1m5 | SimCLR | -5.3 [-8.0, -2.5] | worse |
| MOSI, FactorCL | sentiment | 100 % | A1m5 | FactorCL | -12.5 [-16.0, -9.1] | worse |
| MOSI, FactorCL | sentiment | 100 % | A1m5 | CLIP-style | -1.7 [-6.8, +2.8] | level |
| MOSI, FactorCL | sentiment | 100 % | A1m5 | GMC | -7.2 [-10.6, -3.9] | worse |
| MOSI, FactorCL | sentiment | 100 % | 54E | P, four heads | +0.9 [-2.7, +4.2] | level |
| MOSI, FactorCL | sentiment | 100 % | 54E | P | -0.5 [-3.3, +2.1] | level |
| MOSI, FactorCL | sentiment | 100 % | 54E | SimCLR | -3.0 [-6.2, -0.2] | level |
| MOSI, FactorCL | sentiment | 100 % | 54E | FactorCL | -10.2 [-13.6, -7.0] | worse |
| MOSI, FactorCL | sentiment | 100 % | 54E | CLIP-style | +0.7 [-4.4, +5.4] | level |
| MOSI, FactorCL | sentiment | 100 % | 54E | GMC | -4.8 [-7.9, -1.4] | level |
| MOSI, FactorCL | sentiment | 100 % | 54Em5 | P, four heads | -0.9 [-3.9, +2.2] | level |
| MOSI, FactorCL | sentiment | 100 % | 54Em5 | P | -2.3 [-5.1, +0.5] | level |
| MOSI, FactorCL | sentiment | 100 % | 54Em5 | SimCLR | -4.8 [-7.3, -2.1] | worse |
| MOSI, FactorCL | sentiment | 100 % | 54Em5 | FactorCL | -12.0 [-15.5, -8.5] | worse |
| MOSI, FactorCL | sentiment | 100 % | 54Em5 | CLIP-style | -1.2 [-6.9, +4.2] | level |
| MOSI, FactorCL | sentiment | 100 % | 54Em5 | GMC | -6.7 [-10.2, -2.9] | worse |
| MOSI, FactorCL | sentiment | 5-10 % | A1 | P, four heads | +1.5 [+0.1, +2.9] | better |
| MOSI, FactorCL | sentiment | 5-10 % | A1 | P | +1.4 [+0.0, +2.8] | level |
| MOSI, FactorCL | sentiment | 5-10 % | A1 | SimCLR | +0.1 [-1.3, +1.5] | level |
| MOSI, FactorCL | sentiment | 5-10 % | A1 | FactorCL | -2.0 [-3.9, -0.2] | worse |
| MOSI, FactorCL | sentiment | 5-10 % | A1 | CLIP-style | +0.7 [-0.5, +2.0] | level |
| MOSI, FactorCL | sentiment | 5-10 % | A1 | GMC | -2.2 [-3.9, -0.3] | worse |
| MOSI, FactorCL | sentiment | 5-10 % | A1m5 | P, four heads | +1.0 [-0.3, +2.1] | level |
| MOSI, FactorCL | sentiment | 5-10 % | A1m5 | P | +0.9 [-0.2, +2.0] | level |
| MOSI, FactorCL | sentiment | 5-10 % | A1m5 | SimCLR | -0.4 [-1.8, +0.8] | level |
| MOSI, FactorCL | sentiment | 5-10 % | A1m5 | FactorCL | -2.5 [-4.5, -0.6] | worse |
| MOSI, FactorCL | sentiment | 5-10 % | A1m5 | CLIP-style | +0.1 [-0.9, +1.3] | level |
| MOSI, FactorCL | sentiment | 5-10 % | A1m5 | GMC | -2.7 [-4.2, -1.1] | worse |
| MOSI, FactorCL | sentiment | 5-10 % | 54E | P, four heads | +1.4 [-0.0, +2.8] | level |
| MOSI, FactorCL | sentiment | 5-10 % | 54E | P | +1.3 [-0.1, +2.7] | level |
| MOSI, FactorCL | sentiment | 5-10 % | 54E | SimCLR | +0.0 [-1.5, +1.6] | level |
| MOSI, FactorCL | sentiment | 5-10 % | 54E | FactorCL | -2.1 [-3.8, -0.4] | worse |
| MOSI, FactorCL | sentiment | 5-10 % | 54E | CLIP-style | +0.5 [-0.5, +1.6] | level |
| MOSI, FactorCL | sentiment | 5-10 % | 54E | GMC | -2.3 [-4.0, -0.6] | worse |
| MOSI, FactorCL | sentiment | 5-10 % | 54Em5 | P, four heads | +1.6 [+0.2, +3.1] | better |
| MOSI, FactorCL | sentiment | 5-10 % | 54Em5 | P | +1.5 [+0.3, +2.9] | level |
| MOSI, FactorCL | sentiment | 5-10 % | 54Em5 | SimCLR | +0.3 [-1.0, +1.5] | level |
| MOSI, FactorCL | sentiment | 5-10 % | 54Em5 | FactorCL | -1.9 [-3.4, -0.4] | worse |
| MOSI, FactorCL | sentiment | 5-10 % | 54Em5 | CLIP-style | +0.8 [-0.3, +1.8] | level |
| MOSI, FactorCL | sentiment | 5-10 % | 54Em5 | GMC | -2.0 [-3.6, -0.4] | worse |
| MOSI, CoMM | sentiment | 100 % | A1 | P, four heads | +4.2 [+0.7, +7.4] | better |
| MOSI, CoMM | sentiment | 100 % | A1 | P | +4.0 [+1.3, +6.4] | better |
| MOSI, CoMM | sentiment | 100 % | A1 | SimCLR | +1.3 [-1.8, +4.4] | level |
| MOSI, CoMM | sentiment | 100 % | A1 | CoMM | -2.7 [-6.4, +1.1] | level |
| MOSI, CoMM | sentiment | 100 % | A1 | CLIP-style | +9.6 [+4.0, +14.5] | better |
| MOSI, CoMM | sentiment | 100 % | A1 | GMC | +3.9 [+0.5, +7.4] | better |
| MOSI, CoMM | sentiment | 100 % | A1m5 | P, four heads | +2.1 [-0.9, +5.3] | level |
| MOSI, CoMM | sentiment | 100 % | A1m5 | P | +1.9 [-0.8, +5.0] | level |
| MOSI, CoMM | sentiment | 100 % | A1m5 | SimCLR | -0.8 [-3.6, +2.1] | level |
| MOSI, CoMM | sentiment | 100 % | A1m5 | CoMM | -4.8 [-7.6, -1.8] | worse |
| MOSI, CoMM | sentiment | 100 % | A1m5 | CLIP-style | +7.4 [+3.3, +11.7] | better |
| MOSI, CoMM | sentiment | 100 % | A1m5 | GMC | +1.8 [-2.3, +5.5] | level |
| MOSI, CoMM | sentiment | 100 % | 54E | P, four heads | +2.4 [-0.8, +5.3] | level |
| MOSI, CoMM | sentiment | 100 % | 54E | P | +2.2 [+0.1, +4.1] | level |
| MOSI, CoMM | sentiment | 100 % | 54E | SimCLR | -0.5 [-2.8, +1.9] | level |
| MOSI, CoMM | sentiment | 100 % | 54E | CoMM | -4.5 [-7.8, -1.3] | worse |
| MOSI, CoMM | sentiment | 100 % | 54E | CLIP-style | +7.8 [+2.5, +13.1] | better |
| MOSI, CoMM | sentiment | 100 % | 54E | GMC | +2.1 [-1.4, +5.6] | level |
| MOSI, CoMM | sentiment | 100 % | 54Em5 | P, four heads | +2.8 [-1.2, +6.4] | level |
| MOSI, CoMM | sentiment | 100 % | 54Em5 | P | +2.6 [-0.7, +5.8] | level |
| MOSI, CoMM | sentiment | 100 % | 54Em5 | SimCLR | -0.1 [-3.4, +2.9] | level |
| MOSI, CoMM | sentiment | 100 % | 54Em5 | CoMM | -4.1 [-7.4, -0.7] | worse |
| MOSI, CoMM | sentiment | 100 % | 54Em5 | CLIP-style | +8.2 [+2.4, +13.7] | better |
| MOSI, CoMM | sentiment | 100 % | 54Em5 | GMC | +2.5 [-1.1, +6.0] | level |
| MOSI, CoMM | sentiment | 5-10 % | A1 | P, four heads | +0.3 [-1.3, +1.9] | level |
| MOSI, CoMM | sentiment | 5-10 % | A1 | P | +2.2 [+1.2, +3.3] | better |
| MOSI, CoMM | sentiment | 5-10 % | A1 | SimCLR | +0.5 [-1.0, +1.9] | level |
| MOSI, CoMM | sentiment | 5-10 % | A1 | CoMM | -2.7 [-4.1, -1.2] | worse |
| MOSI, CoMM | sentiment | 5-10 % | A1 | CLIP-style | +2.4 [+0.9, +4.0] | better |
| MOSI, CoMM | sentiment | 5-10 % | A1 | GMC | +2.1 [+0.1, +4.0] | better |
| MOSI, CoMM | sentiment | 5-10 % | A1m5 | P, four heads | -0.8 [-2.3, +0.7] | level |
| MOSI, CoMM | sentiment | 5-10 % | A1m5 | P | +1.1 [-0.4, +2.7] | level |
| MOSI, CoMM | sentiment | 5-10 % | A1m5 | SimCLR | -0.7 [-2.3, +1.3] | level |
| MOSI, CoMM | sentiment | 5-10 % | A1m5 | CoMM | -3.8 [-5.7, -1.6] | worse |
| MOSI, CoMM | sentiment | 5-10 % | A1m5 | CLIP-style | +1.3 [-0.2, +2.9] | level |
| MOSI, CoMM | sentiment | 5-10 % | A1m5 | GMC | +1.0 [-1.2, +3.2] | level |
| MOSI, CoMM | sentiment | 5-10 % | 54E | P, four heads | +0.2 [-1.7, +1.9] | level |
| MOSI, CoMM | sentiment | 5-10 % | 54E | P | +2.1 [+0.7, +3.5] | better |
| MOSI, CoMM | sentiment | 5-10 % | 54E | SimCLR | +0.4 [-1.2, +1.9] | level |
| MOSI, CoMM | sentiment | 5-10 % | 54E | CoMM | -2.8 [-4.5, -1.1] | worse |
| MOSI, CoMM | sentiment | 5-10 % | 54E | CLIP-style | +2.3 [+0.6, +3.9] | better |
| MOSI, CoMM | sentiment | 5-10 % | 54E | GMC | +2.0 [-0.0, +4.0] | level |
| MOSI, CoMM | sentiment | 5-10 % | 54Em5 | P, four heads | -1.9 [-4.3, +0.4] | level |
| MOSI, CoMM | sentiment | 5-10 % | 54Em5 | P | +0.1 [-1.2, +1.5] | level |
| MOSI, CoMM | sentiment | 5-10 % | 54Em5 | SimCLR | -1.7 [-2.7, -0.7] | level |
| MOSI, CoMM | sentiment | 5-10 % | 54Em5 | CoMM | -4.9 [-6.5, -3.1] | worse |
| MOSI, CoMM | sentiment | 5-10 % | 54Em5 | CLIP-style | +0.3 [-1.2, +1.7] | level |
| MOSI, CoMM | sentiment | 5-10 % | 54Em5 | GMC | -0.1 [-1.6, +1.4] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1 | P, four heads | +2.3 [-2.2, +6.8] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1 | P | +0.9 [-3.2, +5.1] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1 | SimCLR | +0.8 [-4.4, +5.8] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1 | FactorCL | -4.5 [-9.9, +0.8] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1 | CLIP-style | -2.5 [-9.5, +4.0] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1 | GMC | -6.4 [-13.1, +0.0] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1m5 | P, four heads | -0.8 [-5.9, +4.0] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1m5 | P | -2.3 [-7.4, +2.8] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1m5 | SimCLR | -2.4 [-8.1, +3.0] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1m5 | FactorCL | -7.7 [-13.6, -2.3] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1m5 | CLIP-style | -5.6 [-12.8, +0.5] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | A1m5 | GMC | -9.6 [-16.6, -3.4] | worse |
| MUsTARD, FactorCL | sarcasm | 100 % | 54E | P, four heads | +0.3 [-5.4, +5.3] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | 54E | P | -1.2 [-7.6, +4.4] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | 54E | SimCLR | -1.3 [-7.5, +4.8] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | 54E | FactorCL | -6.6 [-12.8, -0.7] | worse |
| MUsTARD, FactorCL | sarcasm | 100 % | 54E | CLIP-style | -4.5 [-11.1, +1.5] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | 54E | GMC | -8.5 [-14.9, -2.6] | worse |
| MUsTARD, FactorCL | sarcasm | 100 % | 54Em5 | P, four heads | +3.1 [-2.2, +8.7] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | 54Em5 | P | +1.6 [-2.8, +6.7] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | 54Em5 | SimCLR | +1.6 [-5.2, +7.7] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | 54Em5 | FactorCL | -3.7 [-9.2, +2.2] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | 54Em5 | CLIP-style | -1.7 [-7.6, +4.0] | level |
| MUsTARD, FactorCL | sarcasm | 100 % | 54Em5 | GMC | -5.6 [-12.1, +0.8] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1 | P, four heads | +0.1 [-1.4, +1.6] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1 | P | -1.1 [-2.6, +0.4] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1 | SimCLR | +2.3 [+0.7, +4.3] | better |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1 | FactorCL | -4.1 [-7.0, -1.3] | worse |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1 | CLIP-style | -1.1 [-4.2, +1.8] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1 | GMC | -0.8 [-2.9, +1.3] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1m5 | P, four heads | +0.9 [-0.4, +2.3] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1m5 | P | -0.3 [-1.6, +1.0] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1m5 | SimCLR | +3.2 [+1.3, +5.2] | better |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1m5 | FactorCL | -3.3 [-5.7, -0.7] | worse |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1m5 | CLIP-style | -0.3 [-2.9, +2.2] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | A1m5 | GMC | +0.0 [-2.1, +2.4] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54E | P, four heads | +2.2 [+0.2, +4.0] | better |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54E | P | +0.9 [-0.9, +2.7] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54E | SimCLR | +4.4 [+2.2, +6.7] | better |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54E | FactorCL | -2.1 [-4.3, +0.2] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54E | CLIP-style | +0.9 [-1.6, +3.1] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54E | GMC | +1.3 [-0.9, +3.7] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54Em5 | P, four heads | +1.6 [-0.3, +3.5] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54Em5 | P | +0.4 [-1.4, +2.3] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54Em5 | SimCLR | +3.9 [+1.6, +6.4] | better |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54Em5 | FactorCL | -2.6 [-5.0, -0.3] | worse |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54Em5 | CLIP-style | +0.4 [-1.9, +2.6] | level |
| MUsTARD, FactorCL | sarcasm | 5-10 % | 54Em5 | GMC | +0.8 [-1.3, +3.1] | level |
| MUsTARD, CoMM | sarcasm | 100 % | A1 | P, four heads | +1.3 [-4.4, +6.9] | level |
| MUsTARD, CoMM | sarcasm | 100 % | A1 | P | -5.1 [-11.5, +1.6] | level |
| MUsTARD, CoMM | sarcasm | 100 % | A1 | SimCLR | +0.4 [-4.8, +6.3] | level |
| MUsTARD, CoMM | sarcasm | 100 % | A1 | CoMM | -5.6 [-12.4, +1.4] | level |
| MUsTARD, CoMM | sarcasm | 100 % | A1 | CLIP-style | -2.6 [-8.0, +2.9] | level |
| MUsTARD, CoMM | sarcasm | 100 % | A1 | GMC | -1.4 [-7.4, +4.7] | level |
| MUsTARD, CoMM | sarcasm | 100 % | A1m5 | P, four heads | -4.1 [-9.3, +1.5] | level |
| MUsTARD, CoMM | sarcasm | 100 % | A1m5 | P | -10.6 [-17.5, -4.3] | level |
| MUsTARD, CoMM | sarcasm | 100 % | A1m5 | SimCLR | -5.0 [-12.0, +1.3] | level |
| MUsTARD, CoMM | sarcasm | 100 % | A1m5 | CoMM | -11.1 [-17.3, -4.7] | worse |
| MUsTARD, CoMM | sarcasm | 100 % | A1m5 | CLIP-style | -8.0 [-13.9, -1.9] | level |
| MUsTARD, CoMM | sarcasm | 100 % | A1m5 | GMC | -6.8 [-12.3, -0.8] | level |
| MUsTARD, CoMM | sarcasm | 100 % | 54E | P, four heads | +0.3 [-6.2, +6.4] | level |
| MUsTARD, CoMM | sarcasm | 100 % | 54E | P | -6.2 [-12.5, -0.0] | worse |
| MUsTARD, CoMM | sarcasm | 100 % | 54E | SimCLR | -0.6 [-6.3, +5.3] | level |
| MUsTARD, CoMM | sarcasm | 100 % | 54E | CoMM | -6.7 [-13.0, -0.1] | level |
| MUsTARD, CoMM | sarcasm | 100 % | 54E | CLIP-style | -3.6 [-9.2, +1.5] | level |
| MUsTARD, CoMM | sarcasm | 100 % | 54E | GMC | -2.4 [-9.0, +4.5] | level |
| MUsTARD, CoMM | sarcasm | 100 % | 54Em5 | P, four heads | +2.6 [-3.4, +9.1] | level |
| MUsTARD, CoMM | sarcasm | 100 % | 54Em5 | P | -3.9 [-9.4, +1.8] | level |
| MUsTARD, CoMM | sarcasm | 100 % | 54Em5 | SimCLR | +1.6 [-3.2, +6.5] | level |
| MUsTARD, CoMM | sarcasm | 100 % | 54Em5 | CoMM | -4.4 [-10.7, +2.1] | level |
| MUsTARD, CoMM | sarcasm | 100 % | 54Em5 | CLIP-style | -1.4 [-6.8, +3.7] | level |
| MUsTARD, CoMM | sarcasm | 100 % | 54Em5 | GMC | -0.1 [-5.8, +5.8] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1 | P, four heads | -1.0 [-3.0, +1.1] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1 | P | -1.2 [-4.0, +1.5] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1 | SimCLR | +1.5 [-1.1, +4.1] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1 | CoMM | -2.0 [-5.8, +1.6] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1 | CLIP-style | -1.6 [-4.9, +1.5] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1 | GMC | +1.2 [-1.4, +3.4] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1m5 | P, four heads | -1.9 [-3.8, +0.1] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1m5 | P | -2.1 [-4.7, +0.7] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1m5 | SimCLR | +0.7 [-2.1, +3.3] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1m5 | CoMM | -2.9 [-6.5, +0.6] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1m5 | CLIP-style | -2.4 [-5.1, +0.3] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | A1m5 | GMC | +0.3 [-1.7, +2.3] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54E | P, four heads | +0.5 [-1.5, +2.7] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54E | P | +0.2 [-2.3, +3.1] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54E | SimCLR | +3.0 [-0.0, +6.1] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54E | CoMM | -0.5 [-4.5, +3.2] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54E | CLIP-style | -0.1 [-2.8, +2.4] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54E | GMC | +2.6 [+0.6, +4.7] | better |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54Em5 | P, four heads | +0.5 [-2.1, +3.2] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54Em5 | P | +0.2 [-3.0, +3.7] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54Em5 | SimCLR | +3.0 [-0.4, +6.3] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54Em5 | CoMM | -0.5 [-4.8, +3.6] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54Em5 | CLIP-style | -0.1 [-2.4, +2.1] | level |
| MUsTARD, CoMM | sarcasm | 5-10 % | 54Em5 | GMC | +2.6 [+0.5, +4.7] | better |
