# Exp75: the same representation for every method, 100 % of the labels

Mean of three seeds. Heads: trained heads only (SimCLR: u1, u2; FactorCL: its projections; CoMM: its projection head). Encoders of CoMM = its fused output. Selected: preference chosen on two seeds, scored on the third. Best format: chosen by the selection score. A dash: not available.

## TriFeature: shape

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 98.9 | – | – | 98.9 (encoders) |
| CLIP-style | 100.0 | – | – | 100.0 (encoders) |
| GMC | 99.6 | – | – | 99.6 (encoders) |
| FactorCL | 99.7 | – | – | 99.7 (encoders) |
| CoMM | 99.6 | – | – | 99.6 (encoders) |
| P (plain, no steering) | 100.0 | 100.0 | 100.0 | 100.0 (encoders) |
| A1 centroid | 100.0 | 100.0 | 100.0 | 100.0 (encoders) |
| A1 selected | 99.9 | 100.0 | 100.0 | 99.9 (encoders) |
| 54E centroid | 99.9 | 100.0 | 100.0 | 99.9 (encoders) |
| 54E selected | 99.8 | 100.0 | 100.0 | 100.0 (heads) |
| Exp70 centroid | 99.9 | 99.7 | 99.9 | 99.9 (encoders) |
| Exp70 selected | 99.7 | 99.5 | 99.7 | 99.7 (encoders) |
| Exp71 centroid | 100.0 | 100.0 | 100.0 | 100.0 (encoders) |
| Exp71 selected | 99.9 | 99.7 | 99.9 | 99.9 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +1.0 [+0.8, +1.3] better | – | – | +1.0 [+0.8, +1.3] better |
| A1 selected | CLIP-style | -0.1 [-0.1, -0.0] level | – | – | -0.1 [-0.1, -0.0] level |
| A1 selected | GMC | +0.3 [+0.2, +0.5] better | – | – | +0.3 [+0.2, +0.5] better |
| A1 selected | FactorCL | +0.2 [+0.1, +0.4] better | – | – | +0.2 [+0.1, +0.4] better |
| A1 selected | CoMM | +0.3 [+0.2, +0.5] better | – | – | +0.3 [+0.2, +0.5] better |
| A1 selected | P (plain) | -0.1 [-0.1, +0.0] level | -0.0 [-0.1, +0.0] level | -0.0 [-0.1, +0.0] level | -0.1 [-0.1, +0.0] level |
| 54E selected | SimCLR | +0.9 [+0.7, +1.1] level | – | – | +1.1 [+0.9, +1.3] better |
| 54E selected | CLIP-style | -0.2 [-0.3, -0.1] worse | – | – | -0.0 [-0.1, +0.0] level |
| 54E selected | GMC | +0.2 [+0.0, +0.4] level | – | – | +0.4 [+0.3, +0.6] better |
| 54E selected | FactorCL | +0.1 [-0.1, +0.3] level | – | – | +0.3 [+0.1, +0.4] better |
| 54E selected | CoMM | +0.2 [+0.0, +0.4] level | – | – | +0.4 [+0.3, +0.6] better |
| 54E selected | P (plain) | -0.2 [-0.3, -0.1] worse | -0.0 [-0.1, +0.0] level | -0.0 [-0.1, -0.0] worse | -0.0 [-0.0, +0.0] level |
| Exp70 selected | SimCLR | +0.9 [+0.6, +1.1] better | – | – | +0.9 [+0.6, +1.1] better |
| Exp70 selected | CLIP-style | -0.3 [-0.4, -0.2] worse | – | – | -0.3 [-0.4, -0.2] worse |
| Exp70 selected | GMC | +0.2 [+0.0, +0.3] level | – | – | +0.2 [+0.0, +0.3] level |
| Exp70 selected | FactorCL | +0.0 [-0.1, +0.2] level | – | – | +0.0 [-0.1, +0.2] level |
| Exp70 selected | CoMM | +0.2 [-0.0, +0.3] level | – | – | +0.2 [-0.0, +0.3] level |
| Exp70 selected | P (plain) | -0.2 [-0.3, -0.1] worse | -0.5 [-0.6, -0.4] level | -0.3 [-0.4, -0.2] level | -0.2 [-0.3, -0.1] worse |
| Exp71 selected | SimCLR | +1.0 [+0.8, +1.3] better | – | – | +1.0 [+0.8, +1.3] better |
| Exp71 selected | CLIP-style | -0.1 [-0.1, -0.0] worse | – | – | -0.1 [-0.1, -0.0] worse |
| Exp71 selected | GMC | +0.4 [+0.2, +0.5] better | – | – | +0.4 [+0.2, +0.5] better |
| Exp71 selected | FactorCL | +0.2 [+0.1, +0.4] better | – | – | +0.2 [+0.1, +0.4] better |
| Exp71 selected | CoMM | +0.4 [+0.2, +0.5] better | – | – | +0.4 [+0.2, +0.5] better |
| Exp71 selected | P (plain) | -0.0 [-0.1, +0.0] level | -0.3 [-0.5, -0.2] worse | -0.1 [-0.2, -0.1] worse | -0.0 [-0.1, +0.0] level |

## TriFeature: deformation

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 46.5 | – | – | 46.5 (encoders) |
| CLIP-style | 42.0 | – | – | 42.0 (encoders) |
| GMC | 28.9 | – | – | 28.9 (encoders) |
| FactorCL | 52.8 | – | – | 52.8 (encoders) |
| CoMM | 52.2 | – | – | 52.2 (encoders) |
| P (plain, no steering) | 71.2 | 76.6 | 78.3 | 78.3 (encoders + heads) |
| A1 centroid | 72.1 | 76.8 | 79.4 | 79.4 (encoders + heads) |
| A1 selected | 72.2 | 76.0 | 78.8 | 78.8 (encoders + heads) |
| 54E centroid | 70.6 | 75.7 | 77.1 | 77.1 (encoders + heads) |
| 54E selected | 72.8 | 79.1 | 80.2 | 80.2 (encoders + heads) |
| Exp70 centroid | 60.9 | 64.7 | 65.3 | 65.3 (encoders + heads) |
| Exp70 selected | 66.5 | 74.1 | 74.6 | 74.6 (encoders + heads) |
| Exp71 centroid | 73.1 | 75.3 | 77.2 | 77.2 (encoders + heads) |
| Exp71 selected | 72.0 | 75.7 | 78.2 | 78.2 (encoders + heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +25.7 [+24.4, +27.1] better | – | – | +32.3 [+30.9, +33.6] better |
| A1 selected | CLIP-style | +30.2 [+28.8, +31.6] better | – | – | +36.8 [+35.4, +38.2] better |
| A1 selected | GMC | +43.4 [+42.0, +44.9] better | – | – | +49.9 [+48.5, +51.4] better |
| A1 selected | FactorCL | +19.5 [+18.0, +20.9] better | – | – | +26.0 [+24.7, +27.3] better |
| A1 selected | CoMM | +20.1 [+18.7, +21.4] better | – | – | +26.6 [+25.3, +27.9] better |
| A1 selected | P (plain) | +1.0 [+0.1, +2.0] better | -0.6 [-1.4, +0.3] level | +0.5 [-0.4, +1.3] level | +0.5 [-0.4, +1.3] level |
| 54E selected | SimCLR | +26.3 [+24.9, +27.6] better | – | – | +33.7 [+32.4, +35.2] better |
| 54E selected | CLIP-style | +30.8 [+29.3, +32.2] better | – | – | +38.2 [+36.9, +39.7] better |
| 54E selected | GMC | +43.9 [+42.5, +45.4] better | – | – | +51.4 [+49.9, +52.9] better |
| 54E selected | FactorCL | +20.0 [+18.4, +21.4] better | – | – | +27.5 [+26.0, +28.9] better |
| 54E selected | CoMM | +20.6 [+19.2, +21.9] better | – | – | +28.1 [+26.8, +29.4] better |
| 54E selected | P (plain) | +1.5 [+0.6, +2.5] better | +2.5 [+1.6, +3.4] better | +1.9 [+0.9, +2.9] better | +1.9 [+0.9, +2.9] better |
| Exp70 selected | SimCLR | +20.0 [+18.8, +21.3] better | – | – | +28.1 [+26.9, +29.5] better |
| Exp70 selected | CLIP-style | +24.5 [+23.1, +26.0] better | – | – | +32.6 [+31.3, +34.0] better |
| Exp70 selected | GMC | +37.7 [+36.3, +39.2] better | – | – | +45.7 [+44.4, +47.3] better |
| Exp70 selected | FactorCL | +13.8 [+12.4, +15.1] better | – | – | +21.9 [+20.6, +23.1] better |
| Exp70 selected | CoMM | +14.4 [+13.0, +15.7] better | – | – | +22.4 [+21.2, +23.8] better |
| Exp70 selected | P (plain) | -4.7 [-5.7, -3.7] worse | -2.4 [-3.4, -1.5] worse | -3.7 [-4.6, -2.8] worse | -3.7 [-4.6, -2.8] worse |
| Exp71 selected | SimCLR | +25.5 [+24.1, +26.8] better | – | – | +31.7 [+30.2, +33.1] better |
| Exp71 selected | CLIP-style | +30.0 [+28.5, +31.4] better | – | – | +36.2 [+34.7, +37.6] better |
| Exp71 selected | GMC | +43.1 [+41.7, +44.7] better | – | – | +49.3 [+47.8, +50.8] better |
| Exp71 selected | FactorCL | +19.2 [+17.8, +20.6] better | – | – | +25.4 [+24.0, +26.8] better |
| Exp71 selected | CoMM | +19.8 [+18.5, +21.1] better | – | – | +26.0 [+24.7, +27.3] better |
| Exp71 selected | P (plain) | +0.8 [-0.2, +1.7] level | -0.9 [-1.7, -0.0] level | -0.1 [-1.1, +0.8] level | -0.1 [-1.1, +0.8] level |

## TriFeature: texture

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 70.5 | – | – | 70.5 (encoders) |
| CLIP-style | 11.4 | – | – | 11.4 (encoders) |
| GMC | 28.3 | – | – | 28.3 (encoders) |
| FactorCL | 63.5 | – | – | 63.5 (encoders) |
| CoMM | 65.3 | – | – | 65.3 (encoders) |
| P (plain, no steering) | 62.7 | 59.4 | 63.2 | 62.7 (encoders) |
| A1 centroid | 66.9 | 62.0 | 66.3 | 66.9 (encoders) |
| A1 selected | 68.0 | 65.4 | 66.2 | 68.0 (encoders) |
| 54E centroid | 64.0 | 59.5 | 62.6 | 64.0 (encoders) |
| 54E selected | 71.3 | 67.8 | 69.6 | 71.3 (encoders) |
| Exp70 centroid | 54.7 | 45.4 | 52.0 | 54.7 (encoders) |
| Exp70 selected | 68.0 | 68.4 | 67.2 | 68.0 (encoders) |
| Exp71 centroid | 64.2 | 53.7 | 62.3 | 64.2 (encoders) |
| Exp71 selected | 66.0 | 56.4 | 65.3 | 66.0 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -2.5 [-3.6, -1.5] level | – | – | -2.5 [-3.6, -1.5] level |
| A1 selected | CLIP-style | +56.6 [+55.2, +58.0] better | – | – | +56.6 [+55.2, +58.0] better |
| A1 selected | GMC | +39.7 [+38.2, +41.2] better | – | – | +39.7 [+38.2, +41.2] better |
| A1 selected | FactorCL | +4.5 [+3.3, +5.6] better | – | – | +4.5 [+3.3, +5.6] better |
| A1 selected | CoMM | +2.7 [+1.5, +3.9] level | – | – | +2.7 [+1.5, +3.9] level |
| A1 selected | P (plain) | +5.3 [+4.2, +6.3] better | +5.9 [+4.8, +7.0] better | +3.0 [+1.9, +4.0] better | +5.3 [+4.2, +6.3] better |
| 54E selected | SimCLR | +0.8 [-0.4, +1.9] level | – | – | +0.8 [-0.4, +1.9] level |
| 54E selected | CLIP-style | +60.0 [+58.6, +61.5] better | – | – | +60.0 [+58.6, +61.5] better |
| 54E selected | GMC | +43.1 [+41.5, +44.7] better | – | – | +43.1 [+41.5, +44.7] better |
| 54E selected | FactorCL | +7.9 [+6.5, +9.1] better | – | – | +7.9 [+6.5, +9.1] better |
| 54E selected | CoMM | +6.1 [+4.7, +7.2] better | – | – | +6.1 [+4.7, +7.2] better |
| 54E selected | P (plain) | +8.6 [+7.5, +9.8] better | +8.3 [+7.1, +9.5] better | +6.4 [+5.2, +7.6] better | +8.6 [+7.5, +9.8] better |
| Exp70 selected | SimCLR | -2.5 [-3.7, -1.4] level | – | – | -2.5 [-3.7, -1.4] level |
| Exp70 selected | CLIP-style | +56.6 [+55.2, +58.1] better | – | – | +56.6 [+55.2, +58.1] better |
| Exp70 selected | GMC | +39.7 [+38.2, +41.4] better | – | – | +39.7 [+38.2, +41.4] better |
| Exp70 selected | FactorCL | +4.5 [+3.2, +5.7] better | – | – | +4.5 [+3.2, +5.7] better |
| Exp70 selected | CoMM | +2.7 [+1.5, +3.9] level | – | – | +2.7 [+1.5, +3.9] level |
| Exp70 selected | P (plain) | +5.3 [+4.1, +6.5] better | +9.0 [+7.8, +10.1] better | +4.0 [+2.9, +5.2] level | +5.3 [+4.1, +6.5] better |
| Exp71 selected | SimCLR | -4.5 [-5.7, -3.4] level | – | – | -4.5 [-5.7, -3.4] level |
| Exp71 selected | CLIP-style | +54.6 [+53.3, +56.0] better | – | – | +54.6 [+53.3, +56.0] better |
| Exp71 selected | GMC | +37.7 [+36.2, +39.2] better | – | – | +37.7 [+36.2, +39.2] better |
| Exp71 selected | FactorCL | +2.5 [+1.4, +3.8] level | – | – | +2.5 [+1.4, +3.8] level |
| Exp71 selected | CoMM | +0.7 [-0.4, +2.0] level | – | – | +0.7 [-0.4, +2.0] level |
| Exp71 selected | P (plain) | +3.3 [+2.2, +4.3] better | -3.1 [-4.3, -1.8] worse | +2.1 [+1.0, +3.2] better | +3.3 [+2.2, +4.3] better |

## MM-IMDb, released multilabel probe: weighted F1, 23 genres

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 61.9 | 61.0 | 61.5 | 61.9 (encoders) |
| CLIP-style | 60.3 | 56.5 | 59.9 | 60.3 (encoders) |
| GMC | 60.2 | 59.1 | 60.6 | 60.6 (encoders + heads) |
| FactorCL | 61.1 | 53.2 | 61.1 | 61.1 (encoders) |
| CoMM | 61.2 | 60.5 | 62.1 | 62.1 (encoders + heads) |
| P (plain, no steering) | 60.4 | 60.4 | 61.3 | 61.3 (encoders + heads) |
| A1 centroid | 60.7 | 60.3 | 61.4 | 61.4 (encoders + heads) |
| A1 selected | 61.1 | 61.2 | 60.6 | 61.2 (heads) |
| 54E centroid | 60.3 | 61.2 | 61.0 | 61.2 (heads) |
| 54E selected | 60.9 | 61.4 | 61.6 | 61.6 (encoders + heads) |
| Exp70 centroid | 57.5 | 60.4 | 60.9 | 60.9 (encoders + heads) |
| Exp70 selected | 60.0 | 61.0 | 61.1 | 61.0 (heads) |
| Exp71 centroid | 61.1 | 60.0 | 61.2 | 61.2 (encoders + heads) |
| Exp71 selected | 61.5 | 60.7 | 61.3 | 61.5 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -0.7 [-1.0, -0.4] worse | +0.2 [-0.1, +0.5] level | -0.9 [-1.2, -0.6] worse | -0.7 [-1.0, -0.4] worse |
| A1 selected | CLIP-style | +0.9 [+0.5, +1.2] better | +4.7 [+4.3, +5.1] better | +0.7 [+0.4, +1.1] better | +0.9 [+0.5, +1.3] better |
| A1 selected | GMC | +1.0 [+0.6, +1.4] better | +2.1 [+1.7, +2.5] better | -0.0 [-0.4, +0.3] level | +0.6 [+0.2, +0.9] better |
| A1 selected | FactorCL | +0.0 [-0.4, +0.3] level | +8.0 [+7.6, +8.5] better | -0.4 [-0.7, -0.1] level | +0.1 [-0.3, +0.4] level |
| A1 selected | CoMM | -0.0 [-0.3, +0.3] level | +0.7 [+0.4, +1.1] better | -1.5 [-1.8, -1.1] worse | -0.9 [-1.2, -0.6] worse |
| A1 selected | P (plain) | +0.8 [+0.4, +1.1] better | +0.8 [+0.4, +1.0] better | -0.7 [-0.9, -0.4] level | -0.1 [-0.4, +0.2] level |
| 54E selected | SimCLR | -1.0 [-1.3, -0.7] worse | +0.4 [+0.0, +0.7] better | +0.1 [-0.2, +0.4] level | -0.3 [-0.6, +0.0] level |
| 54E selected | CLIP-style | +0.6 [+0.2, +0.9] better | +4.9 [+4.5, +5.3] better | +1.7 [+1.3, +2.0] better | +1.3 [+0.9, +1.6] better |
| 54E selected | GMC | +0.7 [+0.4, +1.1] better | +2.3 [+1.8, +2.6] better | +0.9 [+0.6, +1.3] better | +0.9 [+0.6, +1.3] better |
| 54E selected | FactorCL | -0.3 [-0.6, +0.1] level | +8.2 [+7.8, +8.7] better | +0.5 [+0.2, +0.9] better | +0.5 [+0.1, +0.8] better |
| 54E selected | CoMM | -0.3 [-0.6, +0.1] level | +0.9 [+0.6, +1.3] better | -0.5 [-0.8, -0.2] worse | -0.5 [-0.8, -0.2] worse |
| 54E selected | P (plain) | +0.5 [+0.2, +0.8] better | +1.0 [+0.6, +1.3] better | +0.3 [-0.0, +0.6] level | +0.3 [-0.0, +0.6] level |
| Exp70 selected | SimCLR | -1.9 [-2.3, -1.6] worse | -0.0 [-0.3, +0.3] level | -0.4 [-0.7, -0.0] worse | -0.9 [-1.3, -0.6] worse |
| Exp70 selected | CLIP-style | -0.3 [-0.7, +0.1] level | +4.5 [+4.0, +4.9] better | +1.2 [+0.9, +1.6] better | +0.7 [+0.3, +1.1] better |
| Exp70 selected | GMC | -0.2 [-0.5, +0.2] level | +1.8 [+1.5, +2.2] better | +0.5 [+0.2, +0.9] better | +0.3 [+0.0, +0.7] level |
| Exp70 selected | FactorCL | -1.2 [-1.6, -0.8] worse | +7.8 [+7.4, +8.3] better | +0.1 [-0.3, +0.4] level | -0.2 [-0.5, +0.2] level |
| Exp70 selected | CoMM | -1.2 [-1.5, -0.8] worse | +0.5 [+0.1, +0.9] better | -1.0 [-1.3, -0.6] worse | -1.1 [-1.5, -0.8] worse |
| Exp70 selected | P (plain) | -0.4 [-0.8, -0.0] level | +0.5 [+0.2, +0.9] better | -0.2 [-0.5, +0.1] level | -0.3 [-0.6, -0.0] worse |
| Exp71 selected | SimCLR | -0.4 [-0.7, -0.0] worse | -0.3 [-0.7, -0.0] level | -0.2 [-0.5, +0.1] level | -0.4 [-0.7, -0.0] worse |
| Exp71 selected | CLIP-style | +1.2 [+0.9, +1.6] better | +4.1 [+3.7, +4.6] better | +1.4 [+1.1, +1.8] better | +1.2 [+0.9, +1.6] better |
| Exp71 selected | GMC | +1.4 [+1.0, +1.8] better | +1.5 [+1.1, +1.9] better | +0.7 [+0.3, +1.1] better | +0.9 [+0.6, +1.2] better |
| Exp71 selected | FactorCL | +0.4 [+0.1, +0.7] level | +7.5 [+7.0, +7.9] better | +0.3 [-0.1, +0.6] level | +0.4 [+0.1, +0.7] level |
| Exp71 selected | CoMM | +0.4 [+0.1, +0.7] level | +0.2 [-0.2, +0.6] level | -0.8 [-1.1, -0.4] worse | -0.6 [-0.9, -0.2] worse |
| Exp71 selected | P (plain) | +1.2 [+0.8, +1.5] better | +0.2 [-0.1, +0.5] level | +0.0 [-0.3, +0.3] level | +0.2 [-0.1, +0.5] level |

## MM-IMDb, released multilabel probe: macro F1, 23 genres

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 55.5 | 54.0 | 55.0 | 55.0 (encoders + heads) |
| CLIP-style | 54.0 | 47.5 | 53.2 | 54.0 (encoders) |
| GMC | 52.8 | 50.9 | 53.3 | 53.3 (encoders + heads) |
| FactorCL | 54.1 | 40.8 | 54.3 | 54.1 (encoders) |
| CoMM | 53.7 | 52.1 | 55.3 | 55.3 (encoders + heads) |
| P (plain, no steering) | 53.6 | 53.4 | 53.7 | 53.4 (heads) |
| A1 centroid | 54.3 | 53.0 | 53.8 | 54.3 (encoders) |
| A1 selected | 54.7 | 54.0 | 54.1 | 54.7 (encoders) |
| 54E centroid | 53.0 | 54.1 | 54.3 | 54.1 (heads) |
| 54E selected | 54.1 | 54.3 | 55.0 | 55.0 (encoders + heads) |
| Exp70 centroid | 49.6 | 52.9 | 53.8 | 53.8 (encoders + heads) |
| Exp70 selected | 51.9 | 53.7 | 54.4 | 54.4 (encoders + heads) |
| Exp71 centroid | 53.6 | 53.0 | 54.2 | 54.2 (encoders + heads) |
| Exp71 selected | 54.5 | 53.7 | 54.1 | 54.1 (encoders + heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -0.8 [-1.3, -0.3] worse | +0.0 [-0.5, +0.5] level | -0.9 [-1.5, -0.4] worse | -0.3 [-0.8, +0.3] level |
| A1 selected | CLIP-style | +0.7 [+0.2, +1.3] better | +6.6 [+5.9, +7.2] better | +0.9 [+0.3, +1.4] better | +0.7 [+0.2, +1.3] better |
| A1 selected | GMC | +2.0 [+1.3, +2.6] better | +3.1 [+2.5, +3.8] better | +0.9 [+0.3, +1.5] better | +1.5 [+0.9, +2.1] better |
| A1 selected | FactorCL | +0.6 [+0.1, +1.2] better | +13.3 [+12.4, +14.1] better | -0.2 [-0.7, +0.4] level | +0.6 [+0.1, +1.2] better |
| A1 selected | CoMM | +1.0 [+0.5, +1.6] better | +1.9 [+1.3, +2.6] better | -1.2 [-1.7, -0.6] worse | -0.5 [-1.1, +0.1] level |
| A1 selected | P (plain) | +1.1 [+0.6, +1.6] better | +0.7 [+0.2, +1.1] better | +0.4 [-0.1, +0.8] level | +1.4 [+0.8, +2.0] better |
| 54E selected | SimCLR | -1.5 [-2.0, -0.9] worse | +0.3 [-0.2, +0.8] level | -0.0 [-0.6, +0.5] level | -0.0 [-0.6, +0.5] level |
| 54E selected | CLIP-style | +0.0 [-0.6, +0.6] level | +6.8 [+6.2, +7.6] better | +1.8 [+1.2, +2.3] better | +1.0 [+0.4, +1.5] better |
| 54E selected | GMC | +1.3 [+0.7, +1.9] better | +3.4 [+2.7, +4.0] better | +1.7 [+1.2, +2.3] better | +1.7 [+1.2, +2.3] better |
| 54E selected | FactorCL | -0.1 [-0.7, +0.5] level | +13.5 [+12.7, +14.4] better | +0.7 [+0.1, +1.4] better | +0.9 [+0.2, +1.5] better |
| 54E selected | CoMM | +0.3 [-0.3, +0.9] level | +2.2 [+1.5, +2.9] better | -0.3 [-0.8, +0.3] level | -0.3 [-0.8, +0.3] level |
| 54E selected | P (plain) | +0.4 [-0.1, +1.0] level | +1.0 [+0.4, +1.5] better | +1.3 [+0.7, +1.8] better | +1.6 [+1.0, +2.2] better |
| Exp70 selected | SimCLR | -3.6 [-4.3, -3.0] worse | -0.3 [-0.9, +0.3] level | -0.6 [-1.2, -0.1] worse | -0.6 [-1.2, -0.1] worse |
| Exp70 selected | CLIP-style | -2.1 [-2.8, -1.5] worse | +6.2 [+5.6, +6.9] better | +1.2 [+0.6, +1.7] better | +0.4 [-0.2, +0.9] level |
| Exp70 selected | GMC | -0.9 [-1.5, -0.3] worse | +2.8 [+2.1, +3.4] better | +1.2 [+0.5, +1.8] better | +1.2 [+0.5, +1.8] better |
| Exp70 selected | FactorCL | -2.3 [-2.9, -1.6] worse | +12.9 [+12.1, +13.8] better | +0.2 [-0.5, +0.8] level | +0.3 [-0.3, +0.9] level |
| Exp70 selected | CoMM | -1.8 [-2.5, -1.2] worse | +1.6 [+0.9, +2.3] better | -0.9 [-1.5, -0.3] worse | -0.9 [-1.5, -0.3] worse |
| Exp70 selected | P (plain) | -1.8 [-2.4, -1.1] worse | +0.4 [-0.2, +0.9] level | +0.7 [+0.1, +1.3] better | +1.0 [+0.4, +1.6] better |
| Exp71 selected | SimCLR | -1.0 [-1.5, -0.4] worse | -0.3 [-0.9, +0.2] level | -0.9 [-1.4, -0.4] worse | -0.9 [-1.4, -0.4] worse |
| Exp71 selected | CLIP-style | +0.5 [-0.1, +1.2] level | +6.2 [+5.5, +6.9] better | +0.9 [+0.3, +1.5] better | +0.1 [-0.5, +0.7] level |
| Exp71 selected | GMC | +1.8 [+1.2, +2.4] better | +2.7 [+2.1, +3.4] better | +0.9 [+0.3, +1.6] better | +0.9 [+0.3, +1.6] better |
| Exp71 selected | FactorCL | +0.4 [-0.1, +1.0] level | +12.9 [+12.1, +13.7] better | -0.1 [-0.7, +0.5] level | +0.0 [-0.6, +0.6] level |
| Exp71 selected | CoMM | +0.8 [+0.3, +1.4] better | +1.6 [+0.9, +2.3] better | -1.1 [-1.7, -0.6] worse | -1.1 [-1.7, -0.6] worse |
| Exp71 selected | P (plain) | +0.9 [+0.4, +1.5] better | +0.3 [-0.3, +0.9] level | +0.4 [-0.1, +0.9] level | +0.8 [+0.2, +1.3] better |

## MM-IMDb: mean over genres

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 61.4 | 58.7 | 61.5 | 61.5 (encoders + heads) |
| CLIP-style | 61.0 | 54.8 | 60.9 | 61.0 (encoders) |
| GMC | 59.0 | 57.6 | 59.2 | 59.2 (encoders + heads) |
| FactorCL | 61.0 | 58.5 | 61.0 | 61.0 (encoders + heads) |
| CoMM | 60.1 | 57.7 | 60.5 | 60.5 (encoders + heads) |
| P (plain, no steering) | 61.0 | 59.0 | 61.3 | 61.3 (encoders + heads) |
| A1 centroid | 61.4 | 59.1 | 61.6 | 61.6 (encoders + heads) |
| A1 selected | 61.8 | 60.2 | 62.1 | 62.1 (encoders + heads) |
| 54E centroid | 59.1 | 59.6 | 60.7 | 60.7 (encoders + heads) |
| 54E selected | 60.5 | 60.0 | 61.2 | 61.2 (encoders + heads) |
| Exp70 centroid | 59.7 | 58.4 | 60.1 | 60.1 (encoders + heads) |
| Exp70 selected | 60.0 | 59.3 | 60.7 | 60.7 (encoders + heads) |
| Exp71 centroid | 60.9 | 58.5 | 61.1 | 61.1 (encoders + heads) |
| Exp71 selected | 61.0 | 59.3 | 61.3 | 61.3 (encoders + heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +0.4 [+0.0, +0.9] better | +1.5 [+1.0, +2.0] better | +0.6 [+0.2, +1.1] better | +0.6 [+0.2, +1.1] better |
| A1 selected | CLIP-style | +0.8 [+0.1, +1.5] better | +5.4 [+4.1, +6.9] better | +1.2 [+0.5, +2.0] better | +1.1 [+0.4, +1.8] better |
| A1 selected | GMC | +2.8 [+2.1, +3.6] better | +2.6 [+1.8, +3.5] better | +2.9 [+2.3, +3.7] better | +2.9 [+2.3, +3.7] better |
| A1 selected | FactorCL | +0.8 [+0.1, +1.6] better | +1.7 [+0.8, +2.7] better | +1.1 [+0.3, +1.9] better | +1.1 [+0.3, +1.9] better |
| A1 selected | CoMM | +1.7 [+1.1, +2.3] better | +2.5 [+1.6, +3.4] better | +1.6 [+0.9, +2.5] better | +1.6 [+0.9, +2.5] better |
| A1 selected | P (plain) | +0.8 [+0.5, +1.1] better | +1.2 [+0.9, +1.5] better | +0.8 [+0.5, +1.1] better | +0.8 [+0.5, +1.1] better |
| 54E selected | SimCLR | -0.9 [-1.4, -0.4] worse | +1.3 [+0.7, +1.9] better | -0.2 [-0.7, +0.3] level | -0.2 [-0.7, +0.3] level |
| 54E selected | CLIP-style | -0.5 [-1.2, +0.1] level | +5.2 [+3.9, +6.7] better | +0.3 [-0.3, +1.0] level | +0.2 [-0.4, +0.9] level |
| 54E selected | GMC | +1.4 [+0.7, +2.2] better | +2.4 [+1.6, +3.2] better | +2.1 [+1.4, +2.8] better | +2.1 [+1.4, +2.8] better |
| 54E selected | FactorCL | -0.6 [-1.2, +0.1] level | +1.5 [+0.5, +2.6] better | +0.2 [-0.5, +1.0] level | +0.2 [-0.5, +1.0] level |
| 54E selected | CoMM | +0.3 [-0.2, +0.9] level | +2.3 [+1.4, +3.2] better | +0.7 [+0.1, +1.5] better | +0.7 [+0.1, +1.5] better |
| 54E selected | P (plain) | -0.6 [-1.0, -0.1] worse | +0.9 [+0.7, +1.2] better | -0.1 [-0.4, +0.2] level | -0.1 [-0.4, +0.2] level |
| Exp70 selected | SimCLR | -1.4 [-2.0, -0.9] worse | +0.7 [+0.1, +1.2] better | -0.8 [-1.3, -0.4] worse | -0.8 [-1.3, -0.4] worse |
| Exp70 selected | CLIP-style | -1.0 [-2.1, +0.0] level | +4.6 [+2.9, +6.3] better | -0.2 [-1.2, +0.6] level | -0.3 [-1.3, +0.6] level |
| Exp70 selected | GMC | +1.0 [+0.4, +1.6] better | +1.7 [+0.9, +2.7] better | +1.5 [+0.9, +2.2] better | +1.5 [+0.9, +2.2] better |
| Exp70 selected | FactorCL | -1.0 [-2.1, -0.0] worse | +0.9 [-0.4, +2.1] level | -0.3 [-1.3, +0.6] level | -0.3 [-1.3, +0.6] level |
| Exp70 selected | CoMM | -0.1 [-0.7, +0.5] level | +1.6 [+0.6, +2.8] better | +0.2 [-0.5, +1.0] level | +0.2 [-0.5, +1.0] level |
| Exp70 selected | P (plain) | -1.0 [-1.8, -0.4] worse | +0.3 [-0.3, +0.9] level | -0.7 [-1.2, -0.2] worse | -0.7 [-1.2, -0.2] worse |
| Exp71 selected | SimCLR | -0.4 [-0.8, -0.0] worse | +0.6 [+0.0, +1.2] better | -0.1 [-0.5, +0.2] level | -0.1 [-0.5, +0.2] level |
| Exp71 selected | CLIP-style | -0.0 [-1.0, +0.9] level | +4.5 [+3.0, +6.2] better | +0.5 [-0.4, +1.3] level | +0.3 [-0.5, +1.2] level |
| Exp71 selected | GMC | +2.0 [+1.3, +2.8] better | +1.7 [+0.7, +2.7] better | +2.2 [+1.5, +2.9] better | +2.2 [+1.5, +2.9] better |
| Exp71 selected | FactorCL | -0.0 [-1.0, +0.8] level | +0.8 [-0.3, +2.0] level | +0.3 [-0.5, +1.2] level | +0.3 [-0.5, +1.2] level |
| Exp71 selected | CoMM | +0.9 [+0.2, +1.6] better | +1.6 [+0.6, +2.7] better | +0.8 [+0.2, +1.7] better | +0.8 [+0.2, +1.7] better |
| Exp71 selected | P (plain) | -0.1 [-0.6, +0.5] level | +0.3 [-0.2, +0.8] level | +0.0 [-0.5, +0.5] level | +0.0 [-0.5, +0.5] level |

## AV-MNIST: digit

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 68.0 | 59.5 | 68.7 | 68.7 (encoders + heads) |
| CLIP-style | 70.9 | 71.4 | 72.2 | 72.2 (encoders + heads) |
| GMC | 67.7 | 61.8 | 67.5 | 67.5 (encoders + heads) |
| FactorCL | 69.1 | 71.2 | 71.0 | 71.2 (heads) |
| CoMM | 66.0 | – | – | 66.0 (encoders) |
| P (plain, no steering) | 69.5 | 71.3 | 71.4 | 71.4 (encoders + heads) |
| A1 centroid | 70.0 | 71.5 | 71.8 | 71.8 (encoders + heads) |
| A1 selected | 70.3 | 71.4 | 71.7 | 71.7 (encoders + heads) |
| 54E centroid | 70.0 | 71.5 | 71.8 | 71.8 (encoders + heads) |
| 54E selected | 70.0 | 71.4 | 71.8 | 71.8 (encoders + heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +2.2 [+1.8, +2.8] better | +11.9 [+11.1, +12.6] better | +3.0 [+2.4, +3.5] better | +3.0 [+2.4, +3.5] better |
| A1 selected | CLIP-style | -0.6 [-1.1, -0.2] worse | +0.0 [-0.4, +0.4] level | -0.5 [-0.9, -0.1] worse | -0.5 [-0.9, -0.1] worse |
| A1 selected | GMC | +2.6 [+2.0, +3.2] better | +9.6 [+8.9, +10.3] better | +4.1 [+3.5, +4.8] better | +4.1 [+3.5, +4.8] better |
| A1 selected | FactorCL | +1.2 [+0.7, +1.6] better | +0.2 [-0.2, +0.7] level | +0.7 [+0.3, +1.1] better | +0.5 [+0.1, +0.9] better |
| A1 selected | CoMM | +4.3 [+3.6, +4.9] better | – | – | +5.7 [+5.0, +6.4] better |
| A1 selected | P (plain) | +0.8 [+0.4, +1.2] better | +0.1 [-0.3, +0.4] level | +0.3 [-0.1, +0.7] level | +0.3 [-0.1, +0.7] level |
| 54E selected | SimCLR | +2.0 [+1.5, +2.5] better | +11.9 [+11.2, +12.5] better | +3.0 [+2.5, +3.5] better | +3.0 [+2.5, +3.5] better |
| 54E selected | CLIP-style | -0.9 [-1.4, -0.5] level | +0.0 [-0.4, +0.5] level | -0.4 [-0.8, -0.0] worse | -0.4 [-0.8, -0.0] worse |
| 54E selected | GMC | +2.3 [+1.7, +2.8] better | +9.6 [+8.9, +10.2] better | +4.2 [+3.6, +4.8] better | +4.2 [+3.6, +4.8] better |
| 54E selected | FactorCL | +0.9 [+0.4, +1.3] level | +0.2 [-0.2, +0.6] level | +0.8 [+0.3, +1.2] better | +0.6 [+0.1, +1.0] better |
| 54E selected | CoMM | +4.0 [+3.3, +4.6] better | – | – | +5.8 [+5.1, +6.4] better |
| 54E selected | P (plain) | +0.5 [+0.1, +0.9] level | +0.1 [-0.3, +0.5] level | +0.4 [+0.0, +0.8] better | +0.4 [+0.0, +0.8] better |

## MOSEI non-neutral sentiment, own pipeline: non-neutral sentiment

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 78.5 | 78.5 | 78.4 | 78.5 (encoders) |
| CLIP-style | 74.3 | 73.3 | 74.3 | 74.3 (encoders) |
| GMC | 74.1 | 70.6 | 73.8 | 74.1 (encoders) |
| FactorCL | 76.5 | 76.1 | 75.9 | 76.1 (heads) |
| CoMM | 72.7 | 71.6 | 73.0 | 72.7 (encoders) |
| P (plain, no steering) | 77.4 | 76.9 | 76.9 | 77.4 (encoders) |
| A1 centroid | 77.4 | 76.7 | 75.9 | 75.9 (encoders + heads) |
| A1 selected | 77.5 | 77.1 | 77.1 | 77.1 (encoders + heads) |
| 54E centroid | 75.6 | 76.7 | 76.5 | 76.7 (heads) |
| 54E selected | 76.7 | 77.1 | 77.1 | 76.7 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -0.9 [-1.7, -0.2] worse | -1.4 [-2.3, -0.7] worse | -1.3 [-2.2, -0.5] worse | -1.4 [-2.2, -0.6] worse |
| A1 selected | CLIP-style | +3.2 [+2.1, +4.3] better | +3.7 [+2.7, +4.9] better | +2.8 [+1.6, +3.9] better | +2.8 [+1.7, +3.8] better |
| A1 selected | GMC | +3.5 [+2.4, +4.5] better | +6.5 [+5.1, +8.0] better | +3.3 [+2.2, +4.2] better | +3.0 [+1.9, +4.1] better |
| A1 selected | FactorCL | +1.0 [+0.1, +2.0] level | +0.9 [+0.1, +1.8] level | +1.2 [+0.2, +2.1] level | +1.0 [+0.1, +1.9] level |
| A1 selected | CoMM | +4.8 [+3.3, +6.4] better | +5.5 [+4.1, +7.1] better | +4.1 [+2.8, +5.5] better | +4.4 [+3.0, +5.8] better |
| A1 selected | P (plain) | +0.1 [-0.5, +0.8] level | +0.2 [-0.6, +1.0] level | +0.2 [-0.6, +1.0] level | -0.3 [-1.1, +0.5] level |
| 54E selected | SimCLR | -1.8 [-2.6, -1.0] worse | -1.4 [-2.2, -0.6] worse | -1.3 [-2.1, -0.5] worse | -1.8 [-2.6, -1.0] worse |
| 54E selected | CLIP-style | +2.4 [+1.3, +3.5] better | +3.8 [+2.6, +4.9] better | +2.8 [+1.6, +3.9] better | +2.4 [+1.3, +3.5] better |
| 54E selected | GMC | +2.6 [+1.5, +3.7] better | +6.6 [+5.1, +8.0] better | +3.3 [+2.2, +4.3] better | +2.6 [+1.5, +3.7] better |
| 54E selected | FactorCL | +0.2 [-0.8, +1.1] level | +1.0 [+0.1, +1.9] level | +1.2 [+0.2, +2.2] better | +0.6 [-0.4, +1.5] level |
| 54E selected | CoMM | +3.9 [+2.6, +5.6] better | +5.5 [+4.0, +7.2] better | +4.1 [+2.6, +5.7] better | +3.9 [+2.6, +5.6] better |
| 54E selected | P (plain) | -0.7 [-1.5, -0.0] worse | +0.2 [-0.5, +1.0] level | +0.2 [-0.6, +1.0] level | -0.7 [-1.5, -0.0] worse |

## MOSEI multitask, own pipeline: mean of the six emotions

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 66.2 | 66.0 | 66.4 | 66.2 (encoders) |
| CLIP-style | 64.2 | 62.7 | 63.7 | 64.2 (encoders) |
| GMC | 63.1 | 61.9 | 62.8 | 63.1 (encoders) |
| FactorCL | 64.5 | 64.2 | 64.4 | 64.5 (encoders) |
| CoMM | 63.6 | 63.5 | 63.4 | 63.5 (heads) |
| P (plain, no steering) | 65.9 | 64.9 | 65.0 | 65.9 (encoders) |
| A1 centroid | 65.7 | 65.0 | 65.0 | 65.7 (encoders) |
| A1 selected | 65.7 | 65.4 | 65.4 | 65.7 (encoders) |
| 54E centroid | 64.6 | 65.0 | 64.6 | 65.0 (heads) |
| 54E selected | 65.1 | 65.3 | 65.4 | 65.1 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -0.6 [-1.1, -0.0] worse | -0.6 [-1.2, +0.0] level | -1.0 [-1.6, -0.5] worse | -0.6 [-1.1, -0.0] worse |
| A1 selected | CLIP-style | +1.5 [+0.8, +2.2] better | +2.6 [+1.8, +3.4] better | +1.7 [+1.0, +2.4] better | +1.5 [+0.8, +2.2] better |
| A1 selected | GMC | +2.6 [+1.9, +3.3] better | +3.4 [+2.6, +4.3] better | +2.6 [+1.9, +3.4] better | +2.6 [+1.9, +3.3] better |
| A1 selected | FactorCL | +1.2 [+0.6, +1.8] better | +1.2 [+0.5, +1.9] better | +1.0 [+0.4, +1.6] better | +1.2 [+0.6, +1.8] better |
| A1 selected | CoMM | +2.0 [+1.3, +2.8] better | +1.9 [+1.2, +2.6] better | +2.1 [+1.3, +2.8] better | +2.2 [+1.4, +3.0] better |
| A1 selected | P (plain) | -0.2 [-0.7, +0.2] level | +0.5 [+0.0, +0.9] level | +0.5 [-0.1, +1.0] level | -0.2 [-0.7, +0.2] level |
| 54E selected | SimCLR | -1.1 [-1.8, -0.6] worse | -0.6 [-1.1, -0.1] worse | -1.0 [-1.6, -0.5] worse | -1.1 [-1.8, -0.6] worse |
| 54E selected | CLIP-style | +0.9 [+0.2, +1.6] better | +2.6 [+1.8, +3.5] better | +1.7 [+0.9, +2.5] better | +0.9 [+0.2, +1.6] better |
| 54E selected | GMC | +2.0 [+1.2, +2.7] better | +3.4 [+2.5, +4.3] better | +2.6 [+1.9, +3.3] better | +2.0 [+1.2, +2.7] better |
| 54E selected | FactorCL | +0.6 [-0.0, +1.3] level | +1.2 [+0.6, +1.8] better | +1.0 [+0.4, +1.7] better | +0.6 [-0.0, +1.3] level |
| 54E selected | CoMM | +1.4 [+0.6, +2.3] better | +1.9 [+1.0, +2.7] better | +2.1 [+1.3, +2.9] better | +1.6 [+0.7, +2.5] better |
| 54E selected | P (plain) | -0.8 [-1.4, -0.3] worse | +0.5 [-0.1, +1.1] level | +0.5 [-0.1, +1.0] level | -0.8 [-1.4, -0.3] worse |

## UR-FUNNY, own pipeline: humor

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 63.2 | 62.9 | 63.6 | 63.6 (encoders + heads) |
| CLIP-style | 60.2 | 59.8 | 59.9 | 60.2 (encoders) |
| GMC | 59.3 | 59.9 | 59.3 | 59.3 (encoders + heads) |
| FactorCL | 63.4 | 62.9 | 63.3 | 62.9 (heads) |
| CoMM | 62.9 | 62.5 | 63.0 | 62.9 (encoders) |
| P (plain, no steering) | 63.7 | 63.1 | 63.5 | 63.5 (encoders + heads) |
| A1 centroid | 63.6 | 63.4 | 63.7 | 63.6 (encoders) |
| A1 selected | 63.6 | 63.9 | 63.9 | 63.6 (encoders) |
| 54E centroid | 63.7 | 62.9 | 64.1 | 64.1 (encoders + heads) |
| 54E selected | 63.6 | 64.0 | 63.8 | 63.6 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +0.4 [-0.8, +1.7] level | +1.0 [-0.4, +2.4] level | +0.3 [-1.0, +1.6] level | +0.0 [-1.3, +1.3] level |
| A1 selected | CLIP-style | +3.4 [+1.4, +5.4] better | +4.1 [+2.2, +6.3] better | +4.0 [+2.1, +5.9] better | +3.4 [+1.4, +5.4] better |
| A1 selected | GMC | +4.3 [+2.1, +6.7] better | +4.0 [+1.8, +6.3] better | +4.6 [+2.5, +6.7] better | +4.3 [+2.2, +6.6] better |
| A1 selected | FactorCL | +0.3 [-1.3, +2.0] level | +1.0 [-0.8, +2.9] level | +0.6 [-1.2, +2.5] level | +0.8 [-1.1, +2.6] level |
| A1 selected | CoMM | +0.7 [-0.8, +2.0] level | +1.4 [-0.2, +3.1] level | +0.9 [-0.7, +2.6] level | +0.7 [-0.8, +2.0] level |
| A1 selected | P (plain) | -0.1 [-1.1, +0.9] level | +0.8 [-0.5, +2.1] level | +0.4 [-1.0, +1.8] level | +0.2 [-1.0, +1.5] level |
| 54E selected | SimCLR | +0.4 [-0.7, +1.6] level | +1.1 [-0.2, +2.5] level | +0.2 [-1.1, +1.6] level | +0.0 [-1.2, +1.4] level |
| 54E selected | CLIP-style | +3.4 [+1.5, +5.3] better | +4.2 [+2.3, +6.3] better | +3.9 [+2.0, +5.8] better | +3.4 [+1.5, +5.3] better |
| 54E selected | GMC | +4.3 [+2.3, +6.4] better | +4.1 [+1.8, +6.2] better | +4.5 [+2.5, +6.6] better | +4.3 [+2.3, +6.4] better |
| 54E selected | FactorCL | +0.3 [-1.2, +2.0] level | +1.1 [-0.5, +2.9] level | +0.6 [-1.1, +2.2] level | +0.8 [-1.0, +2.6] level |
| 54E selected | CoMM | +0.7 [-0.7, +2.2] level | +1.4 [-0.2, +3.1] level | +0.8 [-0.8, +2.6] level | +0.7 [-0.7, +2.2] level |
| 54E selected | P (plain) | -0.1 [-1.2, +0.9] level | +0.9 [-0.4, +2.2] level | +0.4 [-1.0, +1.6] level | +0.2 [-1.1, +1.5] level |

## MOSEI non-neutral sentiment, CoMM pipeline: non-neutral sentiment

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 76.3 | 76.3 | 77.0 | 76.3 (encoders) |
| CLIP-style | 61.9 | 57.8 | 62.4 | 62.4 (encoders + heads) |
| GMC | 67.7 | 67.5 | 67.4 | 67.4 (encoders + heads) |
| CoMM | 75.4 | 75.0 | 75.4 | 75.4 (encoders) |
| P (plain, no steering) | 76.1 | 74.9 | 74.7 | 76.1 (encoders) |
| A1 centroid | 76.4 | 76.1 | 76.0 | 76.4 (encoders) |
| A1 selected | 76.5 | 76.2 | 76.6 | 76.6 (encoders + heads) |
| 54E centroid | 76.2 | 76.2 | 76.3 | 76.3 (encoders + heads) |
| 54E selected | 76.0 | 76.2 | 76.5 | 76.5 (encoders + heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +0.2 [-0.6, +1.0] level | -0.1 [-0.9, +0.7] level | -0.3 [-1.1, +0.4] level | +0.3 [-0.6, +1.2] level |
| A1 selected | CLIP-style | +14.7 [+12.8, +16.5] better | +18.4 [+16.7, +20.3] better | +14.2 [+12.4, +16.1] better | +14.2 [+12.4, +16.1] better |
| A1 selected | GMC | +8.8 [+7.1, +10.7] better | +8.8 [+7.1, +10.7] better | +9.2 [+7.6, +11.0] better | +9.2 [+7.6, +11.0] better |
| A1 selected | CoMM | +1.1 [+0.2, +2.1] better | +1.3 [+0.1, +2.4] better | +1.3 [+0.1, +2.4] better | +1.2 [+0.1, +2.3] better |
| A1 selected | P (plain) | +0.4 [-0.3, +1.2] level | +1.4 [+0.4, +2.3] better | +1.9 [+0.8, +3.0] better | +0.5 [-0.3, +1.4] level |
| 54E selected | SimCLR | -0.3 [-1.0, +0.5] level | -0.1 [-0.8, +0.6] level | -0.5 [-1.2, +0.3] level | +0.2 [-0.7, +1.0] level |
| 54E selected | CLIP-style | +14.2 [+12.6, +15.8] better | +18.4 [+16.7, +20.3] better | +14.1 [+12.3, +15.8] better | +14.1 [+12.3, +15.8] better |
| 54E selected | GMC | +8.4 [+6.8, +10.1] better | +8.8 [+7.1, +10.7] better | +9.1 [+7.5, +10.8] better | +9.1 [+7.5, +10.8] better |
| 54E selected | CoMM | +0.6 [-0.4, +1.7] level | +1.3 [+0.2, +2.4] better | +1.1 [-0.0, +2.2] level | +1.0 [-0.0, +2.1] level |
| 54E selected | P (plain) | -0.1 [-1.0, +0.9] level | +1.4 [+0.4, +2.4] better | +1.8 [+0.6, +2.9] better | +0.4 [-0.3, +1.3] level |

## MOSEI multitask, CoMM pipeline: mean of the six emotions

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 65.0 | 64.1 | 64.7 | 65.0 (encoders) |
| CLIP-style | 58.2 | 55.7 | 58.2 | 58.2 (encoders) |
| GMC | 61.9 | 61.6 | 61.9 | 61.9 (encoders + heads) |
| CoMM | 65.0 | 65.2 | 65.0 | 65.2 (heads) |
| P (plain, no steering) | 65.1 | 64.5 | 64.5 | 65.1 (encoders) |
| A1 centroid | 65.5 | 65.1 | 65.3 | 65.5 (encoders) |
| A1 selected | 65.2 | 64.9 | 64.9 | 65.2 (encoders) |
| 54E centroid | 64.9 | 65.2 | 65.3 | 64.9 (encoders) |
| 54E selected | 64.6 | 64.9 | 65.0 | 64.9 (heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +0.2 [-0.3, +0.7] level | +0.8 [+0.2, +1.4] better | +0.2 [-0.4, +0.8] level | +0.2 [-0.3, +0.7] level |
| A1 selected | CLIP-style | +7.0 [+6.0, +7.9] better | +9.2 [+8.0, +10.2] better | +6.7 [+5.6, +7.7] better | +7.0 [+6.0, +7.9] better |
| A1 selected | GMC | +3.3 [+2.3, +4.1] better | +3.4 [+2.4, +4.3] better | +3.0 [+2.1, +4.0] better | +3.3 [+2.4, +4.2] better |
| A1 selected | CoMM | +0.2 [-0.4, +0.8] level | -0.3 [-0.9, +0.2] level | -0.1 [-0.7, +0.4] level | -0.0 [-0.7, +0.5] level |
| A1 selected | P (plain) | +0.1 [-0.4, +0.7] level | +0.5 [-0.1, +1.1] level | +0.4 [-0.2, +1.0] level | +0.1 [-0.4, +0.7] level |
| 54E selected | SimCLR | -0.3 [-0.9, +0.2] level | +0.8 [+0.3, +1.3] better | +0.3 [-0.3, +0.9] level | -0.1 [-0.7, +0.5] level |
| 54E selected | CLIP-style | +6.4 [+5.5, +7.3] better | +9.2 [+8.0, +10.2] better | +6.8 [+5.8, +7.6] better | +6.7 [+5.7, +7.6] better |
| 54E selected | GMC | +2.7 [+1.8, +3.5] better | +3.3 [+2.4, +4.1] better | +3.1 [+2.3, +3.8] better | +3.0 [+2.2, +3.7] better |
| 54E selected | CoMM | -0.4 [-1.1, +0.4] level | -0.4 [-1.0, +0.2] level | -0.0 [-0.7, +0.6] level | -0.4 [-1.0, +0.2] level |
| 54E selected | P (plain) | -0.5 [-1.2, +0.3] level | +0.4 [-0.4, +1.2] level | +0.4 [-0.3, +1.2] level | -0.2 [-0.9, +0.5] level |

## UR-FUNNY, CoMM pipeline: humor

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 62.8 | 62.8 | 63.0 | 63.0 (encoders + heads) |
| CLIP-style | 59.8 | 58.0 | 59.2 | 59.2 (encoders + heads) |
| GMC | 58.7 | 58.5 | 58.6 | 58.7 (encoders) |
| CoMM | 63.9 | 63.0 | 63.6 | 63.0 (heads) |
| P (plain, no steering) | 62.8 | 62.5 | 62.6 | 62.8 (encoders) |
| A1 centroid | 63.3 | 63.2 | 63.7 | 63.3 (encoders) |
| A1 selected | 62.9 | 63.3 | 63.1 | 62.9 (encoders) |
| 54E centroid | 62.8 | 63.0 | 63.3 | 63.3 (encoders + heads) |
| 54E selected | 63.5 | 63.0 | 63.2 | 63.2 (encoders + heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +0.1 [-1.4, +1.7] level | +0.6 [-1.0, +2.2] level | +0.1 [-1.4, +1.7] level | -0.1 [-1.6, +1.5] level |
| A1 selected | CLIP-style | +3.2 [+0.9, +5.3] better | +5.3 [+3.0, +7.4] better | +4.0 [+1.8, +6.0] better | +3.8 [+1.6, +5.8] better |
| A1 selected | GMC | +4.2 [+2.0, +6.5] better | +4.8 [+2.6, +7.0] better | +4.6 [+2.4, +6.8] better | +4.2 [+2.0, +6.5] better |
| A1 selected | CoMM | -1.0 [-2.6, +0.4] level | +0.3 [-1.4, +2.1] level | -0.4 [-2.1, +1.0] level | -0.1 [-1.8, +1.7] level |
| A1 selected | P (plain) | +0.1 [-1.2, +1.4] level | +0.8 [-0.5, +2.3] level | +0.6 [-0.8, +1.9] level | +0.1 [-1.2, +1.4] level |
| 54E selected | SimCLR | +0.7 [-0.8, +2.2] level | +0.2 [-1.3, +1.6] level | +0.1 [-1.2, +1.7] level | +0.1 [-1.2, +1.7] level |
| 54E selected | CLIP-style | +3.7 [+1.1, +6.1] better | +4.9 [+2.3, +7.5] better | +4.0 [+1.5, +6.4] better | +4.0 [+1.5, +6.4] better |
| 54E selected | GMC | +4.8 [+2.4, +7.1] better | +4.5 [+2.1, +6.9] better | +4.6 [+2.2, +7.0] better | +4.4 [+2.1, +6.8] better |
| 54E selected | CoMM | -0.4 [-2.0, +1.2] level | -0.0 [-1.8, +1.7] level | -0.4 [-2.3, +1.3] level | +0.2 [-1.5, +1.9] level |
| 54E selected | P (plain) | +0.7 [-1.0, +2.5] level | +0.5 [-1.1, +2.1] level | +0.6 [-1.2, +2.4] level | +0.4 [-1.3, +2.0] level |

## MOSEI non-neutral sentiment, FactorCL pipeline: non-neutral sentiment

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 73.2 | 72.5 | 73.5 | 73.2 (encoders) |
| FactorCL | 69.4 | 68.6 | 68.9 | 69.4 (encoders) |
| P (plain, no steering) | 72.7 | 72.3 | 72.6 | 72.7 (encoders) |
| A1 centroid | 72.0 | 72.0 | 72.1 | 72.1 (encoders + heads) |
| A1 selected | 71.2 | 71.7 | 71.8 | 71.8 (encoders + heads) |
| 54E centroid | 70.5 | 70.4 | 70.7 | 70.5 (encoders) |
| 54E selected | 70.0 | 70.0 | 70.5 | 70.0 (heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -2.1 [-3.1, -1.1] level | -0.8 [-1.9, +0.2] level | -1.7 [-2.7, -0.8] level | -1.5 [-2.4, -0.5] level |
| A1 selected | FactorCL | +1.8 [+0.6, +3.1] level | +3.0 [+1.7, +4.5] better | +2.8 [+1.6, +4.1] better | +2.4 [+1.0, +3.8] better |
| A1 selected | P (plain) | -1.5 [-2.4, -0.7] level | -0.6 [-1.6, +0.2] level | -0.8 [-1.8, +0.1] level | -0.9 [-1.7, -0.1] level |
| 54E selected | SimCLR | -3.2 [-4.4, -2.2] worse | -2.4 [-3.7, -1.3] worse | -3.0 [-4.1, -2.0] worse | -3.2 [-4.4, -2.1] worse |
| 54E selected | FactorCL | +0.6 [-0.4, +1.8] level | +1.4 [+0.2, +2.7] better | +1.6 [+0.5, +2.7] better | +0.6 [-0.5, +1.8] level |
| 54E selected | P (plain) | -2.7 [-3.7, -1.6] worse | -2.2 [-3.5, -1.2] worse | -2.1 [-3.3, -1.0] worse | -2.7 [-3.7, -1.8] worse |

## MOSEI multitask, FactorCL pipeline: mean of the six emotions

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 64.3 | 64.0 | 64.4 | 64.3 (encoders) |
| FactorCL | 63.1 | 62.2 | 62.6 | 63.1 (encoders) |
| P (plain, no steering) | 64.2 | 63.8 | 63.7 | 64.2 (encoders) |
| A1 centroid | 64.5 | 64.3 | 64.3 | 64.3 (heads) |
| A1 selected | 64.9 | 64.3 | 64.1 | 64.1 (encoders + heads) |
| 54E centroid | 63.8 | 63.7 | 63.8 | 63.8 (encoders + heads) |
| 54E selected | 63.6 | 63.4 | 63.4 | 63.6 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +0.6 [+0.1, +1.2] level | +0.3 [-0.2, +1.0] level | -0.2 [-0.8, +0.3] level | -0.1 [-0.7, +0.5] level |
| A1 selected | FactorCL | +1.8 [+1.2, +2.4] better | +2.1 [+1.3, +3.0] better | +1.5 [+0.8, +2.3] better | +1.0 [+0.3, +1.8] better |
| A1 selected | P (plain) | +0.7 [+0.2, +1.3] better | +0.5 [-0.0, +1.1] level | +0.4 [-0.2, +1.0] level | -0.0 [-0.6, +0.6] level |
| 54E selected | SimCLR | -0.6 [-1.2, -0.0] level | -0.5 [-1.1, +0.1] level | -1.0 [-1.5, -0.4] worse | -0.6 [-1.2, -0.0] level |
| 54E selected | FactorCL | +0.5 [-0.1, +1.1] level | +1.3 [+0.5, +2.1] better | +0.8 [+0.1, +1.4] better | +0.5 [-0.1, +1.1] level |
| 54E selected | P (plain) | -0.5 [-1.0, -0.0] worse | -0.4 [-1.0, +0.2] level | -0.3 [-0.9, +0.3] level | -0.5 [-1.0, -0.0] worse |

## UR-FUNNY, FactorCL pipeline: humor

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 60.6 | 59.6 | 60.0 | 60.6 (encoders) |
| FactorCL | 61.2 | 60.8 | 61.0 | 61.2 (encoders) |
| P (plain, no steering) | 60.2 | 60.7 | 60.2 | 60.2 (encoders) |
| A1 centroid | 60.2 | 59.9 | 60.4 | 60.2 (encoders) |
| A1 selected | 60.2 | 60.2 | 59.1 | 60.2 (encoders) |
| 54E centroid | 59.9 | 60.9 | 60.3 | 60.3 (encoders + heads) |
| 54E selected | 60.5 | 60.5 | 59.8 | 60.5 (heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -0.3 [-1.7, +1.1] level | +0.5 [-1.1, +2.0] level | -0.9 [-2.5, +0.8] level | -0.3 [-1.7, +1.1] level |
| A1 selected | FactorCL | -1.0 [-2.7, +0.8] level | -0.7 [-2.4, +1.1] level | -1.9 [-3.7, -0.3] level | -1.0 [-2.7, +0.8] level |
| A1 selected | P (plain) | +0.1 [-1.3, +1.4] level | -0.6 [-2.0, +0.8] level | -1.1 [-2.8, +0.4] level | +0.1 [-1.3, +1.4] level |
| 54E selected | SimCLR | -0.1 [-1.4, +1.3] level | +0.8 [-0.8, +2.3] level | -0.1 [-1.6, +1.3] level | -0.1 [-1.6, +1.5] level |
| 54E selected | FactorCL | -0.8 [-2.6, +0.9] level | -0.4 [-2.3, +1.5] level | -1.2 [-3.0, +0.5] level | -0.8 [-2.7, +1.2] level |
| 54E selected | P (plain) | +0.3 [-1.2, +1.7] level | -0.3 [-1.9, +1.3] level | -0.4 [-2.1, +1.2] level | +0.3 [-1.3, +1.8] level |
