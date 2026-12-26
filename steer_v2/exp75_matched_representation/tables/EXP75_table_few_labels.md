# Exp75: the same representation for every method, 5-10 % of the labels

Mean of three seeds. Heads: trained heads only (SimCLR: u1, u2; FactorCL: its projections; CoMM: its projection head). Encoders of CoMM = its fused output. Selected: preference chosen on two seeds, scored on the third. Best format: chosen by the selection score. A dash: not available.

## TriFeature: shape

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 79.0 | – | – | 79.0 (encoders) |
| CLIP-style | 100.0 | – | – | 100.0 (encoders) |
| GMC | 95.9 | – | – | 95.9 (encoders) |
| FactorCL | 99.1 | – | – | 99.1 (encoders) |
| CoMM | 90.4 | – | – | 90.4 (encoders) |
| P (plain, no steering) | 94.9 | 100.0 | 99.7 | 100.0 (heads) |
| A1 centroid | 94.5 | 100.0 | 99.6 | 100.0 (heads) |
| A1 selected | 97.9 | 100.0 | 99.9 | 100.0 (heads) |
| 54E centroid | 87.3 | 98.9 | 96.9 | 98.9 (heads) |
| 54E selected | 100.0 | 100.0 | 100.0 | 100.0 (encoders) |
| Exp70 centroid | 94.7 | 96.7 | 96.2 | 96.7 (heads) |
| Exp70 selected | 99.4 | 99.6 | 99.6 | 99.6 (heads) |
| Exp71 centroid | 99.7 | 99.5 | 99.7 | 99.7 (encoders) |
| Exp71 selected | 100.0 | 100.0 | 100.0 | 100.0 (heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +18.9 [+18.0, +19.8] better | – | – | +21.0 [+20.1, +22.0] better |
| A1 selected | CLIP-style | -2.1 [-2.3, -1.9] worse | – | – | +0.0 [-0.0, +0.0] level |
| A1 selected | GMC | +1.9 [+1.6, +2.2] better | – | – | +4.0 [+3.7, +4.4] better |
| A1 selected | FactorCL | -1.2 [-1.4, -1.0] worse | – | – | +0.9 [+0.7, +1.1] better |
| A1 selected | CoMM | +7.5 [+7.1, +7.9] better | – | – | +9.6 [+9.1, +10.1] better |
| A1 selected | P (plain) | +3.0 [+2.7, +3.2] better | +0.0 [+0.0, +0.0] better | +0.2 [+0.2, +0.3] better | +0.0 [+0.0, +0.0] better |
| 54E selected | SimCLR | +21.0 [+20.1, +22.0] better | – | – | +21.0 [+20.1, +22.0] better |
| 54E selected | CLIP-style | +0.0 [-0.0, +0.0] level | – | – | +0.0 [-0.0, +0.0] level |
| 54E selected | GMC | +4.0 [+3.7, +4.4] better | – | – | +4.0 [+3.7, +4.4] better |
| 54E selected | FactorCL | +0.9 [+0.7, +1.1] better | – | – | +0.9 [+0.7, +1.1] better |
| 54E selected | CoMM | +9.6 [+9.1, +10.1] better | – | – | +9.6 [+9.1, +10.1] better |
| 54E selected | P (plain) | +5.1 [+4.7, +5.4] better | +0.0 [+0.0, +0.1] better | +0.3 [+0.2, +0.4] better | +0.0 [-0.0, +0.1] level |
| Exp70 selected | SimCLR | +20.3 [+19.5, +21.3] better | – | – | +20.6 [+19.7, +21.5] better |
| Exp70 selected | CLIP-style | -0.6 [-0.7, -0.5] worse | – | – | -0.4 [-0.5, -0.3] worse |
| Exp70 selected | GMC | +3.4 [+3.1, +3.8] better | – | – | +3.6 [+3.3, +4.0] better |
| Exp70 selected | FactorCL | +0.3 [+0.1, +0.5] level | – | – | +0.5 [+0.3, +0.7] level |
| Exp70 selected | CoMM | +9.0 [+8.5, +9.5] better | – | – | +9.2 [+8.7, +9.7] better |
| Exp70 selected | P (plain) | +4.4 [+4.1, +4.8] better | -0.4 [-0.5, -0.3] worse | -0.0 [-0.1, +0.0] level | -0.4 [-0.5, -0.3] worse |
| Exp71 selected | SimCLR | +21.0 [+20.1, +22.0] better | – | – | +21.0 [+20.1, +22.0] better |
| Exp71 selected | CLIP-style | +0.0 [-0.0, +0.0] level | – | – | +0.0 [-0.0, +0.0] level |
| Exp71 selected | GMC | +4.0 [+3.7, +4.4] better | – | – | +4.0 [+3.7, +4.4] better |
| Exp71 selected | FactorCL | +0.9 [+0.7, +1.1] better | – | – | +0.9 [+0.7, +1.1] better |
| Exp71 selected | CoMM | +9.6 [+9.1, +10.1] better | – | – | +9.6 [+9.1, +10.1] better |
| Exp71 selected | P (plain) | +5.1 [+4.7, +5.4] better | +0.0 [+0.0, +0.1] better | +0.3 [+0.3, +0.4] better | +0.0 [+0.0, +0.1] better |

## TriFeature: deformation

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 25.5 | – | – | 25.5 (encoders) |
| CLIP-style | 20.3 | – | – | 20.3 (encoders) |
| GMC | 14.7 | – | – | 14.7 (encoders) |
| FactorCL | 23.1 | – | – | 23.1 (encoders) |
| CoMM | 25.4 | – | – | 25.4 (encoders) |
| P (plain, no steering) | 42.9 | 55.8 | 54.9 | 55.8 (heads) |
| A1 centroid | 43.6 | 57.3 | 55.8 | 57.3 (heads) |
| A1 selected | 44.2 | 57.8 | 56.1 | 57.8 (heads) |
| 54E centroid | 45.2 | 57.0 | 55.1 | 57.0 (heads) |
| 54E selected | 49.7 | 62.5 | 61.1 | 62.5 (heads) |
| Exp70 centroid | 35.1 | 39.9 | 40.4 | 40.4 (encoders + heads) |
| Exp70 selected | 42.1 | 57.2 | 54.7 | 57.2 (heads) |
| Exp71 centroid | 43.2 | 55.4 | 56.3 | 55.4 (heads) |
| Exp71 selected | 44.3 | 56.8 | 57.3 | 57.3 (encoders + heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +18.7 [+18.1, +19.3] better | – | – | +32.3 [+31.4, +33.2] better |
| A1 selected | CLIP-style | +24.0 [+23.1, +24.8] better | – | – | +37.6 [+36.5, +38.6] better |
| A1 selected | GMC | +29.6 [+28.7, +30.4] better | – | – | +43.2 [+42.1, +44.1] better |
| A1 selected | FactorCL | +21.2 [+20.4, +21.9] better | – | – | +34.8 [+33.8, +35.6] better |
| A1 selected | CoMM | +18.8 [+18.1, +19.4] better | – | – | +32.4 [+31.5, +33.3] better |
| A1 selected | P (plain) | +1.3 [+0.9, +1.6] better | +2.0 [+1.6, +2.5] better | +1.2 [+0.9, +1.5] level | +2.0 [+1.6, +2.5] better |
| 54E selected | SimCLR | +24.2 [+23.4, +25.0] better | – | – | +37.0 [+36.1, +38.0] better |
| 54E selected | CLIP-style | +29.4 [+28.5, +30.3] better | – | – | +42.3 [+41.3, +43.2] better |
| 54E selected | GMC | +35.0 [+34.1, +36.0] better | – | – | +47.9 [+46.9, +48.9] better |
| 54E selected | FactorCL | +26.7 [+25.8, +27.5] better | – | – | +39.5 [+38.5, +40.4] better |
| 54E selected | CoMM | +24.3 [+23.4, +25.1] better | – | – | +37.1 [+36.2, +38.0] better |
| 54E selected | P (plain) | +6.8 [+6.2, +7.4] better | +6.7 [+6.1, +7.3] better | +6.2 [+5.7, +6.8] better | +6.7 [+6.1, +7.3] better |
| Exp70 selected | SimCLR | +16.6 [+15.9, +17.2] better | – | – | +31.7 [+30.8, +32.6] better |
| Exp70 selected | CLIP-style | +21.8 [+20.9, +22.6] better | – | – | +36.9 [+35.9, +37.9] better |
| Exp70 selected | GMC | +27.4 [+26.5, +28.3] better | – | – | +42.5 [+41.5, +43.5] better |
| Exp70 selected | FactorCL | +19.0 [+18.2, +19.8] better | – | – | +34.1 [+33.2, +35.0] better |
| Exp70 selected | CoMM | +16.6 [+16.0, +17.3] better | – | – | +31.8 [+30.9, +32.6] better |
| Exp70 selected | P (plain) | -0.9 [-1.3, -0.3] level | +1.4 [+0.8, +2.0] better | -0.2 [-0.7, +0.3] level | +1.4 [+0.8, +2.0] better |
| Exp71 selected | SimCLR | +18.8 [+18.1, +19.4] better | – | – | +31.8 [+30.8, +32.6] better |
| Exp71 selected | CLIP-style | +24.0 [+23.1, +24.8] better | – | – | +37.0 [+35.9, +38.0] better |
| Exp71 selected | GMC | +29.6 [+28.7, +30.4] better | – | – | +42.6 [+41.5, +43.5] better |
| Exp71 selected | FactorCL | +21.2 [+20.5, +21.9] better | – | – | +34.2 [+33.3, +35.0] better |
| Exp71 selected | CoMM | +18.8 [+18.1, +19.5] better | – | – | +31.8 [+31.0, +32.6] better |
| Exp71 selected | P (plain) | +1.3 [+0.9, +1.7] better | +1.0 [+0.6, +1.5] level | +2.4 [+2.0, +2.8] better | +1.4 [+0.9, +2.0] better |

## TriFeature: texture

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 45.9 | – | – | 45.9 (encoders) |
| CLIP-style | 10.0 | – | – | 10.0 (encoders) |
| GMC | 17.6 | – | – | 17.6 (encoders) |
| FactorCL | 45.0 | – | – | 45.0 (encoders) |
| CoMM | 39.6 | – | – | 39.6 (encoders) |
| P (plain, no steering) | 40.6 | 29.2 | 41.2 | 41.2 (encoders + heads) |
| A1 centroid | 42.5 | 30.7 | 43.2 | 43.2 (encoders + heads) |
| A1 selected | 44.0 | 33.3 | 45.0 | 45.0 (encoders + heads) |
| 54E centroid | 42.2 | 32.4 | 42.2 | 42.2 (encoders + heads) |
| 54E selected | 55.0 | 47.3 | 53.2 | 55.0 (encoders) |
| Exp70 centroid | 30.9 | 23.7 | 28.0 | 30.9 (encoders) |
| Exp70 selected | 51.0 | 48.5 | 53.1 | 53.1 (encoders + heads) |
| Exp71 centroid | 35.4 | 26.0 | 37.4 | 37.4 (encoders + heads) |
| Exp71 selected | 38.3 | 29.3 | 40.7 | 40.7 (encoders + heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -2.0 [-2.5, -1.5] level | – | – | -0.9 [-1.5, -0.4] level |
| A1 selected | CLIP-style | +34.0 [+33.2, +34.8] better | – | – | +35.1 [+34.2, +35.9] better |
| A1 selected | GMC | +26.4 [+25.6, +27.3] better | – | – | +27.5 [+26.7, +28.3] better |
| A1 selected | FactorCL | -1.0 [-1.6, -0.4] level | – | – | +0.0 [-0.5, +0.6] level |
| A1 selected | CoMM | +4.4 [+3.9, +5.0] better | – | – | +5.5 [+5.0, +6.1] better |
| A1 selected | P (plain) | +3.4 [+3.0, +3.8] better | +4.1 [+3.7, +4.5] better | +3.9 [+3.4, +4.3] better | +3.9 [+3.4, +4.3] better |
| 54E selected | SimCLR | +9.1 [+8.4, +9.8] better | – | – | +9.1 [+8.4, +9.8] better |
| 54E selected | CLIP-style | +45.1 [+44.1, +45.9] better | – | – | +45.1 [+44.1, +45.9] better |
| 54E selected | GMC | +37.5 [+36.5, +38.5] better | – | – | +37.5 [+36.5, +38.5] better |
| 54E selected | FactorCL | +10.0 [+9.3, +10.7] better | – | – | +10.0 [+9.3, +10.7] better |
| 54E selected | CoMM | +15.5 [+14.7, +16.2] better | – | – | +15.5 [+14.7, +16.2] better |
| 54E selected | P (plain) | +14.5 [+13.7, +15.2] better | +18.2 [+17.5, +18.8] better | +12.0 [+11.3, +12.5] better | +13.9 [+13.1, +14.5] better |
| Exp70 selected | SimCLR | +5.1 [+4.5, +5.7] better | – | – | +7.1 [+6.4, +7.8] better |
| Exp70 selected | CLIP-style | +41.0 [+40.1, +41.9] better | – | – | +43.1 [+42.2, +44.0] better |
| Exp70 selected | GMC | +33.4 [+32.6, +34.4] better | – | – | +35.5 [+34.5, +36.5] better |
| Exp70 selected | FactorCL | +6.0 [+5.3, +6.7] better | – | – | +8.0 [+7.4, +8.7] better |
| Exp70 selected | CoMM | +11.5 [+10.9, +12.2] better | – | – | +13.5 [+12.8, +14.2] better |
| Exp70 selected | P (plain) | +10.5 [+9.9, +11.1] better | +19.3 [+18.6, +20.0] better | +11.9 [+11.2, +12.5] better | +11.9 [+11.2, +12.5] better |
| Exp71 selected | SimCLR | -7.6 [-8.2, -7.1] worse | – | – | -5.2 [-5.8, -4.6] worse |
| Exp71 selected | CLIP-style | +28.3 [+27.6, +29.0] better | – | – | +30.7 [+29.9, +31.5] better |
| Exp71 selected | GMC | +20.7 [+20.0, +21.5] better | – | – | +23.1 [+22.4, +23.9] better |
| Exp71 selected | FactorCL | -6.7 [-7.3, -6.1] worse | – | – | -4.3 [-4.8, -3.7] worse |
| Exp71 selected | CoMM | -1.2 [-1.8, -0.7] level | – | – | +1.2 [+0.6, +1.8] level |
| Exp71 selected | P (plain) | -2.2 [-2.7, -1.7] worse | +0.2 [-0.3, +0.7] level | -0.5 [-0.9, +0.0] level | -0.5 [-0.9, +0.0] level |

## MM-IMDb: mean over genres

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 55.2 | 51.0 | 55.1 | 55.2 (encoders) |
| CLIP-style | 55.6 | 51.6 | 55.7 | 55.7 (encoders + heads) |
| GMC | 53.9 | 53.9 | 54.0 | 53.9 (heads) |
| FactorCL | 55.4 | 50.9 | 52.9 | 55.4 (encoders) |
| CoMM | 55.3 | 54.1 | 55.8 | 55.8 (encoders + heads) |
| P (plain, no steering) | 55.4 | 53.9 | 55.6 | 55.6 (encoders + heads) |
| A1 centroid | 55.6 | 54.2 | 55.9 | 55.9 (encoders + heads) |
| A1 selected | 56.2 | 55.3 | 56.7 | 56.7 (encoders + heads) |
| 54E centroid | 51.1 | 54.5 | 53.4 | 54.5 (heads) |
| 54E selected | 54.1 | 55.1 | 54.9 | 55.1 (heads) |
| Exp70 centroid | 53.7 | 53.1 | 54.1 | 54.1 (encoders + heads) |
| Exp70 selected | 54.5 | 54.0 | 54.9 | 54.9 (encoders + heads) |
| Exp71 centroid | 53.9 | 52.5 | 55.2 | 55.2 (encoders + heads) |
| Exp71 selected | 54.0 | 53.3 | 55.5 | 55.5 (encoders + heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +1.0 [+0.4, +1.5] better | +4.3 [+3.4, +5.2] better | +1.6 [+0.9, +2.1] better | +1.4 [+0.8, +2.1] better |
| A1 selected | CLIP-style | +0.6 [-0.1, +1.5] level | +3.7 [+2.6, +5.0] better | +1.0 [+0.3, +1.9] better | +1.0 [+0.3, +1.9] better |
| A1 selected | GMC | +2.3 [+1.1, +3.7] better | +1.5 [+0.2, +2.7] better | +2.6 [+1.4, +4.1] better | +2.8 [+1.3, +4.4] better |
| A1 selected | FactorCL | +0.8 [-0.0, +1.7] level | +4.5 [+3.1, +6.0] better | +3.8 [+2.6, +5.1] better | +1.3 [+0.5, +2.2] better |
| A1 selected | CoMM | +0.9 [+0.1, +1.7] better | +1.2 [+0.3, +2.3] better | +0.9 [+0.1, +1.8] better | +0.9 [+0.1, +1.8] better |
| A1 selected | P (plain) | +0.8 [+0.4, +1.4] better | +1.5 [+1.0, +2.0] better | +1.1 [+0.6, +1.7] better | +1.1 [+0.6, +1.7] better |
| 54E selected | SimCLR | -1.1 [-1.7, -0.5] worse | +4.1 [+3.2, +5.0] better | -0.2 [-0.7, +0.3] level | -0.1 [-1.3, +0.8] level |
| 54E selected | CLIP-style | -1.5 [-2.5, -0.4] worse | +3.5 [+2.5, +4.7] better | -0.7 [-1.6, +0.3] level | -0.5 [-0.9, -0.1] worse |
| 54E selected | GMC | +0.3 [-0.9, +1.5] level | +1.3 [+0.2, +2.3] better | +0.9 [-0.3, +2.1] level | +1.3 [+0.2, +2.3] better |
| 54E selected | FactorCL | -1.2 [-2.0, -0.4] worse | +4.3 [+2.8, +5.9] better | +2.0 [+0.9, +3.3] better | -0.3 [-1.1, +0.6] level |
| 54E selected | CoMM | -1.1 [-1.8, -0.5] worse | +1.0 [+0.3, +1.9] better | -0.8 [-1.5, -0.1] worse | -0.6 [-1.1, -0.3] worse |
| 54E selected | P (plain) | -1.2 [-2.1, -0.4] worse | +1.3 [+0.8, +1.8] better | -0.6 [-1.4, +0.1] level | -0.5 [-0.9, -0.0] worse |
| Exp70 selected | SimCLR | -0.7 [-1.4, -0.1] worse | +3.0 [+2.2, +3.9] better | -0.3 [-0.9, +0.4] level | -0.4 [-1.0, +0.3] level |
| Exp70 selected | CLIP-style | -1.1 [-2.3, +0.2] level | +2.4 [+1.2, +3.8] better | -0.8 [-1.9, +0.5] level | -0.8 [-1.9, +0.5] level |
| Exp70 selected | GMC | +0.7 [-0.5, +1.9] level | +0.2 [-1.0, +1.3] level | +0.8 [-0.3, +2.1] level | +1.0 [-0.3, +2.5] level |
| Exp70 selected | FactorCL | -0.9 [-2.1, +0.5] level | +3.2 [+1.7, +4.8] better | +1.9 [+0.5, +3.6] better | -0.5 [-1.7, +0.8] level |
| Exp70 selected | CoMM | -0.7 [-1.6, +0.2] level | -0.1 [-1.1, +1.0] level | -0.9 [-1.9, +0.2] level | -0.9 [-1.9, +0.2] level |
| Exp70 selected | P (plain) | -0.8 [-1.8, +0.2] level | +0.2 [-0.5, +0.9] level | -0.7 [-1.7, +0.3] level | -0.7 [-1.7, +0.3] level |
| Exp71 selected | SimCLR | -1.2 [-1.9, -0.2] worse | +2.3 [+1.4, +3.1] better | +0.4 [-0.2, +1.2] level | +0.3 [-0.3, +1.0] level |
| Exp71 selected | CLIP-style | -1.6 [-3.0, +0.1] level | +1.7 [+0.7, +2.9] better | -0.1 [-1.3, +1.3] level | -0.1 [-1.3, +1.3] level |
| Exp71 selected | GMC | +0.2 [-1.3, +2.0] level | -0.6 [-1.7, +0.6] level | +1.5 [+0.2, +3.0] better | +1.7 [+0.2, +3.4] better |
| Exp71 selected | FactorCL | -1.3 [-2.7, +0.3] level | +2.4 [+1.2, +3.9] better | +2.6 [+1.2, +4.2] better | +0.1 [-0.9, +1.5] level |
| Exp71 selected | CoMM | -1.2 [-2.4, +0.2] level | -0.8 [-1.7, +0.2] level | -0.2 [-1.3, +1.1] level | -0.2 [-1.3, +1.1] level |
| Exp71 selected | P (plain) | -1.3 [-2.6, +0.1] level | -0.6 [-1.2, +0.1] level | -0.1 [-1.1, +1.1] level | -0.1 [-1.1, +1.1] level |

## AV-MNIST: digit

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 61.7 | 46.5 | 61.5 | 61.7 (encoders) |
| CLIP-style | 69.2 | 70.1 | 70.4 | 70.4 (encoders + heads) |
| GMC | 63.0 | 59.0 | 63.1 | 63.1 (encoders + heads) |
| FactorCL | 66.2 | 68.0 | 67.5 | 68.0 (heads) |
| CoMM | 63.2 | – | – | 63.2 (encoders) |
| P (plain, no steering) | 65.5 | 68.2 | 68.1 | 68.2 (heads) |
| A1 centroid | 65.8 | 68.3 | 68.2 | 68.3 (heads) |
| A1 selected | 66.3 | 68.5 | 68.3 | 68.5 (heads) |
| 54E centroid | 66.0 | 68.0 | 68.0 | 68.0 (heads) |
| 54E selected | 67.5 | 68.3 | 68.4 | 68.4 (encoders + heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +4.6 [+4.2, +4.9] better | +21.9 [+21.3, +22.5] better | +6.8 [+6.4, +7.3] better | +6.7 [+6.3, +7.2] better |
| A1 selected | CLIP-style | -2.9 [-3.2, -2.5] worse | -1.6 [-2.0, -1.3] worse | -2.1 [-2.4, -1.8] worse | -1.9 [-2.2, -1.6] worse |
| A1 selected | GMC | +3.3 [+2.8, +3.8] better | +9.4 [+8.9, +10.0] better | +5.2 [+4.7, +5.7] better | +5.4 [+4.9, +5.8] better |
| A1 selected | FactorCL | +0.1 [-0.3, +0.4] level | +0.5 [+0.1, +0.9] better | +0.8 [+0.4, +1.2] better | +0.5 [+0.1, +0.9] better |
| A1 selected | CoMM | +3.1 [+2.6, +3.5] better | – | – | +5.2 [+4.8, +5.7] better |
| A1 selected | P (plain) | +0.8 [+0.5, +1.0] better | +0.3 [+0.0, +0.5] better | +0.2 [+0.0, +0.5] better | +0.3 [+0.0, +0.5] better |
| 54E selected | SimCLR | +5.7 [+5.3, +6.2] better | +21.7 [+21.1, +22.3] better | +6.9 [+6.4, +7.4] better | +6.7 [+6.2, +7.1] better |
| 54E selected | CLIP-style | -1.7 [-2.0, -1.4] worse | -1.8 [-2.2, -1.4] worse | -2.0 [-2.3, -1.6] worse | -2.0 [-2.3, -1.6] worse |
| 54E selected | GMC | +4.5 [+4.0, +4.9] better | +9.3 [+8.7, +9.8] better | +5.3 [+4.8, +5.7] better | +5.3 [+4.8, +5.7] better |
| 54E selected | FactorCL | +1.3 [+0.8, +1.7] better | +0.3 [-0.1, +0.7] level | +0.9 [+0.4, +1.3] better | +0.4 [-0.0, +0.8] level |
| 54E selected | CoMM | +4.3 [+3.8, +4.8] better | – | – | +5.2 [+4.7, +5.6] better |
| 54E selected | P (plain) | +1.9 [+1.6, +2.3] better | +0.1 [-0.2, +0.4] level | +0.3 [+0.0, +0.6] better | +0.2 [-0.1, +0.5] level |

## MOSEI non-neutral sentiment, own pipeline: non-neutral sentiment

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 74.6 | 73.9 | 74.0 | 74.6 (encoders) |
| CLIP-style | 71.1 | 69.9 | 69.8 | 71.1 (encoders) |
| GMC | 69.7 | 68.0 | 69.5 | 69.7 (encoders) |
| FactorCL | 72.3 | 71.6 | 71.7 | 72.3 (encoders) |
| CoMM | 70.0 | 68.1 | 68.8 | 70.0 (encoders) |
| P (plain, no steering) | 74.1 | 72.1 | 72.2 | 72.1 (heads) |
| A1 centroid | 73.7 | 72.3 | 72.3 | 73.7 (encoders) |
| A1 selected | 73.7 | 72.2 | 72.4 | 73.7 (encoders) |
| 54E centroid | 71.1 | 72.6 | 72.1 | 72.6 (heads) |
| 54E selected | 70.0 | 72.3 | 71.3 | 70.0 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -0.9 [-1.3, -0.4] worse | -1.7 [-2.6, -0.8] worse | -1.6 [-2.4, -0.8] worse | -0.9 [-1.3, -0.4] worse |
| A1 selected | CLIP-style | +2.6 [+1.8, +3.5] better | +2.3 [+1.4, +3.2] better | +2.6 [+1.8, +3.4] better | +2.6 [+1.8, +3.5] better |
| A1 selected | GMC | +4.0 [+3.0, +5.0] better | +4.2 [+3.1, +5.2] better | +2.9 [+2.1, +3.8] better | +4.0 [+3.0, +5.0] better |
| A1 selected | FactorCL | +1.4 [+0.8, +2.0] better | +0.7 [-0.2, +1.8] level | +0.7 [-0.1, +1.6] level | +1.4 [+0.8, +2.0] better |
| A1 selected | CoMM | +3.7 [+2.6, +5.0] better | +4.1 [+3.0, +5.2] better | +3.6 [+2.4, +4.7] better | +3.7 [+2.6, +5.0] better |
| A1 selected | P (plain) | -0.4 [-0.7, +0.0] level | +0.2 [-0.4, +0.8] level | +0.2 [-0.3, +0.7] level | +1.7 [+0.9, +2.5] better |
| 54E selected | SimCLR | -4.6 [-5.7, -3.4] worse | -1.6 [-2.5, -0.6] level | -2.7 [-3.7, -1.6] worse | -4.6 [-5.7, -3.4] worse |
| 54E selected | CLIP-style | -1.1 [-2.1, +0.1] level | +2.4 [+1.6, +3.2] better | +1.5 [+0.7, +2.4] better | -1.1 [-2.1, +0.1] level |
| 54E selected | GMC | +0.3 [-0.7, +1.4] level | +4.3 [+3.3, +5.3] better | +1.9 [+1.0, +2.7] better | +0.3 [-0.7, +1.4] level |
| 54E selected | FactorCL | -2.3 [-3.4, -1.2] worse | +0.8 [-0.2, +1.8] level | -0.3 [-1.3, +0.7] level | -2.3 [-3.4, -1.2] worse |
| 54E selected | CoMM | +0.0 [-1.1, +1.2] level | +4.2 [+3.1, +5.4] better | +2.5 [+1.4, +3.7] better | +0.0 [-1.1, +1.2] level |
| 54E selected | P (plain) | -4.1 [-5.1, -3.0] worse | +0.3 [-0.4, +1.0] level | -0.9 [-1.6, -0.1] worse | -2.0 [-2.9, -1.2] worse |

## MOSEI multitask, own pipeline: mean of the six emotions

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 61.2 | 60.1 | 60.1 | 61.2 (encoders) |
| CLIP-style | 60.2 | 58.9 | 59.0 | 58.9 (heads) |
| GMC | 58.1 | 58.2 | 57.8 | 57.8 (encoders + heads) |
| FactorCL | 60.6 | 59.6 | 59.5 | 60.6 (encoders) |
| CoMM | 59.8 | 57.8 | 57.9 | 59.8 (encoders) |
| P (plain, no steering) | 61.4 | 59.1 | 59.3 | 61.4 (encoders) |
| A1 centroid | 61.1 | 59.3 | 59.3 | 61.1 (encoders) |
| A1 selected | 61.2 | 59.3 | 59.5 | 61.2 (encoders) |
| 54E centroid | 59.6 | 59.4 | 59.0 | 59.6 (encoders) |
| 54E selected | 59.1 | 59.2 | 58.8 | 59.1 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +0.0 [-0.3, +0.3] level | -0.8 [-1.3, -0.3] worse | -0.6 [-1.0, -0.2] worse | +0.0 [-0.3, +0.3] level |
| A1 selected | CLIP-style | +1.1 [+0.5, +1.6] better | +0.4 [-0.1, +1.0] level | +0.5 [-0.0, +1.0] level | +2.4 [+1.7, +3.1] better |
| A1 selected | GMC | +3.2 [+2.7, +3.7] better | +1.1 [+0.5, +1.7] better | +1.7 [+1.2, +2.1] better | +3.4 [+2.9, +3.9] better |
| A1 selected | FactorCL | +0.6 [+0.1, +1.0] better | -0.3 [-0.7, +0.2] level | -0.0 [-0.4, +0.4] level | +0.6 [+0.1, +1.0] better |
| A1 selected | CoMM | +1.4 [+0.9, +2.0] better | +1.5 [+1.1, +1.9] better | +1.6 [+1.2, +2.0] better | +1.4 [+0.9, +2.0] better |
| A1 selected | P (plain) | -0.1 [-0.4, +0.1] level | +0.3 [-0.0, +0.5] level | +0.2 [-0.1, +0.5] level | -0.1 [-0.4, +0.1] level |
| 54E selected | SimCLR | -2.1 [-2.7, -1.5] worse | -0.9 [-1.4, -0.3] worse | -1.4 [-1.9, -0.8] worse | -2.1 [-2.7, -1.5] worse |
| 54E selected | CLIP-style | -1.1 [-1.6, -0.5] worse | +0.4 [-0.2, +0.9] level | -0.3 [-0.8, +0.2] level | +0.3 [-0.3, +0.8] level |
| 54E selected | GMC | +1.1 [+0.5, +1.6] better | +1.0 [+0.4, +1.6] better | +0.9 [+0.4, +1.4] better | +1.3 [+0.8, +1.8] better |
| 54E selected | FactorCL | -1.5 [-2.0, -0.9] worse | -0.4 [-0.8, +0.1] level | -0.8 [-1.2, -0.3] worse | -1.5 [-2.0, -0.9] worse |
| 54E selected | CoMM | -0.7 [-1.2, -0.2] worse | +1.4 [+0.9, +1.9] better | +0.8 [+0.4, +1.2] better | -0.7 [-1.2, -0.2] worse |
| 54E selected | P (plain) | -2.2 [-2.8, -1.7] worse | +0.2 [-0.2, +0.5] level | -0.5 [-0.9, -0.1] worse | -2.2 [-2.8, -1.7] worse |

## UR-FUNNY, own pipeline: humor

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 60.8 | 61.0 | 60.9 | 60.8 (encoders) |
| CLIP-style | 58.5 | 58.1 | 58.3 | 58.5 (encoders) |
| GMC | 57.0 | 56.9 | 56.9 | 57.0 (encoders) |
| FactorCL | 61.0 | 60.6 | 60.8 | 61.0 (encoders) |
| CoMM | 60.9 | 59.0 | 58.6 | 60.9 (encoders) |
| P (plain, no steering) | 61.2 | 60.8 | 60.6 | 61.2 (encoders) |
| A1 centroid | 60.8 | 61.1 | 60.6 | 60.8 (encoders) |
| A1 selected | 60.7 | 60.8 | 60.6 | 60.7 (encoders) |
| 54E centroid | 60.7 | 61.0 | 60.7 | 60.7 (encoders) |
| 54E selected | 60.6 | 61.1 | 60.9 | 60.6 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -0.1 [-0.7, +0.5] level | -0.2 [-0.9, +0.4] level | -0.3 [-0.9, +0.3] level | -0.1 [-0.7, +0.5] level |
| A1 selected | CLIP-style | +2.2 [+0.7, +3.8] better | +2.7 [+1.2, +4.2] better | +2.3 [+0.8, +3.8] better | +2.2 [+0.7, +3.8] better |
| A1 selected | GMC | +3.7 [+2.3, +5.1] better | +3.9 [+2.4, +5.3] better | +3.7 [+2.3, +5.1] better | +3.7 [+2.3, +5.1] better |
| A1 selected | FactorCL | -0.4 [-1.5, +0.8] level | +0.2 [-1.0, +1.3] level | -0.1 [-1.3, +1.1] level | -0.4 [-1.5, +0.8] level |
| A1 selected | CoMM | -0.2 [-1.1, +0.7] level | +1.8 [+0.8, +2.8] better | +2.0 [+1.0, +3.0] better | -0.2 [-1.1, +0.7] level |
| A1 selected | P (plain) | -0.5 [-1.1, +0.0] level | -0.0 [-0.6, +0.6] level | +0.0 [-0.5, +0.7] level | -0.5 [-1.1, +0.0] level |
| 54E selected | SimCLR | -0.1 [-0.9, +0.6] level | +0.1 [-0.7, +0.8] level | +0.0 [-0.6, +0.7] level | -0.1 [-0.9, +0.6] level |
| 54E selected | CLIP-style | +2.2 [+0.8, +3.6] better | +3.0 [+1.6, +4.5] better | +2.7 [+1.3, +4.1] better | +2.2 [+0.8, +3.6] better |
| 54E selected | GMC | +3.7 [+2.4, +5.0] better | +4.2 [+2.8, +5.6] better | +4.0 [+2.6, +5.4] better | +3.7 [+2.4, +5.0] better |
| 54E selected | FactorCL | -0.4 [-1.4, +0.7] level | +0.5 [-0.7, +1.6] level | +0.2 [-1.0, +1.3] level | -0.4 [-1.4, +0.7] level |
| 54E selected | CoMM | -0.2 [-1.3, +0.8] level | +2.1 [+1.1, +3.2] better | +2.4 [+1.4, +3.4] better | -0.2 [-1.3, +0.8] level |
| 54E selected | P (plain) | -0.6 [-1.2, +0.1] level | +0.3 [-0.3, +0.8] level | +0.4 [-0.2, +1.0] level | -0.6 [-1.2, +0.1] level |

## MOSEI non-neutral sentiment, CoMM pipeline: non-neutral sentiment

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 74.2 | 71.3 | 73.0 | 74.2 (encoders) |
| CLIP-style | 57.6 | 54.1 | 57.1 | 57.6 (encoders) |
| GMC | 65.8 | 65.7 | 66.0 | 66.0 (encoders + heads) |
| CoMM | 73.0 | 71.8 | 71.9 | 73.0 (encoders) |
| P (plain, no steering) | 73.8 | 71.9 | 71.7 | 73.8 (encoders) |
| A1 centroid | 73.9 | 72.0 | 72.3 | 73.9 (encoders) |
| A1 selected | 74.3 | 72.2 | 72.8 | 74.3 (encoders) |
| 54E centroid | 73.3 | 72.0 | 72.2 | 73.3 (encoders) |
| 54E selected | 74.2 | 72.5 | 72.2 | 74.2 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +0.2 [-0.5, +0.8] level | +0.8 [+0.1, +1.6] level | -0.1 [-0.9, +0.6] level | +0.2 [-0.5, +0.8] level |
| A1 selected | CLIP-style | +16.7 [+15.3, +18.2] better | +18.1 [+16.5, +19.6] better | +15.7 [+14.3, +17.2] better | +16.7 [+15.3, +18.2] better |
| A1 selected | GMC | +8.5 [+7.2, +10.0] better | +6.4 [+5.0, +8.0] better | +6.9 [+5.4, +8.5] better | +8.4 [+7.0, +9.9] better |
| A1 selected | CoMM | +1.3 [+0.5, +2.1] better | +0.4 [-0.5, +1.2] level | +0.9 [+0.1, +1.7] better | +1.3 [+0.5, +2.1] better |
| A1 selected | P (plain) | +0.5 [-0.0, +1.0] level | +0.3 [-0.4, +1.0] level | +1.1 [+0.5, +1.8] better | +0.5 [-0.0, +1.0] level |
| 54E selected | SimCLR | +0.0 [-0.5, +0.5] level | +1.2 [+0.4, +1.9] better | -0.8 [-1.3, -0.2] level | +0.0 [-0.5, +0.5] level |
| 54E selected | CLIP-style | +16.5 [+15.1, +17.9] better | +18.4 [+16.7, +20.0] better | +15.1 [+13.7, +16.5] better | +16.5 [+15.1, +17.9] better |
| 54E selected | GMC | +8.4 [+7.2, +9.8] better | +6.7 [+5.4, +8.2] better | +6.2 [+5.0, +7.6] better | +8.2 [+7.0, +9.6] better |
| 54E selected | CoMM | +1.1 [+0.2, +2.1] level | +0.7 [-0.3, +1.7] level | +0.3 [-0.6, +1.1] level | +1.1 [+0.2, +2.1] level |
| 54E selected | P (plain) | +0.4 [-0.3, +1.0] level | +0.6 [-0.3, +1.5] level | +0.5 [-0.3, +1.3] level | +0.4 [-0.3, +1.0] level |

## MOSEI multitask, CoMM pipeline: mean of the six emotions

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 61.7 | 58.6 | 59.3 | 61.7 (encoders) |
| CLIP-style | 54.1 | 53.0 | 53.6 | 54.1 (encoders) |
| GMC | 58.6 | 58.5 | 58.7 | 58.6 (encoders) |
| CoMM | 61.7 | 60.0 | 60.0 | 61.7 (encoders) |
| P (plain, no steering) | 61.2 | 59.0 | 59.1 | 61.2 (encoders) |
| A1 centroid | 61.7 | 59.6 | 59.8 | 61.7 (encoders) |
| A1 selected | 62.0 | 59.4 | 59.5 | 62.0 (encoders) |
| 54E centroid | 61.2 | 59.6 | 59.8 | 61.2 (encoders) |
| 54E selected | 61.7 | 60.3 | 60.2 | 61.7 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +0.3 [-0.1, +0.7] level | +0.8 [+0.4, +1.2] better | +0.2 [-0.2, +0.6] level | +0.3 [-0.1, +0.7] level |
| A1 selected | CLIP-style | +7.8 [+7.0, +8.5] better | +6.4 [+5.7, +7.0] better | +5.9 [+5.2, +6.5] better | +7.8 [+7.0, +8.5] better |
| A1 selected | GMC | +3.3 [+2.7, +4.0] better | +0.8 [+0.1, +1.5] level | +0.8 [+0.1, +1.5] better | +3.3 [+2.7, +4.0] better |
| A1 selected | CoMM | +0.2 [-0.2, +0.6] level | -0.6 [-1.1, -0.2] worse | -0.5 [-0.9, -0.1] worse | +0.2 [-0.2, +0.6] level |
| A1 selected | P (plain) | +0.7 [+0.4, +1.0] better | +0.4 [+0.0, +0.7] better | +0.4 [+0.1, +0.8] better | +0.7 [+0.4, +1.0] better |
| 54E selected | SimCLR | +0.1 [-0.4, +0.5] level | +1.7 [+1.3, +2.1] better | +0.8 [+0.4, +1.2] better | +0.1 [-0.4, +0.5] level |
| 54E selected | CLIP-style | +7.6 [+6.8, +8.3] better | +7.3 [+6.5, +8.0] better | +6.6 [+5.9, +7.1] better | +7.6 [+6.8, +8.3] better |
| 54E selected | GMC | +3.1 [+2.5, +3.6] better | +1.8 [+1.1, +2.3] better | +1.5 [+0.9, +2.0] better | +3.1 [+2.5, +3.6] better |
| 54E selected | CoMM | +0.0 [-0.6, +0.6] level | +0.3 [-0.2, +0.7] level | +0.2 [-0.3, +0.7] level | +0.0 [-0.6, +0.6] level |
| 54E selected | P (plain) | +0.5 [-0.0, +1.0] level | +1.3 [+0.8, +1.8] better | +1.1 [+0.6, +1.6] better | +0.5 [-0.0, +1.0] level |

## UR-FUNNY, CoMM pipeline: humor

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 61.2 | 59.9 | 60.6 | 61.2 (encoders) |
| CLIP-style | 57.9 | 57.1 | 57.6 | 57.9 (encoders) |
| GMC | 56.8 | 56.3 | 56.9 | 56.9 (encoders + heads) |
| CoMM | 61.7 | 60.6 | 60.6 | 61.7 (encoders) |
| P (plain, no steering) | 61.1 | 60.9 | 61.2 | 61.1 (encoders) |
| A1 centroid | 61.4 | 61.1 | 61.6 | 61.4 (encoders) |
| A1 selected | 61.5 | 61.1 | 61.3 | 61.5 (encoders) |
| 54E centroid | 60.2 | 60.4 | 59.9 | 60.2 (encoders) |
| 54E selected | 59.3 | 60.1 | 60.0 | 60.1 (heads) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +0.3 [-0.9, +1.3] level | +1.2 [+0.1, +2.3] better | +0.7 [-0.3, +1.8] level | +0.3 [-0.9, +1.3] level |
| A1 selected | CLIP-style | +3.5 [+1.8, +5.2] better | +4.0 [+2.6, +5.6] better | +3.7 [+2.1, +5.2] better | +3.5 [+1.8, +5.2] better |
| A1 selected | GMC | +4.7 [+3.0, +6.2] better | +4.8 [+3.4, +6.3] better | +4.4 [+3.0, +5.9] better | +4.6 [+3.0, +6.2] better |
| A1 selected | CoMM | -0.2 [-1.3, +0.9] level | +0.6 [-0.8, +1.8] level | +0.7 [-0.5, +1.8] level | -0.2 [-1.3, +0.9] level |
| A1 selected | P (plain) | +0.4 [-0.4, +1.2] level | +0.3 [-0.5, +1.0] level | +0.2 [-0.6, +0.8] level | +0.4 [-0.4, +1.2] level |
| 54E selected | SimCLR | -2.0 [-3.0, -1.0] worse | +0.2 [-0.7, +1.0] level | -0.6 [-1.6, +0.3] level | -1.1 [-2.1, -0.1] worse |
| 54E selected | CLIP-style | +1.3 [-0.4, +2.8] level | +3.0 [+1.3, +4.7] better | +2.4 [+0.9, +4.0] better | +2.2 [+0.4, +3.9] better |
| 54E selected | GMC | +2.5 [+1.0, +3.9] better | +3.8 [+2.3, +5.4] better | +3.1 [+1.7, +4.6] better | +3.2 [+1.7, +4.9] better |
| 54E selected | CoMM | -2.4 [-3.6, -1.4] worse | -0.5 [-1.5, +0.5] level | -0.6 [-1.7, +0.4] level | -1.6 [-2.6, -0.6] worse |
| 54E selected | P (plain) | -1.8 [-3.0, -0.7] worse | -0.8 [-1.8, +0.4] level | -1.1 [-2.2, -0.0] level | -1.0 [-2.2, +0.4] level |

## MOSEI non-neutral sentiment, FactorCL pipeline: non-neutral sentiment

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 71.0 | 66.9 | 68.8 | 71.0 (encoders) |
| FactorCL | 67.7 | 66.7 | 66.9 | 67.7 (encoders) |
| P (plain, no steering) | 70.8 | 68.3 | 69.1 | 70.8 (encoders) |
| A1 centroid | 70.4 | 67.7 | 68.5 | 70.4 (encoders) |
| A1 selected | 70.6 | 67.4 | 68.7 | 70.6 (encoders) |
| 54E centroid | 68.5 | 66.6 | 67.1 | 68.5 (encoders) |
| 54E selected | 68.2 | 67.8 | 68.0 | 68.2 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -0.4 [-1.2, +0.3] level | +0.5 [-0.5, +1.5] level | -0.1 [-1.0, +0.8] level | -0.4 [-1.2, +0.3] level |
| A1 selected | FactorCL | +2.9 [+1.9, +4.0] better | +0.7 [-0.3, +1.8] level | +1.8 [+0.7, +3.0] better | +2.9 [+1.9, +4.0] better |
| A1 selected | P (plain) | -0.2 [-0.9, +0.5] level | -0.9 [-1.5, -0.2] worse | -0.5 [-1.1, +0.1] level | -0.2 [-0.9, +0.5] level |
| 54E selected | SimCLR | -2.8 [-3.7, -2.0] worse | +0.9 [-0.5, +2.2] level | -0.8 [-2.0, +0.5] level | -2.8 [-3.7, -2.0] worse |
| 54E selected | FactorCL | +0.5 [-0.4, +1.4] level | +1.1 [+0.4, +1.9] better | +1.1 [+0.4, +2.0] better | +0.5 [-0.4, +1.4] level |
| 54E selected | P (plain) | -2.6 [-3.4, -1.9] worse | -0.5 [-1.4, +0.4] level | -1.1 [-2.0, -0.2] level | -2.6 [-3.4, -1.9] worse |

## MOSEI multitask, FactorCL pipeline: mean of the six emotions

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 60.6 | 57.7 | 58.6 | 60.6 (encoders) |
| FactorCL | 60.3 | 59.1 | 59.1 | 60.3 (encoders) |
| P (plain, no steering) | 60.6 | 58.2 | 58.6 | 60.6 (encoders) |
| A1 centroid | 61.1 | 58.2 | 58.7 | 61.1 (encoders) |
| A1 selected | 61.3 | 58.6 | 58.8 | 61.3 (encoders) |
| 54E centroid | 60.2 | 58.1 | 58.3 | 60.2 (encoders) |
| 54E selected | 60.6 | 59.3 | 59.2 | 60.6 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | +0.7 [+0.4, +1.1] level | +0.9 [+0.5, +1.3] level | +0.1 [-0.2, +0.5] level | +0.7 [+0.4, +1.1] level |
| A1 selected | FactorCL | +1.0 [+0.4, +1.6] better | -0.5 [-1.1, -0.0] worse | -0.3 [-0.8, +0.2] level | +1.0 [+0.4, +1.6] better |
| A1 selected | P (plain) | +0.6 [+0.3, +0.9] better | +0.4 [+0.0, +0.7] better | +0.1 [-0.2, +0.5] level | +0.6 [+0.3, +0.9] better |
| 54E selected | SimCLR | -0.0 [-0.5, +0.5] level | +1.6 [+1.0, +2.1] better | +0.5 [+0.1, +1.0] level | -0.0 [-0.5, +0.5] level |
| 54E selected | FactorCL | +0.3 [-0.1, +0.7] level | +0.1 [-0.3, +0.6] level | +0.1 [-0.3, +0.6] level | +0.3 [-0.1, +0.7] level |
| 54E selected | P (plain) | -0.1 [-0.5, +0.4] level | +1.0 [+0.6, +1.5] better | +0.6 [+0.1, +1.0] better | -0.1 [-0.5, +0.4] level |

## UR-FUNNY, FactorCL pipeline: humor

| Method | Encoders | Heads | Encoders + heads | Best format |
|---|---|---|---|---|
| SimCLR | 59.0 | 57.1 | 57.9 | 59.0 (encoders) |
| FactorCL | 58.8 | 59.1 | 58.9 | 58.8 (encoders) |
| P (plain, no steering) | 58.0 | 57.0 | 57.2 | 58.0 (encoders) |
| A1 centroid | 58.1 | 57.7 | 57.4 | 58.1 (encoders) |
| A1 selected | 58.0 | 57.4 | 57.7 | 58.0 (encoders) |
| 54E centroid | 58.0 | 57.1 | 57.5 | 58.0 (encoders) |
| 54E selected | 58.6 | 58.5 | 58.5 | 58.6 (encoders) |

| Model | Against | Encoders | Heads | Encoders + heads | Best formats |
|---|---|---|---|---|---|
| A1 selected | SimCLR | -1.0 [-1.8, -0.1] worse | +0.3 [-0.6, +1.2] level | -0.2 [-1.0, +0.7] level | -1.0 [-1.8, -0.1] worse |
| A1 selected | FactorCL | -0.9 [-2.0, +0.2] level | -1.7 [-2.8, -0.6] worse | -1.2 [-2.3, -0.2] worse | -0.9 [-2.0, +0.2] level |
| A1 selected | P (plain) | -0.1 [-0.7, +0.6] level | +0.4 [-0.4, +1.2] level | +0.5 [-0.2, +1.3] level | -0.1 [-0.7, +0.6] level |
| 54E selected | SimCLR | -0.3 [-1.5, +0.7] level | +1.4 [+0.1, +2.6] better | +0.7 [-0.5, +1.8] level | -0.3 [-1.5, +0.7] level |
| 54E selected | FactorCL | -0.2 [-1.4, +0.9] level | -0.6 [-1.8, +0.5] level | -0.3 [-1.5, +0.8] level | -0.2 [-1.4, +0.9] level |
| 54E selected | P (plain) | +0.6 [-0.4, +1.5] level | +1.4 [+0.2, +2.6] better | +1.3 [+0.2, +2.5] better | +0.6 [-0.4, +1.5] level |
