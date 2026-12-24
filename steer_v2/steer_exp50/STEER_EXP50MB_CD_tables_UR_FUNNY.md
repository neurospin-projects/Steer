# STEER_EXP50 A, B, C, D on real data: tables

M1 = vision, M2 = text. L_R, L_U1, L_U2 are ordinary contrastive losses on held-out views (lower = the information is easier to recover). No factor labels exist here.

## humor: does each preference improve its own objective?

| run | objective | at R | at U1 | at U2 | at centroid | gain of the own vertex | 2 seed SD | rank correlation with its preference | steers |
|---|---|---|---|---|---|---|---|---|---|
| A, control | R | 2.966 | 3.627 | 3.475 | 3.126 | +0.160 | 0.089 | +0.99 | True |
| A, control | U1 | 4.077 | 3.417 | 3.431 | 3.523 | +0.107 | 0.724 | +0.64 | False |
| A, control | U2 | 1.855 | 1.521 | 1.510 | 1.502 | -0.008 | 0.054 | +0.81 | False |
| B, removal, k-means groups | R | 3.193 | 3.776 | 3.706 | 3.327 | +0.134 | 0.089 | +0.99 | True |
| B, removal, k-means groups | U1 | 4.237 | 3.248 | 3.287 | 3.418 | +0.170 | 0.724 | +0.62 | False |
| B, removal, k-means groups | U2 | 1.831 | 1.617 | 1.618 | 1.602 | -0.016 | 0.054 | +0.60 | False |
| C, removal, continuous | R | 3.186 | 3.772 | 3.668 | 3.308 | +0.122 | 0.089 | +0.99 | True |
| C, removal, continuous | U1 | 4.288 | 3.266 | 3.272 | 3.369 | +0.104 | 0.724 | +0.62 | False |
| C, removal, continuous | U2 | 1.911 | 1.671 | 1.669 | 1.672 | +0.003 | 0.054 | +0.68 | False |
| Exp39 B, same model without conditional negatives | R | 2.715 | 3.527 | 3.326 | 2.959 | +0.244 | 0.089 | +0.99 | True |
| Exp39 B, same model without conditional negatives | U1 | 4.325 | 3.638 | 3.769 | 3.816 | +0.178 | 0.724 | +0.74 | False |
| Exp39 B, same model without conditional negatives | U2 | 1.950 | 1.396 | 1.371 | 1.379 | +0.008 | 0.054 | +0.79 | False |

## humor: similarity of the encoders between vertices (linear CKA)

| run | pair | vision h1 | text h2 |
|---|---|---|---|
| A, control | R - U1 | 0.575 | 0.731 |
| A, control | R - U2 | 0.596 | 0.614 |
| A, control | U1 - U2 | 0.971 | 0.967 |
| A, control | R - C | 0.647 | 0.767 |
| A, control | U1 - C | 0.848 | 0.986 |
| A, control | U2 - C | 0.906 | 0.958 |
| B, removal, k-means groups | R - U1 | 0.494 | 0.664 |
| B, removal, k-means groups | R - U2 | 0.530 | 0.523 |
| B, removal, k-means groups | U1 - U2 | 0.968 | 0.968 |
| B, removal, k-means groups | R - C | 0.691 | 0.723 |
| B, removal, k-means groups | U1 - C | 0.800 | 0.987 |
| B, removal, k-means groups | U2 - C | 0.841 | 0.950 |
| C, removal, continuous | R - U1 | 0.376 | 0.644 |
| C, removal, continuous | R - U2 | 0.457 | 0.436 |
| C, removal, continuous | U1 - U2 | 0.969 | 0.952 |
| C, removal, continuous | R - C | 0.521 | 0.705 |
| C, removal, continuous | U1 - C | 0.877 | 0.985 |
| C, removal, continuous | U2 - C | 0.926 | 0.926 |
| Exp39 B, same model without conditional negatives | R - U1 | 0.587 | 0.854 |
| Exp39 B, same model without conditional negatives | R - U2 | 0.757 | 0.815 |
| Exp39 B, same model without conditional negatives | U1 - U2 | 0.903 | 0.986 |
| Exp39 B, same model without conditional negatives | R - C | 0.846 | 0.890 |
| Exp39 B, same model without conditional negatives | U1 - C | 0.831 | 0.990 |
| Exp39 B, same model without conditional negatives | U2 - C | 0.975 | 0.979 |

## humor: shared information left in the unique heads (R2 of predicting u from the other modality's r, linear / MLP; test)

| run | preference | u1 from r2 | u2 from r1 | similarity r1-u1 | r2-u2 | r1-r2 | rank h1 | rank h2 | rank r1 | rank r2 | rank u1 | rank u2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A, control | C | 0.071 / 0.005 | 0.019 / -0.012 | 0.352 | 0.165 | 0.489 | 13.2 | 24.6 | 13.2 | 20.2 | 17.7 | 33.5 |
| A, control | U1 | 0.068 / 0.012 | 0.020 / -0.020 | 0.466 | 0.180 | 0.474 | 15.8 | 24.2 | 17.3 | 21.0 | 19.9 | 33.4 |
| A, control | U2 | 0.067 / 0.005 | 0.019 / -0.016 | 0.424 | 0.220 | 0.496 | 14.7 | 23.5 | 14.9 | 22.9 | 19.1 | 33.5 |
| A, control | R | 0.173 / 0.122 | 0.055 / 0.032 | 0.534 | 0.283 | 0.442 | 9.4 | 23.3 | 7.1 | 16.3 | 14.4 | 32.9 |
| B, removal, k-means groups | C | 0.020 / -0.028 | 0.004 / -0.028 | 0.127 | 0.048 | 0.649 | 15.3 | 23.5 | 9.6 | 11.8 | 21.2 | 32.6 |
| B, removal, k-means groups | U1 | 0.014 / -0.031 | 0.002 / -0.036 | 0.199 | 0.044 | 0.567 | 17.5 | 23.2 | 14.6 | 12.3 | 23.1 | 32.6 |
| B, removal, k-means groups | U2 | 0.014 / -0.043 | 0.002 / -0.041 | 0.169 | 0.059 | 0.583 | 16.7 | 23.2 | 13.2 | 14.6 | 22.5 | 32.6 |
| B, removal, k-means groups | R | 0.058 / 0.017 | 0.022 / -0.003 | 0.218 | 0.107 | 0.645 | 9.6 | 21.2 | 4.8 | 9.3 | 17.1 | 31.9 |
| C, removal, continuous | C | 0.014 / -0.023 | 0.003 / -0.027 | 0.101 | 0.034 | 0.633 | 15.4 | 23.1 | 8.5 | 10.0 | 23.2 | 32.8 |
| C, removal, continuous | U1 | 0.014 / -0.031 | 0.002 / -0.031 | 0.174 | 0.033 | 0.539 | 17.2 | 22.7 | 13.7 | 10.4 | 24.7 | 32.8 |
| C, removal, continuous | U2 | 0.012 / -0.033 | 0.001 / -0.035 | 0.108 | 0.047 | 0.600 | 16.8 | 22.8 | 11.7 | 13.2 | 24.3 | 32.9 |
| C, removal, continuous | R | 0.060 / 0.018 | 0.017 / -0.003 | 0.204 | 0.074 | 0.628 | 9.7 | 20.3 | 4.2 | 8.3 | 19.1 | 31.7 |
| Exp39 B, same model without conditional negatives | C | 0.138 / 0.084 | 0.037 / 0.003 | 0.501 | 0.252 | 0.522 | 11.5 | 24.2 | 11.1 | 20.0 | 15.0 | 32.0 |
| Exp39 B, same model without conditional negatives | U1 | 0.097 / 0.040 | 0.032 / 0.007 | 0.579 | 0.236 | 0.445 | 13.3 | 24.0 | 13.6 | 20.5 | 16.0 | 31.9 |
| Exp39 B, same model without conditional negatives | U2 | 0.120 / 0.054 | 0.038 / -0.002 | 0.499 | 0.295 | 0.486 | 11.9 | 23.7 | 12.1 | 21.4 | 15.2 | 32.1 |
| Exp39 B, same model without conditional negatives | R | 0.301 / 0.252 | 0.087 / 0.066 | 0.765 | 0.419 | 0.554 | 8.9 | 22.7 | 7.3 | 17.1 | 13.3 | 31.3 |

## humor: adaptive PCA (99.5 %), before and after

| run |  | components of 64 | preference | u1 from r2 | u2 from r1 | tasks, mean balanced accuracy, fused |
|---|---|---|---|---|---|---|
| C, removal, continuous | before | r1 17, r2 17, u1 26, u2 33 | C | 0.010 / -0.296 | -0.001 / -0.091 | 64.5 / 61.5 |
| C, removal, continuous | before | r1 17, r2 17, u1 26, u2 33 | U1 | 0.011 / -0.238 | -0.000 / -0.084 | 63.1 / 59.6 |
| C, removal, continuous | before | r1 17, r2 17, u1 26, u2 33 | U2 | 0.009 / -0.243 | -0.001 / -0.094 | 63.8 / 58.7 |
| C, removal, continuous | before | r1 17, r2 17, u1 26, u2 33 | R | 0.061 / -0.177 | 0.015 / -0.015 | 62.0 / 62.9 |
| C, removal, continuous | after | r1 17, r2 17, u1 26, u2 33 | C | 0.013 / -0.019 | 0.002 / -0.024 | 63.4 / 62.1 |
| C, removal, continuous | after | r1 17, r2 17, u1 26, u2 33 | U1 | 0.013 / -0.020 | 0.002 / -0.018 | 63.5 / 62.4 |
| C, removal, continuous | after | r1 17, r2 17, u1 26, u2 33 | U2 | 0.011 / -0.025 | 0.002 / -0.021 | 62.9 / 61.5 |
| C, removal, continuous | after | r1 17, r2 17, u1 26, u2 33 | R | 0.057 / 0.030 | 0.016 / 0.003 | 63.6 / 62.6 |

## humor: tasks, balanced accuracy on test, linear / MLP

| run | task | preference | h1 | h2 | r1 | r2 | u1 | u2 | fused |
|---|---|---|---|---|---|---|---|---|---|
| A, control | - | R | 56.7 / 56.9 | 60.1 / 59.4 | 57.0 / 55.4 | 59.2 / 59.1 | 55.6 / 54.7 | 61.4 / 60.2 | 61.9 / 61.3 |
| A, control | - | U1 | 56.7 / 57.9 | 63.4 / 61.8 | 56.1 / 55.6 | 60.8 / 59.8 | 56.7 / 51.5 | 62.1 / 59.7 | 62.0 / 62.3 |
| A, control | - | U2 | 56.0 / 55.9 | 62.4 / 61.7 | 57.1 / 53.4 | 61.7 / 60.8 | 56.7 / 56.0 | 61.4 / 59.6 | 63.0 / 60.6 |
| A, control | - | C | 56.2 / 55.6 | 61.5 / 60.3 | 56.7 / 54.9 | 60.5 / 60.8 | 56.2 / 55.0 | 61.5 / 58.7 | 62.5 / 61.1 |
| B, removal, k-means groups | - | R | 56.8 / 55.1 | 61.7 / 59.5 | 57.5 / 56.6 | 59.2 / 58.1 | 56.3 / 51.1 | 61.3 / 61.0 | 63.3 / 63.1 |
| B, removal, k-means groups | - | U1 | 56.5 / 55.4 | 61.6 / 62.1 | 55.4 / 55.4 | 59.9 / 58.9 | 53.1 / 55.4 | 61.0 / 60.5 | 62.7 / 61.7 |
| B, removal, k-means groups | - | U2 | 54.4 / 54.8 | 62.9 / 61.4 | 56.5 / 57.2 | 60.5 / 59.3 | 54.1 / 50.5 | 61.0 / 60.6 | 63.3 / 61.6 |
| B, removal, k-means groups | - | C | 54.9 / 56.0 | 62.4 / 60.6 | 57.1 / 55.9 | 59.8 / 60.4 | 53.4 / 54.1 | 60.8 / 59.9 | 63.5 / 60.5 |
| C, removal, continuous | - | R | 57.0 / 57.0 | 60.8 / 59.4 | 55.8 / 55.3 | 58.6 / 58.2 | 56.1 / 55.6 | 61.0 / 61.4 | 63.5 / 61.4 |
| C, removal, continuous | - | U1 | 56.4 / 54.4 | 63.2 / 62.0 | 58.1 / 56.6 | 60.6 / 58.0 | 54.4 / 50.8 | 61.8 / 60.8 | 63.6 / 60.4 |
| C, removal, continuous | - | U2 | 56.4 / 56.1 | 63.2 / 61.7 | 56.4 / 56.5 | 60.1 / 59.9 | 55.2 / 53.4 | 61.0 / 59.6 | 62.5 / 62.0 |
| C, removal, continuous | - | C | 55.9 / 56.3 | 62.1 / 62.0 | 55.3 / 56.2 | 59.9 / 58.2 | 54.4 / 55.7 | 61.4 / 61.2 | 63.5 / 63.6 |
| Exp39 B, same model without conditional negatives | - | R | 56.8 / 54.8 | 60.1 / 59.2 | 55.9 / 55.5 | 59.3 / 59.1 | 56.8 / 55.0 | 60.9 / 58.6 | 62.2 / 61.8 |
| Exp39 B, same model without conditional negatives | - | U1 | 56.6 / 56.4 | 60.5 / 59.2 | 56.8 / 56.0 | 61.1 / 59.5 | 57.2 / 52.8 | 61.2 / 61.7 | 62.9 / 61.8 |
| Exp39 B, same model without conditional negatives | - | U2 | 57.0 / 56.2 | 60.3 / 61.0 | 56.7 / 55.3 | 60.6 / 60.0 | 56.4 / 53.0 | 61.2 / 61.2 | 62.8 / 60.4 |
| Exp39 B, same model without conditional negatives | - | C | 56.9 / 57.3 | 61.0 / 59.4 | 56.9 / 54.8 | 61.3 / 59.8 | 56.2 / 53.1 | 60.4 / 61.5 | 62.0 / 60.6 |

## humor: fixed representation, preference chosen on validation

| run | task | test balanced accuracy | chosen preference | span over preferences | 2 standard errors |
|---|---|---|---|---|---|
| A, control | - | 62.0 | [0.0, 1.0, 0.0] | 1.8 | 3.1 |
| B, removal, k-means groups | - | 63.4 | [0.5, 0.5, 0.0] | 2.0 | 3.1 |
| C, removal, continuous | - | 64.9 | [0.75, 0.0, 0.25] | 2.3 | 3.1 |
| Exp39 B, same model without conditional negatives | - | 62.9 | [0.0, 1.0, 0.0] | 2.3 | 3.1 |

## humor, C: strength of the removal at each active preference (head removal / acquisition; encoder removal / acquisition), end of training

| grid preference | r1 | r2 | u1 | u2 |
|---|---|---|---|---|
| 0.25_0.75_0 | 0.23; 0.142 | 0.357; 0.145 | 0.483; 0.295 | -; - |
| 0.5_0_0.5 | 0.392; 0.178 | 0.448; 0.232 | -; - | 0.52; 0.448 |
| 0.5_0.25_0.25 | 0.441; 0.156 | 0.443; 0.231 | 0.842; 0.676 | 0.624; 0.471 |
| 0.5_0.5_0 | 0.391; 0.157 | 0.445; 0.176 | 0.491; 0.328 | -; - |
| 0.75_0_0.25 | 0.43; 0.172 | 0.44; 0.229 | -; - | 0.702; 0.593 |
| 0.75_0.25_0 | 0.438; 0.158 | 0.434; 0.241 | 1.05; 0.807 | -; - |
| 1_0_0 | 0.458; 0.158 | 0.469; 0.255 | -; - | -; - |
| 0_0_1 | -; - | -; - | -; - | 0.493; 0.396 |
| 0_0.25_0.75 | -; - | -; - | 0.524; 0.342 | 0.469; 0.416 |
| 0_0.5_0.5 | -; - | -; - | 0.482; 0.275 | 0.493; 0.354 |
| 0_0.75_0.25 | -; - | -; - | 0.452; 0.273 | 0.482; 0.399 |
| 0_1_0 | -; - | -; - | 0.479; 0.3 | -; - |
| 0.25_0_0.75 | 0.296; 0.137 | 0.243; 0.19 | -; - | 0.5; 0.403 |
| 0.25_0.25_0.5 | 0.339; 0.128 | 0.29; 0.196 | 0.51; 0.341 | 0.463; 0.4 |
| 0.25_0.5_0.25 | 0.23; 0.151 | 0.395; 0.143 | 0.476; 0.26 | 0.486; 0.397 |

## humor: conditioning, penalties and gradients (median over the last 20 % of training)

| run | quantity | value |
|---|---|---|
| A, control | groups: agreement r1-r2, first / last | 0.15 / 0.08 |
| A, control | conflict_adapters/r1_acquisition_vs_removal | +0.759 |
| A, control | conflict_adapters/r2_acquisition_vs_removal | -0.299 |
| A, control | conflict_adapters/u1_acquisition_vs_removal | +0.149 |
| A, control | conflict_adapters/u2_acquisition_vs_removal | +0.086 |
| A, control | conflict_base/M1_LR_vs_DB | -0.161 |
| A, control | conflict_base/M1_LR_vs_DW | +0.523 |
| A, control | conflict_base/M1_LR_vs_LU | -0.536 |
| A, control | conflict_base/M1_LU_vs_DB | +0.241 |
| A, control | conflict_base/M1_LU_vs_DW | -0.482 |
| A, control | conflict_base/M2_LR_vs_DB | -0.157 |
| A, control | conflict_base/M2_LR_vs_DW | -0.072 |
| A, control | conflict_base/M2_LR_vs_LU | -0.008 |
| A, control | conflict_base/M2_LU_vs_DB | +0.088 |
| A, control | conflict_base/M2_LU_vs_DW | +0.012 |
| A, control | penalty/r1 | +0.898 |
| A, control | penalty/r2 | +0.918 |
| A, control | penalty/u1 | +0.045 |
| A, control | penalty/u2 | +0.007 |
| A, control | removal_over_acquisition_encoder/r1_adapters | +0.234 |
| A, control | removal_over_acquisition_encoder/r1_base | +0.215 |
| A, control | removal_over_acquisition_encoder/r2_adapters | +0.436 |
| A, control | removal_over_acquisition_encoder/r2_base | +0.429 |
| A, control | removal_over_acquisition_encoder/u1_adapters | +0.243 |
| A, control | removal_over_acquisition_encoder/u1_base | +0.099 |
| A, control | removal_over_acquisition_encoder/u2_adapters | +0.395 |
| A, control | removal_over_acquisition_encoder/u2_base | +0.381 |
| A, control | removal_over_acquisition_head/r1 | +0.505 |
| A, control | removal_over_acquisition_head/r2 | +0.492 |
| A, control | removal_over_acquisition_head/u1 | +0.501 |
| A, control | removal_over_acquisition_head/u2 | +0.486 |
| B, removal, k-means groups | groups: agreement r1-r2, first / last | 0.15 / 0.20 |
| B, removal, k-means groups | conflict_adapters/r1_acquisition_vs_removal | -0.105 |
| B, removal, k-means groups | conflict_adapters/r2_acquisition_vs_removal | -0.542 |
| B, removal, k-means groups | conflict_adapters/u1_acquisition_vs_removal | -0.170 |
| B, removal, k-means groups | conflict_adapters/u2_acquisition_vs_removal | +0.047 |
| B, removal, k-means groups | conflict_base/M1_LR_vs_DB | +0.016 |
| B, removal, k-means groups | conflict_base/M1_LR_vs_DW | -0.187 |
| B, removal, k-means groups | conflict_base/M1_LR_vs_LU | -0.035 |
| B, removal, k-means groups | conflict_base/M1_LU_vs_DB | +0.022 |
| B, removal, k-means groups | conflict_base/M1_LU_vs_DW | -0.043 |
| B, removal, k-means groups | conflict_base/M2_LR_vs_DB | -0.086 |
| B, removal, k-means groups | conflict_base/M2_LR_vs_DW | -0.342 |
| B, removal, k-means groups | conflict_base/M2_LR_vs_LU | +0.014 |
| B, removal, k-means groups | conflict_base/M2_LU_vs_DB | +0.122 |
| B, removal, k-means groups | conflict_base/M2_LU_vs_DW | -0.055 |
| B, removal, k-means groups | penalty/r1 | +0.785 |
| B, removal, k-means groups | penalty/r2 | +0.801 |
| B, removal, k-means groups | penalty/u1 | +0.003 |
| B, removal, k-means groups | penalty/u2 | +0.001 |
| B, removal, k-means groups | removal_over_acquisition_encoder/r1_adapters | +0.154 |
| B, removal, k-means groups | removal_over_acquisition_encoder/r1_base | +0.173 |
| B, removal, k-means groups | removal_over_acquisition_encoder/r2_adapters | +0.446 |
| B, removal, k-means groups | removal_over_acquisition_encoder/r2_base | +0.376 |
| B, removal, k-means groups | removal_over_acquisition_encoder/u1_adapters | +0.306 |
| B, removal, k-means groups | removal_over_acquisition_encoder/u1_base | +0.245 |
| B, removal, k-means groups | removal_over_acquisition_encoder/u2_adapters | +0.436 |
| B, removal, k-means groups | removal_over_acquisition_encoder/u2_base | +0.409 |
| B, removal, k-means groups | removal_over_acquisition_head/r1 | +0.510 |
| B, removal, k-means groups | removal_over_acquisition_head/r2 | +0.497 |
| B, removal, k-means groups | removal_over_acquisition_head/u1 | +0.485 |
| B, removal, k-means groups | removal_over_acquisition_head/u2 | +0.489 |
| C, removal, continuous | conflict_adapters/r1_acquisition_vs_removal | +0.299 |
| C, removal, continuous | conflict_adapters/r2_acquisition_vs_removal | -0.130 |
| C, removal, continuous | conflict_adapters/u1_acquisition_vs_removal | +0.070 |
| C, removal, continuous | conflict_adapters/u2_acquisition_vs_removal | +0.146 |
| C, removal, continuous | conflict_base/M1_LR_vs_DB | -0.080 |
| C, removal, continuous | conflict_base/M1_LR_vs_DW | +0.145 |
| C, removal, continuous | conflict_base/M1_LR_vs_LU | -0.080 |
| C, removal, continuous | conflict_base/M1_LU_vs_DB | +0.137 |
| C, removal, continuous | conflict_base/M1_LU_vs_DW | +0.058 |
| C, removal, continuous | conflict_base/M2_LR_vs_DB | -0.048 |
| C, removal, continuous | conflict_base/M2_LR_vs_DW | +0.069 |
| C, removal, continuous | conflict_base/M2_LR_vs_LU | +0.008 |
| C, removal, continuous | conflict_base/M2_LU_vs_DB | +0.087 |
| C, removal, continuous | conflict_base/M2_LU_vs_DW | -0.016 |
| C, removal, continuous | neighbourhood/neighbours_max/M1 | +15.875 |
| C, removal, continuous | neighbourhood/neighbours_max/M2 | +15.938 |
| C, removal, continuous | neighbourhood/neighbours_mean/M1 | +15.875 |
| C, removal, continuous | neighbourhood/neighbours_mean/M2 | +15.877 |
| C, removal, continuous | neighbourhood/neighbours_min/M1 | +15.875 |
| C, removal, continuous | neighbourhood/neighbours_min/M2 | +15.875 |
| C, removal, continuous | neighbourhood/overlap_modalities | +0.352 |
| C, removal, continuous | neighbourhood/overlap_modalities_chance | +0.093 |
| C, removal, continuous | neighbourhood/overlap_two_views/M1 | +0.489 |
| C, removal, continuous | neighbourhood/overlap_two_views/M2 | +0.418 |
| C, removal, continuous | neighbourhood/overlap_two_views_chance/M1 | +0.092 |
| C, removal, continuous | neighbourhood/overlap_two_views_chance/M2 | +0.094 |
| C, removal, continuous | penalty/r1 | +0.587 |
| C, removal, continuous | penalty/r2 | +0.518 |
| C, removal, continuous | penalty/u1 | +0.008 |
| C, removal, continuous | penalty/u2 | +0.002 |
| C, removal, continuous | penalty_centroid/r1 | +0.595 |
| C, removal, continuous | penalty_centroid/r2 | +0.508 |
| C, removal, continuous | penalty_centroid/u1 | +0.021 |
| C, removal, continuous | penalty_centroid/u2 | +0.002 |
| C, removal, continuous | penalty_centroid_shuffled/r1 | +1.000 |
| C, removal, continuous | penalty_centroid_shuffled/r2 | +1.001 |
| C, removal, continuous | penalty_centroid_shuffled/u1 | +0.000 |
| C, removal, continuous | penalty_centroid_shuffled/u2 | -0.000 |
| C, removal, continuous | removal_over_acquisition_encoder/r1_adapters | +0.210 |
| C, removal, continuous | removal_over_acquisition_encoder/r1_base | +0.224 |
| C, removal, continuous | removal_over_acquisition_encoder/r2_adapters | +0.291 |
| C, removal, continuous | removal_over_acquisition_encoder/r2_base | +0.286 |
| C, removal, continuous | removal_over_acquisition_encoder/u1_adapters | +0.320 |
| C, removal, continuous | removal_over_acquisition_encoder/u1_base | +0.283 |
| C, removal, continuous | removal_over_acquisition_encoder/u2_adapters | +0.428 |
| C, removal, continuous | removal_over_acquisition_encoder/u2_base | +0.417 |
| C, removal, continuous | removal_over_acquisition_head/r1 | +0.496 |
| C, removal, continuous | removal_over_acquisition_head/r2 | +0.494 |
| C, removal, continuous | removal_over_acquisition_head/u1 | +0.496 |
| C, removal, continuous | removal_over_acquisition_head/u2 | +0.508 |

## Reading

```
{
 "humor": {
  "seed_sd_at_centroid": {
   "R": 0.044737150665518664,
   "U1": 0.36185532700253126,
   "U2": 0.02692046843119466
  },
  "steering": {
   "A": {
    "R": {
     "gain": 0.1599871814250946,
     "order": 0.9893357699906453,
     "steers": true
    },
    "U1": {
     "gain": 0.10653731226921082,
     "order": 0.6371676271523076,
     "steers": false
    },
    "U2": {
     "gain": -0.007556617259979248,
     "order": 0.8095131832547212,
     "steers": false
    }
   },
   "B": {
    "R": {
     "gain": 0.13401660323143005,
     "order": 0.9897719301109335,
     "steers": true
    },
    "U1": {
     "gain": 0.16975027322769165,
     "order": 0.6181635076254688,
     "steers": false
    },
    "U2": {
     "gain": -0.01552426815032959,
     "order": 0.6036456064787361,
     "steers": false
    }
   },
   "C": {
    "R": {
     "gain": 0.12241345643997192,
     "order": 0.9893357699906453,
     "steers": true
    },
    "U1": {
     "gain": 0.10365232825279236,
     "order": 0.6199081481066212,
     "steers": false
    },
    "U2": {
     "gain": 0.002950727939605713,
     "order": 0.6829021311939459,
     "steers": false
    }
   },
   "E": {
    "R": {
     "gain": 0.2435215413570404,
     "order": 0.9890242270475824,
     "steers": true
    },
    "U1": {
     "gain": 0.17782843112945557,
     "order": 0.7400391069516875,
     "steers": false
    },
    "U2": {
     "gain": 0.008104532957077026,
     "order": 0.7928767900951608,
     "steers": false
    }
   }
  },
  "A_vs_B": {
   "shared_information_in_unique_heads": {
    "u1 at C": {
     "A": [
      0.071,
      0.005
     ],
     "B": [
      0.02,
      0.0
     ],
     "reduced": true,
     "increased": false
    },
    "u1 at U1": {
     "A": [
      0.068,
      0.012
     ],
     "B": [
      0.014,
      0.0
     ],
     "reduced": true,
     "increased": false
    },
    "u2 at C": {
     "A": [
      0.019,
      0.0
     ],
     "B": [
      0.004,
      0.0
     ],
     "reduced": false,
     "increased": false
    },
    "u2 at U2": {
     "A": [
      0.019,
      0.0
     ],
     "B": [
      0.002,
      0.0
     ],
     "reduced": false,
     "increased": false
    }
   },
   "own_objective_ratio": {
    "R": 1.0766978085998746,
    "U1": 0.9505550036413949,
    "U2": 1.0717440110495566
   },
   "best_task_change": {
    "-": 1.381740721678966
   },
   "kept": false,
   "helps": false,
   "CKA_U1_U2": {
    "A": [
     0.971,
     0.967
    ],
    "B": [
     0.968,
     0.968
    ]
   }
  },
  "B_vs_C": {
   "shared_information_in_unique_heads": {
    "u1 at C": {
     "B": [
      0.02,
      0.0
     ],
     "C": [
      0.014,
      0.0
     ],
     "reduced": false,
     "increased": false
    },
    "u1 at U1": {
     "B": [
      0.014,
      0.0
     ],
     "C": [
      0.014,
      0.0
     ],
     "reduced": false,
     "increased": false
    },
    "u2 at C": {
     "B": [
      0.004,
      0.0
     ],
     "C": [
      0.003,
      0.0
     ],
     "reduced": false,
     "increased": false
    },
    "u2 at U2": {
     "B": [
      0.002,
      0.0
     ],
     "C": [
      0.001,
      0.0
     ],
     "reduced": false,
     "increased": false
    }
   },
   "own_objective_ratio": {
    "R": 0.9977066019960192,
    "U1": 1.005479058806875,
    "U2": 1.0313263637713905
   },
   "best_task_change": {
    "-": 1.4267741751014924
   },
   "kept": true,
   "helps": false,
   "CKA_U1_U2": {
    "B": [
     0.968,
     0.968
    ],
    "C": [
     0.969,
     0.952
    ]
   }
  },
  "neighbourhood_overlap_between_modalities": {
   "C": {
    "value": 0.351905,
    "chance": 0.09273
   }
  }
 }
}
```
