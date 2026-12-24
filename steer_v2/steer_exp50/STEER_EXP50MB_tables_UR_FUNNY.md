# STEER_EXP50 on real data: tables

M1 = vision, M2 = text. L_R, L_U1, L_U2 are ordinary contrastive losses on held-out views (lower = the information is easier to recover). No factor labels exist here.

## humor: does each preference improve its own objective?

| run | objective | at R | at U1 | at U2 | at centroid | gain of the own vertex | 2 seed SD | rank correlation with its preference | steers |
|---|---|---|---|---|---|---|---|---|---|
| A, control | R | 2.966 | 3.627 | 3.475 | 3.126 | +0.160 | 0.089 | +0.99 | True |
| A, control | U1 | 4.077 | 3.417 | 3.431 | 3.523 | +0.107 | 0.724 | +0.64 | False |
| A, control | U2 | 1.855 | 1.521 | 1.510 | 1.502 | -0.008 | 0.054 | +0.81 | False |
| B, removal | R | 3.193 | 3.776 | 3.706 | 3.327 | +0.134 | 0.089 | +0.99 | True |
| B, removal | U1 | 4.237 | 3.248 | 3.287 | 3.418 | +0.170 | 0.724 | +0.62 | False |
| B, removal | U2 | 1.831 | 1.617 | 1.618 | 1.602 | -0.016 | 0.054 | +0.60 | False |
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
| B, removal | R - U1 | 0.494 | 0.664 |
| B, removal | R - U2 | 0.530 | 0.523 |
| B, removal | U1 - U2 | 0.968 | 0.968 |
| B, removal | R - C | 0.691 | 0.723 |
| Exp39 B, same model without conditional negatives | R - U1 | 0.587 | 0.854 |
| Exp39 B, same model without conditional negatives | R - U2 | 0.757 | 0.815 |
| Exp39 B, same model without conditional negatives | U1 - U2 | 0.903 | 0.986 |
| Exp39 B, same model without conditional negatives | R - C | 0.846 | 0.890 |

## humor: shared information left in the unique heads (R2 of predicting u from the other modality's r, linear / MLP; test)

| run | preference | u1 from r2 | u2 from r1 | similarity r1-u1 | r2-u2 | r1-r2 | rank h1 | rank h2 | rank r1 | rank r2 | rank u1 | rank u2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A, control | C | 0.071 / 0.005 | 0.019 / -0.012 | 0.352 | 0.165 | 0.489 | 13.2 | 24.6 | 13.2 | 20.2 | 17.7 | 33.5 |
| A, control | U1 | 0.068 / 0.012 | 0.020 / -0.020 | 0.466 | 0.180 | 0.474 | 15.8 | 24.2 | 17.3 | 21.0 | 19.9 | 33.4 |
| A, control | U2 | 0.067 / 0.005 | 0.019 / -0.016 | 0.424 | 0.220 | 0.496 | 14.7 | 23.5 | 14.9 | 22.9 | 19.1 | 33.5 |
| A, control | R | 0.173 / 0.122 | 0.055 / 0.032 | 0.534 | 0.283 | 0.442 | 9.4 | 23.3 | 7.1 | 16.3 | 14.4 | 32.9 |
| B, removal | C | 0.020 / -0.028 | 0.004 / -0.028 | 0.127 | 0.048 | 0.649 | 15.3 | 23.5 | 9.6 | 11.8 | 21.2 | 32.6 |
| B, removal | U1 | 0.014 / -0.031 | 0.002 / -0.036 | 0.199 | 0.044 | 0.567 | 17.5 | 23.2 | 14.6 | 12.3 | 23.1 | 32.6 |
| B, removal | U2 | 0.014 / -0.043 | 0.002 / -0.041 | 0.169 | 0.059 | 0.583 | 16.7 | 23.2 | 13.2 | 14.6 | 22.5 | 32.6 |
| B, removal | R | 0.058 / 0.017 | 0.022 / -0.003 | 0.218 | 0.107 | 0.645 | 9.6 | 21.2 | 4.8 | 9.3 | 17.1 | 31.9 |
| Exp39 B, same model without conditional negatives | C | 0.138 / 0.084 | 0.037 / 0.003 | 0.501 | 0.252 | 0.522 | 11.5 | 24.2 | 11.1 | 20.0 | 15.0 | 32.0 |
| Exp39 B, same model without conditional negatives | U1 | 0.097 / 0.040 | 0.032 / 0.007 | 0.579 | 0.236 | 0.445 | 13.3 | 24.0 | 13.6 | 20.5 | 16.0 | 31.9 |
| Exp39 B, same model without conditional negatives | U2 | 0.120 / 0.054 | 0.038 / -0.002 | 0.499 | 0.295 | 0.486 | 11.9 | 23.7 | 12.1 | 21.4 | 15.2 | 32.1 |
| Exp39 B, same model without conditional negatives | R | 0.301 / 0.252 | 0.087 / 0.066 | 0.765 | 0.419 | 0.554 | 8.9 | 22.7 | 7.3 | 17.1 | 13.3 | 31.3 |

## humor: tasks, balanced accuracy on test, linear / MLP

| run | task | preference | h1 | h2 | r1 | r2 | u1 | u2 | fused |
|---|---|---|---|---|---|---|---|---|---|
| A, control | - | R | 56.7 / 56.9 | 60.1 / 59.4 | 57.0 / 55.4 | 59.2 / 59.1 | 55.6 / 54.7 | 61.4 / 60.2 | 61.9 / 61.3 |
| A, control | - | U1 | 56.7 / 57.9 | 63.4 / 61.8 | 56.1 / 55.6 | 60.8 / 59.8 | 56.7 / 51.5 | 62.1 / 59.7 | 62.0 / 62.3 |
| A, control | - | U2 | 56.0 / 55.9 | 62.4 / 61.7 | 57.1 / 53.4 | 61.7 / 60.8 | 56.7 / 56.0 | 61.4 / 59.6 | 63.0 / 60.6 |
| A, control | - | C | 56.2 / 55.6 | 61.5 / 60.3 | 56.7 / 54.9 | 60.5 / 60.8 | 56.2 / 55.0 | 61.5 / 58.7 | 62.5 / 61.1 |
| B, removal | - | R | 56.8 / 55.1 | 61.7 / 59.5 | 57.5 / 56.6 | 59.2 / 58.1 | 56.3 / 51.1 | 61.3 / 61.0 | 63.3 / 63.1 |
| B, removal | - | U1 | 56.5 / 55.4 | 61.6 / 62.1 | 55.4 / 55.4 | 59.9 / 58.9 | 53.1 / 55.4 | 61.0 / 60.5 | 62.7 / 61.7 |
| B, removal | - | U2 | 54.4 / 54.8 | 62.9 / 61.4 | 56.5 / 57.2 | 60.5 / 59.3 | 54.1 / 50.5 | 61.0 / 60.6 | 63.3 / 61.6 |
| B, removal | - | C | 54.9 / 56.0 | 62.4 / 60.6 | 57.1 / 55.9 | 59.8 / 60.4 | 53.4 / 54.1 | 60.8 / 59.9 | 63.5 / 60.5 |
| Exp39 B, same model without conditional negatives | - | R | 56.8 / 54.8 | 60.1 / 59.2 | 55.9 / 55.5 | 59.3 / 59.1 | 56.8 / 55.0 | 60.9 / 58.6 | 62.2 / 61.8 |
| Exp39 B, same model without conditional negatives | - | U1 | 56.6 / 56.4 | 60.5 / 59.2 | 56.8 / 56.0 | 61.1 / 59.5 | 57.2 / 52.8 | 61.2 / 61.7 | 62.9 / 61.8 |
| Exp39 B, same model without conditional negatives | - | U2 | 57.0 / 56.2 | 60.3 / 61.0 | 56.7 / 55.3 | 60.6 / 60.0 | 56.4 / 53.0 | 61.2 / 61.2 | 62.8 / 60.4 |
| Exp39 B, same model without conditional negatives | - | C | 56.9 / 57.3 | 61.0 / 59.4 | 56.9 / 54.8 | 61.3 / 59.8 | 56.2 / 53.1 | 60.4 / 61.5 | 62.0 / 60.6 |

## humor: fixed representation, preference chosen on validation

| run | task | test balanced accuracy | chosen preference | span over preferences | 2 standard errors |
|---|---|---|---|---|---|
| A, control | - | 62.0 | [0.0, 1.0, 0.0] | 1.8 | 3.1 |
| B, removal | - | 63.4 | [0.5, 0.5, 0.0] | 2.0 | 3.1 |
| Exp39 B, same model without conditional negatives | - | 62.9 | [0.0, 1.0, 0.0] | 2.3 | 3.1 |

## humor: groups, penalties and gradients (median over the last 20 % of training)

| run | quantity | value |
|---|---|---|
| A, control | groups: agreement r1-r2, first / last | 0.15 / 0.08 |
| A, control | number of groups for M1 / M2, last | 5 / 30 |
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
| B, removal | groups: agreement r1-r2, first / last | 0.15 / 0.20 |
| B, removal | number of groups for M1 / M2, last | 5 / 8 |
| B, removal | conflict_base/M1_LR_vs_DB | +0.016 |
| B, removal | conflict_base/M1_LR_vs_DW | -0.187 |
| B, removal | conflict_base/M1_LR_vs_LU | -0.035 |
| B, removal | conflict_base/M1_LU_vs_DB | +0.022 |
| B, removal | conflict_base/M1_LU_vs_DW | -0.043 |
| B, removal | conflict_base/M2_LR_vs_DB | -0.086 |
| B, removal | conflict_base/M2_LR_vs_DW | -0.342 |
| B, removal | conflict_base/M2_LR_vs_LU | +0.014 |
| B, removal | conflict_base/M2_LU_vs_DB | +0.122 |
| B, removal | conflict_base/M2_LU_vs_DW | -0.055 |
| B, removal | penalty/r1 | +0.785 |
| B, removal | penalty/r2 | +0.801 |
| B, removal | penalty/u1 | +0.003 |
| B, removal | penalty/u2 | +0.001 |
| B, removal | removal_over_acquisition_encoder/r1_adapters | +0.154 |
| B, removal | removal_over_acquisition_encoder/r1_base | +0.173 |
| B, removal | removal_over_acquisition_encoder/r2_adapters | +0.446 |
| B, removal | removal_over_acquisition_encoder/r2_base | +0.376 |
| B, removal | removal_over_acquisition_encoder/u1_adapters | +0.306 |
| B, removal | removal_over_acquisition_encoder/u1_base | +0.245 |
| B, removal | removal_over_acquisition_encoder/u2_adapters | +0.436 |
| B, removal | removal_over_acquisition_encoder/u2_base | +0.409 |
| B, removal | removal_over_acquisition_head/r1 | +0.510 |
| B, removal | removal_over_acquisition_head/r2 | +0.497 |
| B, removal | removal_over_acquisition_head/u1 | +0.485 |
| B, removal | removal_over_acquisition_head/u2 | +0.489 |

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
  "shared_information_reduced_in": {
   "u1": true,
   "u2": true
  },
  "own_objective_B_over_A": {
   "R": 1.0766978085998746,
   "U1": 0.9505550036413949,
   "U2": 1.0717440110495566
  },
  "best_task_B_minus_A": {
   "-": 1.381740721678966
  },
  "kept": false,
  "group_agreement_r1_r2": {
   "A": [
    0.151,
    0.15,
    0.15,
    0.151,
    0.154,
    0.098,
    0.077,
    0.074,
    0.075,
    0.074,
    0.075,
    0.078,
    0.078,
    0.075,
    0.08,
    0.077
   ],
   "B": [
    0.151,
    0.16,
    0.182,
    0.091,
    0.099,
    0.085,
    0.096,
    0.195,
    0.199,
    0.196,
    0.197,
    0.199,
    0.197,
    0.197,
    0.197,
    0.197
   ]
  }
 }
}
```
