# STEER_EXP50_HEADS: training the heads at the centroid does not remove shape there, but texture improves

Trifeature, seed 42. Accuracy in %, linear / MLP, held-out 3,000 [test 200]. Chance: shape 6.7, others 10. A = original routing. B = heads trained at equal weight over their active preferences **and at the exact centroid**. Both condition the removal continuously. Rules: [protocol](STEER_EXP50_HEADS_protocol_preference_independent_head_training_with_preference_weighted_encoders.md), section 6. [All numbers](STEER_EXP50_HEADS_tables.md).

## Verdict: B fails

No head is selective at the centroid. Only r2 at the R vertex is clean, and it is in A too. Encoder steering is maintained.

## Shape in the unique heads

| Head, preference | A | B | B, strongest reading | B, after PCA |
|---|---|---|---|---|
| u1, centroid | 69.0/82.0 [64.5/78.5] | 68.7/82.1 [70.0/82.0] | 68.9 / 82.1 | 64.1 / 81.5 |
| u1, U1 vertex | 50.5/70.5 [49.5/68.0] | 56.2/72.3 [60.0/76.5] | 57.4 / 75.2 | 51.3 / 74.8 |
| u2, centroid | 89.6/87.0 [88.0/88.5] | 89.9/89.1 [91.0/91.5] | 93.2 / 94.3 | 88.8 / 91.7 |
| u2, U2 vertex | 17.7/22.5 [21.5/26.5] | 24.7/22.7 [26.5/22.5] | 25.0 / 26.0 | 18.4 / 22.5 |

## Wanted factors

| Head, preference | A | B |
|---|---|---|
| deformation u1, centroid | 67.4/71.3 [71.5/76.5] | 67.1/73.6 [69.5/80.0] |
| deformation u1, U1 | 70.8/76.8 [74.5/79.0] | 72.6/77.3 [73.0/78.0] |
| texture u2, centroid | 41.5/40.6 [39.0/42.5] | 50.7/50.7 [45.0/47.0] |
| texture u2, U2 | 45.3/46.8 [43.0/48.5] | 55.3/58.2 [52.5/53.5] |

## Steering in the encoder (own vertex minus centroid, new probes)

| Factor | A | B |
|---|---|---|
| deformation in h1 | +8.7/+1.5 [+4.0/+5.0] | +6.4/+5.5 [+7.5/+7.5] |
| texture in h2 | +2.8/+2.7 [+3.0/+5.5] | +5.3/+10.0 [+7.0/+12.0] |

In B both factors pass the steering rule. In A only deformation does.

## Reading

- **The missing centroid training was not the cause.** The training preferences never contain the centroid, and this was our candidate explanation for shape in u2 there. B trains the heads at the exact centroid, with the removal active, and shape stays at 89.9 / 89.1.
- **Texture improves** by 9 to 11 points in u2, and also in the encoder at U2 (51.3/50.1 to 60.5/60.5). One seed, not a prespecified success.
- **Comparison with STEER_EXP50 D**, the close variant without the centroid pass and with another neighbourhood width: D lowers shape in u2 at the centroid to 82 / 85 (strongest reading), B here does not (93 / 94). The D reduction therefore does not carry over to a closely related run.

## Limits

One seed. Equal weights and the centroid pass change together in B.
