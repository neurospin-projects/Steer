# STEER_EXP50_LR, epoch 30: texture fails only when exclusive routing AND the x10 adapter learning rate are combined

Trifeature V2, seed 42, acquisition only, epoch 30 of a 200-epoch schedule. Held-out 3,000 [test 200], logistic/MLP. A10 = routing, x10; N10 = no routing, x10; A1 = routing, x1; N1 = no routing, x1; P = plain encoder, same starting weights. Protocol: `STEER_EXP50_LR_protocol_*.md`. All jobs finished and all checks passed.

## Verdict

- **Neither factor alone prevents early texture learning; their combination does.** Changing either one brings texture in h2 from 17/14 to 50-55/42-50. Changing both adds nothing (interaction about -30 points in all four readings).
- **Prespecified rule:** lower learning rate = indication of recovery, yes. Removing routing = no, because at x1 it has small negative simple effects (down to -2.0), although it recovers texture at x10. With such an interaction the simple effects are the useful result, not the averages.
- **Output growth:** absent with x1 (at most 10 times P everywhere). In A10 it is visible from epoch 1, first in conv1 (conv0) of h1 at the R vertex. N10 also grows, far less (120 against 46,000 at C), and learns texture. Growth goes with the failure; this design does not show that it is the cause.
- **Starting weights do not explain the failure.** P reaches 58/52, above Exp48 F at epoch 30 (52.0/49.9). It is outside the prespecified 5-point band, on the better side.
- **Encoder steering is not demonstrated in any model at epoch 30.** A1 has the most plausible sign of it with good texture: 48/43 at R, 53/50 at C, 55/47 at U2; deformation is flat.

## Effects

| quantity | removing routing, at x10 / at x1 | x10 to x1, with / without routing | interaction |
|---|---|---|---|
| texture h2 at C, linear | +32.2 / +1.4 | +36.1 / +5.3 | -30.8 |
| texture h2 at C, mlp | +28.0 / -2.0 | +35.7 / +5.8 | -30.0 |
| texture h2 at U2, linear | +30.3 / -1.1 | +33.3 / +2.0 | -31.3 |
| texture h2 at U2, mlp | +30.1 / +1.4 | +31.5 / +2.8 | -28.7 |
| deformation h1 at C, linear | +5.0 / -0.9 | +11.4 / +5.6 | -5.9 |
| deformation h1 at C, mlp | +2.2 / -0.9 | +8.4 / +5.3 | -3.1 |
| deformation h1 at U1, linear | +1.4 / -0.6 | +8.3 / +6.3 | -2.0 |
| deformation h1 at U1, mlp | -1.6 / -4.0 | +8.0 / +5.6 | -2.4 |

## Encoders

| quantity | A10 | N10 | A1 | N1 | P |
|---|---|---|---|---|---|
| texture in h2 at R | 15.1/11.1 [13.5/11.0] | 43.2/34.8 [40.0/33.5] | 48.3/43.0 [48.5/42.0] | 53.1/48.5 [53.5/46.5] | - |
| texture in h2 at C | 17.3/13.8 [16.5/13.0] | 49.5/41.8 [46.5/37.0] | 53.4/49.5 [57.0/52.0] | 54.8/47.6 [56.0/43.0] | 58.1/52.2 [58.5/49.0] |
| texture in h2 at U2 | 21.6/15.8 [27.0/17.5] | 51.9/45.9 [51.5/39.5] | 54.9/47.3 [59.0/52.0] | 53.9/48.7 [57.5/45.5] | - |
| deformation in h1 at R | 31.0/42.7 [30.0/43.0] | 39.9/53.5 [40.5/52.0] | 46.8/60.4 [46.0/60.0] | 47.2/58.3 [47.0/59.0] | - |
| deformation in h1 at C | 36.8/54.2 [35.5/55.0] | 41.8/56.3 [41.5/58.5] | 48.3/62.5 [47.5/61.5] | 47.4/61.6 [43.0/61.5] | 48.4/54.7 [54.0/53.5] |
| deformation in h1 at U1 | 40.0/55.7 [42.5/60.0] | 41.5/54.1 [37.0/56.0] | 48.3/63.7 [48.0/64.0] | 47.8/59.7 [44.0/62.0] | - |
| shape in h1 at C | 87.4/84.6 [86.5/81.0] | 91.7/90.2 [90.0/91.0] | 91.9/90.6 [94.0/92.0] | 91.8/91.3 [90.5/92.5] | 91.9/90.9 [92.0/91.0] |
| shape in h2 at C | 100.0/99.9 [100.0/99.5] | 99.8/99.3 [100.0/99.5] | 99.9/99.9 [100.0/100.0] | 99.9/98.9 [100.0/98.5] | 99.4/99.4 [99.0/99.0] |

## Heads: wanted and unwanted information (no removal in any model)

| quantity | A10 | N10 | A1 | N1 | P |
|---|---|---|---|---|---|
| shape in r1 at C | 85.9/85.7 [82.5/82.5] | 90.0/90.4 [90.5/91.5] | 91.0/89.9 [93.0/89.5] | 91.4/90.3 [92.0/93.0] | 90.6/89.5 [90.5/90.0] |
| shape in r2 at C | 100.0/99.6 [100.0/99.5] | 99.8/99.6 [99.0/99.0] | 99.2/99.1 [100.0/99.0] | 99.8/98.8 [99.5/99.5] | 99.0/99.0 [99.0/98.5] |
| deformation in u1 at C | 45.2/59.2 [52.0/64.5] | 46.6/57.6 [47.5/55.0] | 52.8/64.5 [49.5/64.5] | 50.4/64.3 [47.0/64.5] | 50.4/63.4 [54.0/64.5] |
| deformation in u1 at U1 | 48.5/60.0 [49.0/63.5] | 46.7/56.8 [47.5/58.0] | 51.6/64.2 [49.0/66.5] | 51.2/63.4 [47.0/63.5] | - |
| texture in u2 at C | 14.4/14.1 [14.0/10.5] | 40.5/35.5 [36.0/34.0] | 48.3/47.7 [48.0/44.5] | 43.5/43.0 [47.0/44.5] | 48.8/50.7 [47.0/52.0] |
| texture in u2 at U2 | 15.0/15.5 [16.5/13.0] | 40.7/39.7 [39.0/38.5] | 50.1/48.5 [54.5/51.5] | 44.4/42.3 [42.0/45.5] | - |
| deformation in r1 at C | 44.9/48.5 [50.5/48.0] | 47.8/49.3 [49.5/45.0] | 52.1/52.9 [49.5/55.0] | 52.1/58.0 [51.0/57.0] | 50.9/55.3 [57.5/57.5] |
| texture in r2 at C | 15.4/11.7 [16.0/14.0] | 41.4/39.2 [39.0/35.5] | 48.9/46.9 [45.5/44.0] | 48.1/46.7 [46.0/40.0] | 53.1/48.6 [49.0/43.0] |
| shape in u1 at C | 85.3/87.1 [81.5/84.0] | 88.4/88.8 [89.0/89.0] | 89.1/90.2 [90.5/92.5] | 89.4/90.7 [88.5/89.0] | 89.1/90.3 [89.0/88.5] |
| shape in u1 at U1 | 80.9/81.8 [77.5/82.0] | 86.5/83.6 [88.0/80.0] | 88.1/85.6 [92.0/88.0] | 89.1/89.0 [88.0/88.0] | - |
| shape in u2 at C | 99.9/99.7 [100.0/100.0] | 99.1/99.6 [99.5/99.5] | 98.6/97.7 [98.0/97.5] | 99.3/98.5 [98.5/99.0] | 98.9/98.6 [98.0/97.5] |
| shape in u2 at U2 | 99.2/98.2 [99.0/98.0] | 98.7/99.0 [99.5/98.5] | 96.4/93.6 [96.0/95.0] | 98.4/97.6 [98.0/98.0] | - |

## L_U2 on the fixed pairs, centroid (shape-only level 2.84)

| model | epoch 1 | 5 | 10 | 20 | 30 | leaves shape-only level at epoch |
|---|---|---|---|---|---|---|
| A10 | 5.52 | 4.08 | 3.47 | 3.06 | 2.70 | not by 30 |
| N10 | 4.68 | 3.52 | 2.97 | 0.94 | 0.54 | 13.9 |
| A1 | 4.61 | 3.27 | 1.61 | 0.73 | 0.48 | 8.3 |
| N1 | 4.62 | 3.50 | 1.93 | 0.75 | 0.55 | 11.1 |
| P | 4.61 | 3.18 | 1.52 | 0.66 | 0.51 | 8.3 |

## Size of h2 before normalisation (median)

| model | preference | epoch 0 | 1 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|---|---|
| A10 | C | 0.49 | 6.4e+02 | 1.6e+03 | 4.8e+03 | 1.7e+04 | 4.6e+04 |
| A10 | R | 0.49 | 9e+04 | 2.6e+04 | 8.3e+04 | 1.3e+05 | 3e+05 |
| A10 | U2 | 0.49 | 14 | 1.3e+03 | 9.2e+03 | 1.7e+05 | 8.1e+05 |
| N10 | C | 0.49 | 18 | 30 | 41 | 1e+02 | 1.2e+02 |
| N10 | R | 0.49 | 20 | 34 | 39 | 69 | 70 |
| N10 | U2 | 0.49 | 24 | 72 | 1.4e+02 | 5.3e+02 | 6.7e+02 |
| A1 | C | 0.49 | 9.7 | 6.9 | 7 | 6.3 | 6.9 |
| A1 | R | 0.49 | 9.3 | 7.4 | 7.2 | 7.4 | 7.3 |
| A1 | U2 | 0.49 | 10 | 6.2 | 10 | 9.5 | 13 |
| N1 | C | 0.49 | 11 | 7.1 | 6.4 | 7.2 | 7.1 |
| N1 | R | 0.49 | 11 | 7.4 | 6.8 | 7.4 | 7.3 |
| N1 | U2 | 0.49 | 11 | 7.2 | 7 | 8 | 8.1 |
| P | C | 0.49 | 8.8 | 7 | 5.3 | 5.3 | 5.2 |

## Limits

- One seed. The interaction needs seeds 43 and 44 before it is called established.
- Epoch 30 measures early learning. It says nothing on steering or on removal at the end of training.
- A10 and N10 give exactly the logged losses of the earlier A and AN runs, so those 200-epoch runs are their continuation.

## Recommendation

Continue A1, N1 and P to epoch 200. A1 is the candidate: does routing still produce steering when texture is learned? N1 shows what routing adds at x1, and P is the ceiling. A10 and N10 need no continuation. Then seeds 43 and 44 to epoch 30.
