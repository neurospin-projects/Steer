# STEER_EXP50 diagnostic: does the removal penalty see the shape left in the unique heads?

Written 2026-12-24, before any result of `diag50.py` on the trained models. The code was tested on barely trained stand-in weights only. Six finished Trifeature runs, seed 42: STEER_EXP50 A, B, C, D and STEER_EXP50_HEADS A, B. No model is trained or changed. Labels are used for diagnosis only.

## Already known from the training logs (medians over the last 20 % of training)

| Head, run | centroid | own vertex | centroid, shuffled reference |
|---|---|---|---|
| u1, C | 0.0134 | 0.0086 | 0.0003 |
| u1, D | 0.0132 | 0.0107 | 0.0003 |
| u2, C | 0.0162 | 0.0020 | -0.0002 |
| u2, D | 0.0068 | 0.0013 | -0.0001 |

The penalty is small at the centroid, but clearly above the shuffled reference, and for u2 about 5 to 8 times its value at the own vertex. The values 0.002-0.003 quoted before for u2 were averages over training preferences, and the centroid is not one of them.

## Measurements

1. Penalty of the four heads at C, R, U1, U2 on 75 training batches, with the learned, oracle (same shape) and shuffled references. All runs use the continuous formula, also A and B.
2. The same for u1 and u2 at the centroid after projecting out the shape class means, with fresh linear and MLP probes.
3. Cosine between a descent step on the penalty (head parameters) and the direction that raises the loss of a fixed shape probe, linear and MLP, and of a fixed probe of the wanted factor.
4. A throwaway copy of the head follows only the penalty for 600 updates on frozen encoder features, with each reference. The kernel width follows the head, so shrinking its output does not lower the penalty. Then fresh probes.

## Rules, per run and head, at the centroid (held-out 3,000; test 200 reported)

| Reading | Condition |
|---|---|
| Penalty does not see the shape | learned minus shuffled below 2 batch SD, while shape is above 20 |
| The reference limits it | oracle penalty at least twice the learned one (both minus shuffled), or following the oracle lowers shape by 10 points more (MLP) |
| **Estimator insensitive** | following the learned penalty leaves at most 25 % of it, and shape falls by less than 10 points (MLP) |
| **Responds, so optimisation or trade-off** | following the penalty lowers shape by at least 10 points (MLP). The fall of the wanted factor is reported next to it |
| Undecided | the penalty does not fall by 75 % and shape does not fall |
| Nonlinear part seen | after step 2, oracle minus shuffled at least 2 batch SD. Read only if the linear probe is at most 30 and the MLP at least 30 |

## Limits

Step 4 moves the head only. It cannot tell whether the encoder could remove more, and it leaves out the acquisition loss. Cosines are small in a space with many parameters and are read against the shuffled reference. The projection of step 2 uses labels and is not a proposed method. One seed.
