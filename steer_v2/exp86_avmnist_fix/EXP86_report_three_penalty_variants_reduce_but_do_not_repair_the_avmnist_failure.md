# EXP86 report: three penalty variants reduce but do not repair the AV-MNIST failure of 54E

2026-12-27. Protocol: `EXP86_PROTOCOL.md` (written before the runs; Additions 1 and 2 written before the runs of the whitened penalty and of the half-strength penalty).

## Result
- **Negative.** No variant (centred outputs, whitened outputs, original penalty at half strength) passes the unchanged training check with both 5 and 15 preferences per update. Under the protocol the six final runs (seeds 42 to 44) were not launched, and no digit accuracy was computed.
- **Cause located.** The damage is carried by the shared (R) adapters. Switching them off at the centroid brings the unique loss of the image back to 0.28 to 0.33 in all nine penalised runs examined.
- **Closed.** By the rule of Addition 2, the original 54E is kept, the failure is reported as a limitation, and no other strength is tried.
- Seven pilots on seed 41, which is not a reported seed. One seed per variant: differences between variants are descriptive.

## Pilots: L_U1 at the centroid on validation recordings
The check fails if the loss at epoch 100 exceeds that at epoch 10 by more than 0.02.

| Penalty | Preferences per update | Epoch 10 | 30 | 50 | 70 | 100 | Rise | Check |
|---|---|---|---|---|---|---|---|---|
| original 54E | 5 | 0.388 | 0.433 | 0.529 | 0.577 | 0.592 | +0.204 | fails |
| centred (54Ec) | 5 | 0.388 | 0.397 | 0.482 | 0.510 | 0.522 | +0.134 | fails |
| centred (54Ec) | 15 | 0.378 | 0.375 | 0.378 | 0.378 | 0.377 | -0.001 | passes |
| whitened (54Ew) | 5 | 0.388 | 0.371 | 0.392 | 0.403 | 0.411 | +0.023 | fails |
| whitened (54Ew) | 15 | 0.378 | 0.363 | 0.379 | 0.417 | 0.430 | +0.052 | fails |
| half strength (54Eh) | 5 | 0.388 | 0.389 | 0.436 | 0.473 | 0.492 | +0.104 | fails |
| half strength (54Eh) | 15 | 0.378 | 0.380 | 0.419 | 0.459 | 0.490 | +0.112 | fails |

The original penalty with 15 preferences was not run on seed 41, so the 15-preference pilots have no control on the same seed (seeds 42 to 44: +0.134 to +0.378). L_R and L_U2 stay stable in every pilot. The limit of 0.02 was not changed after seeing +0.023.

## Two controls after the pilots (exploratory, `diag86d.py`, training recordings, no digit label)
"Directions" is the participation ratio of the centred encoder outputs. "Below the floor" is the share of directions whose variance is under the fixed floor of the whitening (0.01 x mean eigenvalue): these are not equalised.

| Run, preferences per update | L_U1, epoch 10 | L_U1, end | L_U1, end, R adapters off | Directions at R, image | Directions at R, audio | Below the floor at R, image |
|---|---|---|---|---|---|---|
| A1 (no penalty), seed 42, 15 | 0.360 | 0.234 | 0.240 | 5.8 | 16.9 | 38 % |
| 54E, seed 42, 15 | 0.357 | 0.553 | 0.300 | 1.8 | 1.1 | 50 % |
| 54E, seed 43, 15 | 0.374 | 0.738 | 0.322 | 1.8 | 1.2 | 52 % |
| 54E, seed 41, 5 | 0.376 | 0.570 | 0.325 | 1.7 | 1.2 | 52 % |
| centred, seed 41, 5 | 0.376 | 0.495 | 0.305 | 1.0 | 1.0 | 87 % |
| centred, seed 41, 15 | 0.365 | 0.357 | 0.283 | 1.1 | 1.0 | 80 % |
| whitened, seed 41, 5 | 0.376 | 0.383 | 0.295 | 1.2 | 3.3 | 78 % |
| whitened, seed 41, 15 | 0.364 | 0.408 | 0.298 | 1.1 | 3.3 | 83 % |
| half strength, seed 41, 5 | 0.376 | 0.473 | 0.305 | 1.8 | 1.3 | 53 % |
| half strength, seed 41, 15 | 0.365 | 0.472 | 0.290 | 1.6 | 1.2 | 51 % |

1. **The R adapters cause the rise.** At the centroid the penalty is constant and gives no gradient. It enlarges the R adapters at the other preferences, and they are still active with weight 1/3 at the centroid. With exclusive routing, L_U1 trains only the U adapters and the u1 head, so no objective protects the unique information from the R adapters. Without a penalty (A1) this does not happen.
2. **The collapse at R is due to the penalty.** The image encoder of A1 keeps about 6 directions at R and its audio encoder about 17. All penalised runs keep 1.0 to 3.3.
3. **The whitening has a loophole.** Once one direction dominates, most of the others fall below the fixed floor and are not equalised any more. The collapse can start again. Whitening does keep more directions at U1 and U2.
4. Switching off only the last R adapter does not repair the loss (0.39 to 0.97): the damage is spread over the layers.

5. **Half the strength gives about half the rise** with 5 preferences (+0.104 against +0.204), with the same collapse at R. The failure scales with the penalty; it does not disappear at this strength.

## Limits
- Switching adapters off is a test on trained models whose heads were trained with them. It locates the damage; it is not a trained alternative.
- The collapse at R alone does not decide the check: the centred run with 15 preferences passes with the same collapse.
- All variants were designed after seeing the failure, and exist on AV-MNIST only.

## What this means for the paper
54E on AV-MNIST stays as reported in EXP72 and EXP85: all runs kept, training check failed on U1, digit accuracy on four heads level with P and A1 (71.4, 71.3, 71.4 at 100 % of the labels). The failure is a limitation with a located cause.
