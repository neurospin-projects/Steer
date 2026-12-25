# EXP70 and EXP71: removal through the adapters only, or through the heads only (design, NOT launched)

2026-12-25. Code and gradient checks ready. No training started.

## What 54E does today (read in the code, confirmed by gradients)
`train54.accumulate` (TriFeature), `obj53.step` (real data).

| Gradient | Base encoder | R adapters | U adapters | Heads |
|---|---|---|---|---|
| L_R | yes | yes | no | r1, r2 |
| L_U1, L_U2 | yes (own encoder) | no | yes (own encoder) | u1 or u2 |
| Encoder penalty P_i | **yes** | yes, scaled by l_R | yes, scaled by l_Ui | no |

- gamma_i is calibrated on the **base** gradients.
- The penalty cancels at the centroid (l_R = l_Ui), but the other 15 preferences still push the base.
- Applied removal / acquisition ratio (seed 42, M1 / M2): at R 1.03 / 1.05 (UR-FUNNY), 0.79 / 0.93 (MOSEI); at U 0.16 / 0.06 and 0.32 / 0.06. **Removal is strong at R and weak at U.** One gamma per encoder is needed for the cancellation, so this asymmetry stays in Exp70.

## Why Exp70
At the centroid 54E's encoders are below A1 although the penalty is zero there: MM-IMDb -4.5 / -2.3 AP (few / all labels), TriFeature -1.9 / -1.5, MOSEI -0.5 to -1.5. Something shared was damaged: the base, or the adapters, which are also active at the centroid (weights 1/3). **Exp69 cannot tell which.** If it is the adapters, Exp70 will not help.

## Exp70 (54E_iso)
- P_i goes to the two adapter families of encoder i only. Acquisition, routing, ramp, optimiser, schedule: unchanged.
- gamma_i calibrated on the parameters the penalty can move: R adapters at R, U adapters at Ui. Same ratio rule. Otherwise the ratio would refer to gradients that are never applied.
- `iso70.py`, `train70.py`: the existing trainers are not edited; one expression per function is replaced in memory, with a stop if it is not found exactly once.

**Rules, fixed now** (against the existing A1 and 54E, same seeds, few and all labels; TriFeature and MM-IMDb):

| | Question | Success |
|---|---|---|
| S1 | Base protected? | [h1, h2] at the centroid at most 0.5 below A1 |
| S2 | Span kept? | reproducible span on four heads at least 1 point and at least half of 54E's, three seeds positive |
| S3 | Upward? | reproducible best - centroid at least 1 point and above 54E's, three seeds positive |
| S4 | Per task? | per task - common preference: interval above 0, three seeds positive |

- S1 and S2 without S3: a cleaner 54E with the same limit; the formulation of the penalty is the problem. S1 without S2: the span needed the damaged base. S1 fails: the damage is in the adapters.
- Risks: rank-4 adapters may be too small to remove anything; the collapse at R may move into the R adapters, which are also active at the centroid.
- **Cheap test first (no training, not run):** exchange base and adapters between A1 and 54E of the same seed and evaluate the centroid. If A1's base with 54E's adapters is as bad as 54E, Exp70 is pointless. The two parts were not trained together, so only a large effect is readable.

## Exp71
Same four head penalties as C1 (r: within-group share, u: between-group share), new destination of their gradient:

| Variant | Heads | Adapters of the objective | Base |
|---|---|---|---|
| C1 (exists, seed 42) | yes | yes | yes |
| `--to adapters` | yes | yes | no |
| `--to heads` | yes | no | no |

- **`heads` cannot steer.** Heads do not receive the preference; the encoder would be exactly A1's. At best it cleans the heads equally at every preference. It tests isolation, not steering, and goes against the objective "steering in the encoder as well".
- Evidence so far: C1 cleaned r1, r2 and u2, not u1, without steering. In Exp69 shape in its u2 is 14 at the centroid and 86 at R.
- TriFeature only: the trainer of the real datasets has no head penalties.
- Rule: shape in u1 and u2 at the centroid falls by at least 20 points against A1 with linear **and** nonlinear probes on both test sets, own factor at most 3 below A1, four heads at most 0.5 below A1. "Removed" additionally needs a fresh critic at chance.

## Checks done
`verify7071.py` (double precision, random images) and `verify70real.py` (one UR-FUNNY batch): PASS.
- Exp70: base and head gradients = A1 exactly; adapter gradients = 54E exactly; at R only R adapters, at U only U adapters receive removal; the penalty cancels at the centroid.
- Exp71: `heads` leaves the encoder gradient equal to A1; `adapters` protects the base; the rest = C1.
- **Not done:** job script and dry run of the trainers up to the first batch with the Slurm arguments. Required before submission.

## Cost (H100, from measured runs of 54E, C1 and Exp69)
| Step | Runs | Training each | GPU hours with evaluation | Elapsed if all run together |
|---|---|---|---|---|
| Exp70 TriFeature | 3 seeds | 68 min | 3.7 | 1.3 h |
| Exp70 MM-IMDb | 3 seeds | 73 min | 3.9 | 1.4 h |
| Exp70 UR-FUNNY (own) | 3 seeds | 30 min | 1.7 | 0.6 h |
| Exp70 MOSEI (own) | 3 seeds | 210 min | 10.8 | 3.6 h |
| Exp71 TriFeature, 2 destinations | 6 | 53 min | 5.7 | 1.0 h |
| C1 seeds 43, 44 (missing reference) | 2 | 53 min | 1.9 | 1.0 h |

Queue time not included.

## Recommendation
Exchange test, then Exp70 on TriFeature and MM-IMDb (7.6 GPU hours). MOSEI and UR-FUNNY only if S1-S3 pass on MM-IMDb. Exp71 `--to adapters` only if Exp70 passes S1 but u1 and u2 still contain shape; I advise against `--to heads`.
