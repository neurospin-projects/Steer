# EXP51 kernel extension (B-nonlinear): the kernel penalty does not remove nonlinear shape from the unique heads, but it cleans the main directions of the shared heads

2026-12-23. Trifeature V2, seed 42, pilot (job 276977, complete). Start = B-linear strong for all three configurations; encoders frozen, four heads trained for 1,000 updates. [Protocol](EXP51KERNEL_protocol_kernel_variance_removal_on_all_four_heads_from_B_linear_strong.md); full numbers in `EXP51KERNEL_tables.md`. Accuracy in %, **linear (primary) / MLP (secondary), held-out 3,000 [test 200]**. Chance: shape 6.7, deformation and texture 10.

## Verdict

**No head meets the prespecified rule: "no sufficient reduction" in r1, r2, u1 and u2.** The answer to the main question is no.

1. **u1 and u2:** the MLP still reads shape at 75.0 and 80.9. Against the continued linear penalty, the highest MLP reading changes by +0.5 (u1) and -3.2 (u2) points; the rule asked for -10. In u1 the linear reading is worse (62.0 against 48.7).
2. **The kernel penalty itself hardly moved in u1 and u2.** The heads never reached matched distributions, so this run shows that the method at weight 5 fails, not that matching distributions would fail.
3. **r1 and r2:** the main directions are now at chance for both probes. The unique information that remains is in the tiny directions.
4. Deformation, texture and shared shape are preserved. InfoNCE stays healthy.

## Unique heads (update 1,000)

| configuration | shape in u1 | deformation in u1 | shape in u2 | texture in u2 |
|---|---|---|---|---|
| start | 52.6 / 75.1 [50.0 / 75.5] | 80.1 / 83.7 [83.0 / 89.0] | 21.8 / 87.6 [19.0 / 89.0] | 60.4 / 64.7 [60.5 / 67.0] |
| control, no penalty | 69.7 / 75.8 [63.0 / 73.0] | 80.3 / 83.5 [84.0 / 87.0] | 50.9 / 89.4 [48.5 / 84.5] | 57.9 / 66.2 [59.0 / 66.5] |
| B-linear strong | 48.7 / 73.9 [51.5 / 72.0] | 80.2 / 83.6 [86.0 / 88.5] | 21.9 / 82.0 [20.5 / 81.5] | 60.1 / 66.3 [59.5 / 65.5] |
| **B-nonlinear strong** | 62.0 / 75.0 [56.5 / 76.0] | 80.5 / 84.3 [83.5 / 89.0] | 22.6 / 80.9 [20.0 / 80.0] | 59.4 / 65.5 [58.0 / 65.0] |

### Why it did not work: the penalty was not minimised

| head | kernel penalty: start | control | B-linear | B-nonlinear | random groups (floor) | removal / contrastive gradient, B-nonlinear (B-linear) |
|---|---|---|---|---|---|---|
| u1 | 0.0141 | 0.0283 | 0.0130 | **0.0178** | 0.0037 | 0.09 (0.19) |
| u2 | 0.0070 | 0.0096 | 0.0068 | **0.0064** | 0.0037 | 0.08 (0.27) |

- In u1 the kernel penalty **rose** from 0.0141 to 0.0178 although it was being minimised. In u2 it fell only from 0.0070 to 0.0064.
- At the same nominal weight, the kernel gradient is 8-9 % of the contrastive gradient, against 19-27 % for the linear penalty. This is above our 5 % limit for "tested", but too weak to win. That limit was too lenient.
- **The kernel gradient is almost the linear gradient** (cosine 0.96 in both heads). In these 128-d heads it mainly pushes on the group means again. The separation of groups with equal means, which worked in the artificial check, contributes little to the actual direction of the update.
- The groups remain clearly different at the finest scale (127 and 166 standard deviations from random groups), which fits the MLP result.

**Comparison with CLUB (Exp49, u2):** shape 35.5 / 40.4 with texture kept. CLUB is still the only tested method that lowers both probes in u2.

## Shared heads (update 1,000)

| configuration | shape in r1 | deformation in r1 | shape in r2 | texture in r2 |
|---|---|---|---|---|
| start | 98.2 / 98.2 [96.5 / 96.5] | 44.1 / 29.0 [51.5 / 26.0] | 100.0 / 100.0 [100.0 / 100.0] | 38.7 / 26.9 [35.5 / 24.0] |
| control, no penalty | 98.3 / 98.2 [98.0 / 96.5] | 65.9 / 68.6 [70.0 / 74.0] | 100.0 / 100.0 [100.0 / 100.0] | 63.5 / 60.1 [56.5 / 54.0] |
| B-linear strong | 98.3 / 98.3 [97.0 / 97.0] | 40.1 / 28.4 [44.5 / 28.5] | 100.0 / 100.0 [100.0 / 100.0] | 45.1 / 18.9 [39.5 / 17.0] |
| **B-nonlinear strong** | 98.4 / 98.2 [98.0 / 97.5] | 35.4 / 13.9 [32.0 / 16.5] | 100.0 / 100.0 [100.0 / 100.0] | 39.3 / 11.1 [41.0 / 7.5] |

The low MLP values of the whole head are misleading. Splitting the head by variance shows where the information is:

| configuration | deformation in r1, main | r1, tiny | texture in r2, main | r2, tiny |
|---|---|---|---|---|
| start | 15.1 / 20.4 | 45.0 / 57.6 | 10.1 / 15.9 | 47.0 / 40.5 |
| B-linear strong | 15.1 / 22.5 | 43.8 / 58.2 | 10.4 / 13.2 | 50.2 / 50.0 |
| **B-nonlinear strong** | **10.8 / 11.1** | 48.6 / 57.1 | **10.0 / 11.5** | 44.7 / 41.8 |

- **Main directions (13 in each head): at chance** for both probes. This is cleaner than with the linear penalty, where the MLP still read 22.5 in r1. Shape stays readable there: 98.3 / 97.8 [98.0 / 97.0] in r1 and 100.0 / 100.0 [100.0 / 100.0] in r2.
- **Tiny directions (115): unchanged.** A fixed-bandwidth kernel does not stop information from hiding there, as stated in the protocol. PCA is what removes it (previous report).

## The control: removal does not last without the penalty

After 1,000 updates with the contrastive objectives alone, deformation in r1 returns to 65.9 / 68.6, texture in r2 to 63.5 / 60.1, and linear shape to 69.7 in u1 and 50.9 in u2. Any later training stage, including steering, must keep a removal term or freeze the cleaned heads.

## Checks

- Encoders unchanged (0.00 points, parameter change 0). V_k = W_k + B_k held at every evaluation. Verification passed on the cluster.
- No collapse. Validation InfoNCE: 2.650 (control 2.675, B-linear 2.638). Same-shape retrieval 98.3 %.
- Fresh critics (AUC): u2 with r1 0.800 to 0.782; u1 with r2 0.893 to 0.890. Dependence is almost unchanged.

## Against the expectations written beforehand

- "The MLP reading of shape in u2 falls clearly": **wrong** (87.6 to 80.9, and 82.0 with the linear penalty).
- "r1, r2: further reduction, remainder in tiny directions": correct. "Control: information returns": correct. InfoNCE was not damaged.

## Limits

One seed, one weight, one kernel. A larger weight on u1 and u2 might behave differently; nothing here tests it.

## Options for discussion (nothing launched)

1. **Unique heads: return to CLUB.** It already lowers both probes in u2. The Exp49 extension, already built, tests u1 without mining and continues u2. *Recommended next.*
2. **Shared heads: apply the 14-component adaptive PCA to the B-nonlinear model.** No training. Its main directions are at chance, so this could pass the rule that B-linear strong + PCA narrowly missed on r1.
3. Raise the kernel weight on u1 and u2 to match the linear gradient. Lower priority, because its direction is almost the linear one.
