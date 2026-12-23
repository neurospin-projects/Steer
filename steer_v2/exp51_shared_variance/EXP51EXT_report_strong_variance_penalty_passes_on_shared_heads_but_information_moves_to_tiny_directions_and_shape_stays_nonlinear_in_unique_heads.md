# EXP51 extension: the strong variance penalty passes on the shared heads, but the information moves to tiny directions; shape stays nonlinearly readable in the unique heads

2026-12-23. Trifeature V2, seed 42, pilot (job 274700, complete). Start = Exp48 F, encoders frozen, four heads trained for 1,000 updates, four configurations on identical batches. [Protocol](EXP51EXT_protocol_linear_and_whitened_variance_removal_on_all_four_heads.md); full numbers in `EXP51EXT_tables.md`. Accuracy in %, **linear (primary) / MLP (secondary), held-out 3,000 [test 200]**. Chance: shape 6.7, deformation and texture 10.

## Verdict

**No configuration succeeds on all four heads.**

| configuration | r1 | r2 | u1 | u2 |
|---|---|---|---|---|
| B-linear (1) | insufficient | insufficient | insufficient | hidden from the linear probe only |
| B-linear strong (5) | **passes** | **passes** (fragile, see below) | hidden from the linear probe only | hidden from the linear probe only |
| B-whitened (1) | insufficient | insufficient | insufficient; not tested | hidden from the linear probe only |

1. **Shared heads:** the strong penalty meets the prespecified rule on r1 and r2 with shape intact. It is not full removal: the unique factor remains readable, mostly in directions with almost no variance.
2. **Unique heads:** shape falls sharply for the linear probe in u2, partly in u1, but the MLP still reads 75-90 %. By our definition shape is not removed. Deformation and texture are preserved everywhere.
3. **Whitening** did not remove anything from r1 or r2.

## Unique heads: shape and wanted factor (update 1,000)

| configuration | shape in u1 | deformation in u1 | shape in u2 | texture in u2 |
|---|---|---|---|---|
| F (start) | 70.1 / 79.8 [69.0 / 78.0] | 80.7 / 83.7 [83.0 / 88.0] | 84.8 / 94.7 [88.5 / 92.0] | 55.0 / 65.8 [56.0 / 66.0] |
| control | 71.7 / 78.7 [64.5 / 78.5] | 78.7 / 84.1 [82.0 / 90.0] | 79.3 / 93.0 [75.5 / 92.5] | 58.8 / 65.6 [56.5 / 64.5] |
| B-linear | 67.2 / 76.7 [57.5 / 75.5] | 80.4 / 84.0 [85.0 / 90.0] | 29.0 / 90.2 [22.0 / 89.5] | 60.7 / 64.7 [57.5 / 64.5] |
| B-linear strong | 52.6 / 75.1 [50.0 / 75.5] | 80.1 / 83.7 [83.0 / 89.0] | 21.8 / 87.6 [19.0 / 89.0] | 60.4 / 64.7 [60.5 / 67.0] |
| B-whitened | 64.2 / 76.1 [60.5 / 75.5] | 80.3 / 84.6 [85.0 / 90.5] | 23.2 / 88.2 [21.0 / 87.5] | 60.5 / 64.6 [60.5 / 64.0] |

**Why the MLP still reads shape.** The penalty compares only the mean of each shape group. When the means coincide, a linear probe has little left, but the groups can still differ in spread or in the arrangement of their points, which an MLP can use. With the strong penalty, the between-group share of variance in u2 is 0.1 % and the MLP still reads 87.6. This mechanism is an interpretation; the probe results are measured.

**Comparison with CLUB (Exp49, update 165, same start):** CLUB brought shape in u2 to 35.5 / 40.4, so both probes fell. The variance penalty reaches a lower linear value (21.8) but leaves the MLP at 87.6. On u1, CLUB failed (80.5 / 81.8); the strong penalty lowers the linear probe to 52.6 with deformation kept, but not the MLP.

## Shared heads (update 1,000)

| configuration | shape in r1 | deformation in r1 | shape in r2 | texture in r2 |
|---|---|---|---|---|
| F (start) | 98.1 / 97.7 [97.0 / 96.5] | 67.8 / 78.0 [68.5 / 82.5] | 100.0 / 100.0 [100.0 / 100.0] | 61.5 / 62.0 [56.0 / 61.5] |
| control | 98.1 / 97.6 [97.5 / 96.5] | 68.1 / 78.6 [70.0 / 83.5] | 100.0 / 99.9 [100.0 / 100.0] | 59.9 / 58.1 [60.0 / 56.0] |
| B-linear | 98.1 / 98.1 [96.5 / 96.5] | 55.8 / 58.6 [60.0 / 60.0] | 100.0 / 100.0 [100.0 / 100.0] | 52.8 / 41.6 [48.0 / 39.5] |
| B-linear strong | 98.2 / 98.2 [96.5 / 96.5] | **44.1 / 29.0** [51.5 / 26.0] | 100.0 / 100.0 [100.0 / 100.0] | **38.7 / 26.9** [35.5 / 24.0] |
| B-whitened | 98.0 / 97.9 [97.0 / 97.0] | 67.2 / 78.7 [71.0 / 80.0] | 100.0 / 100.0 [100.0 / 100.0] | 62.4 / 61.0 [59.0 / 59.0] |

- B-linear repeats the first Exp51 run on r1 (57.7 / 57.3 there); on r2 the MLP value is lower than before (49.8 there).
- With the strong penalty the unique factors still fell between updates 300 and 1,000 (r1 50.7 to 44.1, r2 48.4 to 38.7, linear), so 1,000 updates is not an end point.
- Validation InfoNCE improves with both linear penalties (2.798 control, 2.643 and 2.664), as in Exp51.

### The remaining information sits in tiny directions

B-linear strong, final model. "Main" = directions with variance of at least 1e-4; "tiny" = the others.

| head | directions main / tiny | variance in tiny | unwanted, whole head | unwanted, main | unwanted, tiny |
|---|---|---|---|---|---|
| r1 (deformation) | 15 / 113 | 0.14 % | 44.1 / 29.0 | 15.1 / 20.4 | **45.0 / 57.6** |
| r2 (texture) | 14 / 114 | 0.05 % | 38.7 / 26.9 | 10.1 / 15.9 | **47.0 / 40.5** |

- The main directions are close to what we want: shape 97.6 / 97.1 (r1) and 100 / 100 (r2), with the unique factor near chance for the linear probe.
- The rest was not deleted: it was compressed into about 0.1 % of the variance.
- **This weakens the two passes.** A probe given only the tiny directions reads more than a probe given the whole head, so the whole-head probes underestimate what is left. Taking the best reading of any probe, deformation in r1 is still 20 points below F (57.6 against 78.0), but texture in r2 is only 14.5 points below F and 12.9 below the control for the linear probe (47.0 against 61.5 and 59.9), which would miss the 15-point margin. This check was made after seeing the results; the prespecified verdict stays "passes".

## Whitening

- **On r1 and r2** its gradient was strong enough to test it (41 % and 33 % of the contrastive gradient). The penalty fell from 0.90 to 0.78 (r1) and from 0.89 to 0.75 (r2), while 15 and 18 directions fell below eps. No factor was removed: the main part of the head still reads 65.7 / 74.5 (deformation) and 63.0 / 60.6 (texture).
- **Escape, by the prespecified rule: not concluded**, because the unwanted factor did not fall even in the part seen by the penalty. The penalty was lowered by collapsing directions that mattered little for the unwanted factor, the route predicted in the protocol. The clear escape into tiny directions happened with B-linear strong.
- **On u2** it behaves like B-linear strong: linear 23.2, MLP 88.2.
- **On u1** its gradient was 4.6 % of the contrastive one, just under the 5 % limit: not tested. On u2 it was 10.5 %, more than the short local test had suggested.

## Dependence measured by new critics (AUC, held-out; 0.5 = none)

| configuration | u1, r2 | u2, r1 | u1, r1 | u2, r2 |
|---|---|---|---|---|
| F (start) | 0.878 | 0.880 | 0.988 | 0.998 |
| control | 0.879 | 0.873 | 0.989 | 0.998 |
| B-linear | 0.882 | 0.860 | 0.899 | 0.879 |
| B-linear strong | 0.893 | 0.800 | 0.905 | 0.887 |
| B-whitened | 0.857 | 0.761 | 0.985 | 0.997 |

u1 stays as dependent on r2 as before. u2 becomes less dependent on r1, but less than with CLUB (0.622). The fall between heads of the same modality comes with the linear penalties, which cleaned the main directions of r1 and r2.

## Checks

- Encoders unchanged: probe change 0.00, parameter change 0. Verification passed on the cluster.
- 15 balanced groups found without labels for each modality.
- No collapse. Effective rank of r1 / r2 with the strong penalty: 66 / 66 to 19 / 16, close to the 14 directions needed to separate 15 groups.
- The removal gradient mildly opposes InfoNCE on r1 and r2 with the strong penalty (cosine -0.17 to -0.31) and is nearly independent of the contrastive gradient on u1 and u2.

## Conclusions and limits

- **Shared heads:** the linear penalty concentrates r1 and r2 on shape and keeps InfoNCE healthy. Without noise or truncation, the small remainder stays readable.
- **Unique heads:** matching group means is not enough. CLUB remains the only tested method that lowered both probes in u2; no tested method has done so in u1.
- One seed. Groups are nearly perfect here because shape is clearly clustered; real data may not offer that.

## Options for discussion (nothing launched)

1. **Keep only the main directions of r1 and r2**, or add fixed noise to saved heads, then probe again. No training. It tests directly whether the remainder matters. *Recommended first.*
2. **Unique heads:** a penalty on whole group distributions rather than means (nonlinear kernel), or the linear penalty combined with CLUB. Both need your decision, since nonlinear kernels were reserved for discussion.
3. Read the Exp49 extension first: it tests whether CLUB can clean u1 once mining is off.
