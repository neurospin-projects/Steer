# EXP51 (B-linear): the variance penalty shrinks the unique information in the shared heads but does not remove it; it helps InfoNCE on new images

2026-12-23. Trifeature V2, seed 42, pilot, start = Exp48 F, only r1 and r2 trained, 1,000 updates, both arms complete. [Protocol](EXP51_protocol_within_group_variance_penalty_on_the_shared_heads.md), full numbers in `EXP51_tables.md`. Accuracy in %, held-out 3,000 [test 200]. **Linear probe = primary, MLP = secondary.** Chance: shape 6.7, deformation and texture 10.

## Verdict

- **Not a success by the prespecified rule, for either head.** The linear reduction is 10 points for deformation in r1 and 5 for texture in r2; 15 were required against both F and the control.
- **The penalty itself worked very well:** within-group variance fell from 21 % of the total to 4.5 % (r1) and 3.1 % (r2). The probes followed only partly. A smaller variance is not less information, as the protocol warned.
- **Shape is fully kept** (98.1 and 100 on both probes), with no collapse.
- **The penalty and InfoNCE do not conflict.** They cooperate on r1 and are nearly independent on r2, and InfoNCE on new images is better with the penalty.

## 1. Shared heads (linear / MLP)

| | F (before) | control, 1,000 | B-linear, 300 | B-linear, 1,000 |
|---|---|---|---|---|
| deformation in r1 (unwanted) | 67.8 / 78.0 [68.5 / 82.5] | 67.7 / 77.8 [71.5 / 84.0] | 58.7 / 71.1 [58.5 / 73.5] | **57.7 / 57.3** [61.5 / 58.0] |
| texture in r2 (unwanted) | 61.5 / 62.0 [56.0 / 61.5] | 62.2 / 59.1 [59.5 / 57.0] | 55.3 / 55.6 [49.5 / 56.0] | **56.8 / 49.8** [52.0 / 47.5] |
| shape in r1 (wanted) | 98.1 / 97.7 [97.0 / 96.5] | 98.0 / 97.9 [96.5 / 96.5] | 97.9 / 97.9 [97.0 / 96.0] | 98.1 / 98.1 [97.0 / 96.5] |
| shape in r2 (wanted) | 100 / 100 [100 / 100] | 100 / 99.9 [100 / 100] | 100 / 100 [100 / 100] | 100 / 100 [100 / 100] |

| change at 1,000, linear / MLP | against F | against the control | linear rule (-15) | MLP rule (-10) |
|---|---|---|---|---|
| deformation in r1 | -10.0 / -20.7 | -9.9 / -20.4 | fail | pass |
| texture in r2 | -4.7 / -12.2 | -5.4 / -9.3 | fail | fail (by 0.7 against the control) |

- The MLP falls more than the linear probe, the opposite of the usual "hidden from the linear probe" pattern. The linear value is stable from 300 to 1,000 updates; the MLP value was still falling.
- What remains is far above chance: at least 57 % deformation and 50-57 % texture can still be read.
- h1, h2, u1 and u2 give exactly the same probe values as F (largest difference 0.00).

**Unique heads (frozen, so identical in F, control and B-linear):**

| | linear / MLP |
|---|---|
| shape in u1 (unwanted) | 70.1 / 79.8 [69.0 / 78.0] |
| shape in u2 (unwanted) | 84.8 / 94.7 [88.5 / 92.0] |
| deformation in u1 (wanted) | 80.7 / 83.7 [83.0 / 88.0] |
| texture in u2 (wanted) | 55.0 / 65.8 [56.0 / 66.0] |

This experiment does not address the shape in the unique heads.

## 2. Variance and information (200 validation pairs)

| | F | control, 1,000 | B-linear, 1,000 |
|---|---|---|---|
| within-group / total variance, r1 | 0.209 | 0.266 | **0.045** |
| within-group / total variance, r2 | 0.209 | 0.257 | **0.031** |
| between-group variance, r1 / r2 | 0.777 / 0.768 | 0.716 / 0.716 | 0.951 / 0.956 |
| effective rank, r1 / r2 (held-out) | 66 / 66 | 72 / 71 | 34 / 28 |

Within-group variance was divided by about 4.6 in r1 and 6.6 in r2, while linear accuracy fell by 10 and 5 points. The heads have no noise and the probes rescale each dimension, so a small deformation signal is still readable.

## 3. InfoNCE and the penalty

| | control | B-linear |
|---|---|---|
| InfoNCE on the last training batch | 1.965 | 2.157 |
| InfoNCE on validation pairs (F: 2.745) | 2.810 | **2.643** |
| mean gradient cosine, r1, updates 301-1,000 | +0.10 | +0.37 |
| mean gradient cosine, r2, updates 301-1,000 | +0.03 | +0.01 |

- **InfoNCE alone gets better on training pairs and worse on new ones,** and its within-group variance grows. With the penalty the opposite happens. This fits the idea that r1 and r2 use unique information to memorise training pairs, which is not needed on new images.
- **Matched-instance retrieval stays close to chance once the shape is known** (validation: 9.5 % against 7.5 %), while same-shape retrieval is 98 % on held-out. r1 and r2 share shape and almost nothing else, so removing the unique factors costs nothing useful.
- Cleaner shared heads are slightly easier to predict from the unique heads: fresh-critic AUC 0.878 -> 0.904 for u1 and r2, 0.880 -> 0.917 for u2 and r1. The unique heads did not change.

## 4. Answers

| question | answer |
|---|---|
| Can label-free groups be used to purify the shared heads? | Partly: they give the right target and keep shape, but this penalty leaves most of the unique information readable |
| Does the reduction survive the MLP? | Yes, it is even larger for the MLP |
| Do the two objectives cooperate? | r1: yes. r2: nearly independent. No conflict in either |

## 5. For discussion (nothing built or launched)

1. **Give the shared heads a noise floor.** With a fixed noise on r, a signal smaller than the noise can no longer be read, so reducing its variance does reduce information. This can first be tested without training, by adding the same noise to the saved r1 and r2 of F, control and B-linear, and probing again. If B-linear then loses deformation and texture while keeping shape, noise belongs in training.
2. A larger alpha or more updates would shrink the variance further, but has the same weakness. Not recommended alone.
3. Nonlinear kernel variants do not address this weakness either: the information here is readable by a linear probe.

One seed: pilot result.
