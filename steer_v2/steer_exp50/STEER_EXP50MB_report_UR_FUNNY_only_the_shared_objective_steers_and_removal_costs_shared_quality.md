# STEER_EXP50 on UR-FUNNY: only the shared objective steers, and removal costs shared quality

2026-12-24. Seed 42, one run each: A = control, B = removal. MOSEI multitask is still training and is not covered. [Protocol](STEER_EXP50MB_protocol_steer_exp50_on_MOSEI_multitask_and_UR_FUNNY.md); [tables](STEER_EXP50MB_tables_UR_FUNNY.md). There are no factor labels here, so the measures are the held-out objectives.

## 1. Does a preference improve its own objective?

Gain = loss at the centroid minus loss at the own vertex; it must exceed 2 seed SD (from Exp39 B).

| objective | 2 seed SD | A | B | steers |
|---|---|---|---|---|
| shared, L_R | 0.089 | **+0.160** | **+0.134** | **yes, both** |
| unique vision, L_U1 | 0.724 | +0.107 | +0.170 | no |
| unique text, L_U2 | 0.054 | -0.008 | -0.016 | no |

- The encoders move between the shared and unique ends (CKA 0.49-0.73), but **the U1 and U2 vertices give almost the same encoders** (0.97 in both modalities). The seed variation of L_U1 is so large that this rule can hardly detect an effect there.
- Exp39 B, the same model without conditional negatives, shows the same pattern.

## 2. Does removal lower the shared information in the unique heads?

| R2, linear / MLP (test) | A centroid | B centroid | A own vertex | B own vertex |
|---|---|---|---|---|
| u1 from r2 | 0.071 / 0.005 | 0.020 / -0.028 | 0.068 / 0.012 | 0.014 / -0.031 |
| u2 from r1 | 0.019 / -0.012 | 0.004 / -0.028 | 0.020 / -0.020 | 0.002 / -0.036 |

- **The rule is met for both heads**, but A was already close to zero, so there was little to remove.
- **The cost rule fails:** B's own objectives at the own vertices are 7.7 % worse for L_R and 7.2 % worse for L_U2 (limit 5 %), and 4.9 % better for L_U1.
- **The groups are not shared classes.** The two modalities agree at 0.08-0.20 (Trifeature start rule: 0.8). B is therefore exploratory, as the protocol said.

## 3. Task (secondary)

Test balanced accuracy with the preference chosen on validation: A 62.0, B 63.4, Exp39 B 62.9; two standard errors are 3.1. **These cannot be told apart**, and the span over preferences (1.8-2.3) is also below that error, so no preference is shown to be better for humour.

## Status

Partial: MOSEI multitask A and B are missing. One seed. Nothing has been changed; stop for discussion.
