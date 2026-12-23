# EXP48 diagnostics: shape groups are recovered without labels, but deformation partners are weak and texture partners borderline

2026-12-23. No network training. [Protocol](EXP48DIAG_protocol_label_free_groups_conditional_deviations_and_transport.md) frozen before the run; synthetic self-test passed. Accuracy in %, held-out 3,000 [test 200]. **Linear probe = primary, MLP = secondary.** Chance: shape 6.7, deformation and texture 10. Full numbers in `EXP48DIAG_tables.md`.

A, B, D, E: Exp48 without mining (seed 42). F: E + U1 mining (seed 42). X: `exp29_off_unifull_C`, mined (seeds 42-44). **Deformation results of F and X are circular and do not count as evidence.**

## Verdict

1. **Groups: solved on this dataset.** The label-free criterion chose K = 15 in every model, feature set and restart, and the groups match the true shapes.
2. **Conditional deviation: keeps the unique factor and removes most linear shape, but not shape itself.** An MLP still reads shape at 74-82 % in A, B, D, E, F.
3. **Partners: deformation weak (32-35 %), texture borderline (43-50 %).** The representations cannot replace handcrafted deformation mining.
4. **Better groups would not help:** using the true shape labels gives the same partner precision. The limit is what dominates similarity in the encoder.

## 1. Groups

| | r1 | r2 | r1 and r2 |
|---|---|---|---|
| K chosen without labels | 15 | 15 | 15 |
| ARI, range over 8 models | 0.95-0.98 [0.92-1.00] | 1.00 [1.00] | 0.97-1.00 [0.96-1.00] |
| shape purity of 10 neighbours | 98.1-98.8 [97.8-99.9] | 100 [100] | 100 [99.9-100] |

Agreement across the three training seeds of X: ARI 0.99-1.00. This is an easy case: 15 balanced, discrete shapes that r2 already separates perfectly.

## 2. Conditional deviation (5 % neighbourhood; linear / MLP)

| model | representation | shape | wanted factor |
|---|---|---|---|
| D | h1 original | 97.2 / 97.4 [98.0 / 97.5] | deformation 50.4 / 70.5 [52.0 / 73.0] |
| | h1 deviation | 20.1 / 78.6 [20.0 / 78.0] | 54.4 / 68.5 [54.5 / 72.5] |
| | h2 original | 100 / 100 [100 / 100] | texture 72.7 / 69.7 [73.5 / 67.0] |
| | h2 deviation | 38.5 / 74.5 [34.5 / 68.0] | 71.8 / 69.3 [70.0 / 70.0] |
| E | h1 original | 97.5 / 96.6 [98.0 / 96.5] | deformation 51.9 / 68.4 [52.5 / 67.0] |
| | h1 deviation | 20.4 / 78.3 [17.5 / 73.5] | 54.3 / 65.7 [57.0 / 70.0] |
| | h2 original | 100 / 99.8 [100 / 99.5] | texture 72.1 / 70.3 [69.5 / 68.5] |
| | h2 deviation | 40.8 / 76.0 [38.5 / 69.0] | 71.6 / 70.5 [71.5 / 69.5] |
| F | h1 original | 96.8 / 97.0 [97.5 / 97.0] | deformation 74.1 / 83.0 [76.5 / 86.5] |
| | h1 deviation | 19.6 / 81.5 [16.0 / 82.5] | 75.5 / 83.4 [77.0 / 86.0] |
| | h2 original | 100 / 99.9 [100 / 100] | texture 72.9 / 69.9 [71.0 / 68.5] |
| | h2 deviation | 35.3 / 76.2 [34.0 / 72.5] | 71.2 / 71.8 [70.0 / 71.0] |

- The conditional mean holds the shape (98-100) and none of its own modality's unique factor (about 10).
- The conditional mean of h1 does show texture (27-41 linear), and that of h2 shows deformation (24-35). **This is not leakage in the encoder.** The averaging weights are computed from the other modality's shared head, which carries that factor. The deviation itself stays at chance for it.
- The 50 % neighbourhood, as used in the Exp48 loss, leaves linear shape at 90-100. The narrow neighbourhood is needed.

**Additivity**

| | A, B, D, E: h1 (deformation) | A, B, D, E: h2 (texture) | F: h1 / h2 |
|---|---|---|---|
| interaction share (0 = additive) | 0.33-0.35 | 0.05-0.07 | 0.27 / 0.05 |
| unique factor on 5 unseen shapes, original | 37-39 | 56-66 | 62 / 66 |
| unique factor on 5 unseen shapes, deviation | 43-45 | 65-70 | 70 / 70 |

Texture is close to additive with shape. Deformation is only partly so: about a third of its class structure depends on the shape. Subtracting the conditional mean improves transfer to unseen shapes by 4-9 points in these models.

## 3. Correspondences (training pool of 9,600; one partner in every other group)

| same wanted factor, % | deformation: A / B / D / E | texture: A / B / D / E / F |
|---|---|---|
| random | 10 | 10 |
| h, nearest | 24 / 26 / 26 / 27 | 38 / 40 / 43 / 44 / 44 |
| h, transport | 33 / 34 / 35 / 36 | 45 / 46 / 50 / 52 / 52 |
| **deviation, transport (primary)** | **32.4 / 33.2 / 34.3 / 34.8** | **43.2 / 44.1 / 48.0 / 50.1 / 50.0** |
| primary, on held-out 3,000 | 30.9 / 31.6 / 32.4 / 32.8 | 39.1 / 40.4 / 43.5 / 45.7 / 45.8 |
| true shape groups, transport (oracle) | 32.5 / 33.3 / 34.3 / 34.9 | 43.3 / 44.2 / 48.1 / 50.2 / 50.1 |
| handcrafted, single / balanced | 77.3 / 58.8 | - / 68.9 |

- **Prespecified reading:** deformation weak in all four mining-free models. Texture weak in A, B, D and formally "promising" in E (50.10) and F (50.02). Those two pass by at most 0.1 point on the training pool and are at 46 on held-out images, so they are **borderline, not a clear pass**.
- **The same-shape condition is nearly automatic:** partners are taken from other groups and the groups are the true shapes. It adds little evidence.
- **Subtraction adds no precision to transport.** Transport on plain h is as good or slightly better. The deviation does give more diverse partners (0.85-0.91 against 0.57-0.85) that depend less on shape (NMI of the best partner 0.12-0.26 against 0.46-0.67).
- **Clustering restarts change nothing** (SD at most 0.1 point). Across the X training seeds, texture ranges 42.7-47.4.
- F's circular deformation value is 48.2, below the handcrafted partners it was trained on.

**Not prespecified:** keeping only the most similar partner gives 53-56 % deformation (A, B, D, E) and 51-59 % texture (A, B, D, E, F). Random matching followed by the same selection already gives 21-22 % and 30-34 %, so these figures must not be compared with the 10 % chance level or with the 50 % rule.

## 4. Why deformation partners fail

In A, B, D and E, deformation accounts for 6-7 % of the variance of h1, while variation inside a shape-deformation class accounts for 34-42 %. A trained probe can find the deformation direction; cosine similarity cannot, because it weights all directions. Texture accounts for 24-31 % of the variance of h2, which fits its better partners. This is an explanation consistent with the numbers, not a tested cause.

## 5. Consequences

1. **Keep handcrafted U1 mining in F.** It stays a dataset-specific tool, so F supports a mechanism test and not a claim of generality.
2. **The deviation does not replace CLUB.** Shape remains at 76-82 % for the MLP after subtraction in F.
3. **Label-free texture partners are the only candidate worth a later run,** for u2 of F, where linear texture is 55. It is not a clear pass and should not delay the CLUB step.
4. Exp49 and Exp50 are not built.

Limits: one training seed for A, B, D, E and F; shapes are discrete and balanced; correspondences were not scored on the 200-image test set, which is too small for matching within groups.
