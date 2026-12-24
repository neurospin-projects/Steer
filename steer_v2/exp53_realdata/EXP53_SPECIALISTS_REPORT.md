# EXP53: do the objectives disagree? Specialists against the joint model

Seed 42. `vision` = L_U1 only, `text` = L_U2 only, `shared` = L_R only (Stage A, last epoch), `joint` = mean of the three, `P` = joint with the schedule of Exp58. **MOSEI failed the reference rule; its Stage B was launched by decision of the user.**

**Answer: hardly. A model trained on all three objectives is almost as good at each of them as a specialist. There is very little trade-off for a preference to steer.**

## Losses with identical refitted heads (the fair comparison)

Encoders frozen; fresh heads with the same start, batches and 1,500 updates. Validation [test], equal-length batches of 128 with fixed augmented views. Uniform guessing gives 4.852 for L_R. The unique losses are conditional, so their values cannot be compared between datasets.

**UR-FUNNY**

| encoder | L_R | L_U1 | L_U2 |
|---|---|---|---|
| untrained | 4.849 [4.848] | 2.735 [2.843] | 2.737 [2.733] |
| shared | 4.826 [4.827] | 3.611 [3.637] | 3.216 [3.192] |
| vision | 4.870 [4.860] | 1.957 [2.148] | 2.737 [2.733] |
| text | 4.839 [4.854] | 2.735 [2.843] | 1.825 [1.867] |
| joint | 4.907 [4.896] | 1.963 [2.144] | 1.820 [1.841] |
| P | 4.909 [4.916] | 1.986 [2.163] | 1.845 [1.883] |

**MOSEI**

| encoder | L_R | L_U1 | L_U2 |
|---|---|---|---|
| untrained | 4.809 [4.815] | 0.749 [0.558] | 2.641 [2.613] |
| shared | 5.981 [6.112] | 0.736 [0.562] | 2.326 [2.295] |
| vision | 4.801 [4.828] | 0.626 [0.439] | 2.641 [2.613] |
| text | 4.795 [4.814] | 0.749 [0.558] | 1.393 [1.384] |
| joint | 5.929 [5.984] | 0.649 [0.462] | 1.451 [1.436] |
| P | 5.965 [6.009] | 0.652 [0.463] | 1.445 [1.436] |

- **Unique losses:** specialist and joint differ by 0.01 or less on UR-FUNNY, and by 0.02 to 0.07 on MOSEI (specialist better). The encoders not trained for them are at 0.1 to 1.8 above.
- **L_R on UR-FUNNY:** all encoders stay between 4.81 and 4.92, that is at uniform guessing. The best one (shared) gains 0.03.
- **L_R on MOSEI:** encoders trained on L_R are *worse* than uniform guessing (5.9 to 6.1) while their training loss is far below it. Retrieval stays above chance, so they do carry some shared signal, but with overconfident, overfitted similarities.

## Losses with the native heads

| encoder | L_R | L_U1 | L_U2 |
|---|---|---|---|
| shared | 4.879 [4.884] | - | - |
| vision | - | 1.929 [2.128] | - |
| text | - | - | 1.861 [1.900] |
| joint | 5.002 [4.960] | 1.946 [2.133] | 1.867 [1.894] |
| P | 4.962 [4.951] | 1.975 [2.140] | 1.864 [1.904] |

| encoder | L_R | L_U1 | L_U2 |
|---|---|---|---|
| shared | 5.933 [6.038] | - | - |
| vision | - | 0.549 [0.382] | - |
| text | - | - | 1.351 [1.336] |
| joint | 6.051 [6.093] | 0.588 [0.407] | 1.404 [1.383] |
| P | 6.055 [6.153] | 0.582 [0.411] | 1.408 [1.394] |

(first table UR-FUNNY, second MOSEI; a head never trained for an objective is not evaluated on it.) The heads of `joint` moved onto another encoder always do worse than refitted ones (`stageb_*.json`), so a fixed head measures compatibility, not content.

## Do the gradients conflict?

Shared base of each encoder, centroid, between 20 and 60 % of training:

| dataset | run | vision: gradient of L_R | L_U1 | cosine | text: gradient of L_R | L_U2 | cosine | movement of the base per update: vision, text |
|---|---|---|---|---|---|---|---|---|
| UR-FUNNY | joint | 0.84 | 1.01 | 0.04 | 0.65 | 2.51 | 0.01 | 0.041, 0.040 |
| UR-FUNNY | P | 0.71 | 1.19 | 0.05 | 0.54 | 2.71 | 0.02 | 0.041, 0.039 |
| MOSEI | joint | 3.86 | 0.89 | 0.03 | 1.97 | 2.13 | 0.10 | 0.043, 0.040 |
| MOSEI | P | 3.97 | 0.91 | 0.03 | 2.06 | 2.17 | 0.08 | 0.042, 0.040 |

The cosines are near 0: the objectives neither help nor oppose each other. The gradient norm exceeds 1 in every logged update of these runs, so **clipping is always active**: the size of an update is set by the clip and AdamW, not by the size of the losses.

## Do they learn different representations? (CKA on test, clean sequences)

| dataset | encoder | shared - unique specialist | joint - shared | joint - unique specialist | untrained - unique specialist |
|---|---|---|---|---|---|
| UR-FUNNY | h1 | 0.38 | 0.39 | 0.89 | 0.63 |
| UR-FUNNY | h2 | 0.28 | 0.32 | 0.90 | 0.34 |
| MOSEI | h1 | 0.38 | 0.41 | 0.79 | 0.58 |
| MOSEI | h2 | 0.48 | 0.75 | 0.76 | 0.36 |

The joint encoder resembles the unique specialist, mostly on UR-FUNNY. The shared specialist is different, except from the joint text encoder on MOSEI (0.75). So the objectives lead to different encoders, but one encoder can serve them together.

## Collapse

Effective rank out of 40:

| dataset | encoder | untrained | shared | vision | text | joint | P |
|---|---|---|---|---|---|---|---|
| UR-FUNNY | h1 | 21.9 | 10.4 | 19.8 | 21.9 | 22.1 | 22.7 |
| UR-FUNNY | h2 | 27.5 | 20.9 | 27.5 | 29.5 | 30.4 | 29.6 |
| MOSEI | h1 | 25.1 | 36.9 | 30.3 | 25.1 | 35.0 | 35.3 |
| MOSEI | h2 | 25.9 | 29.1 | 25.9 | 35.4 | 35.8 | 35.7 |

No complete collapse. The shared vision encoder of UR-FUNNY is the lowest.

## Quality of the conditional neighbourhoods

8 nearest neighbours in the frozen reference / random partners, test:

| dataset | reference head | difference of length (positions) | same video, % | same label, %, mean over tasks |
|---|---|---|---|---|
| UR-FUNNY | r1 | 5.2 / 7.0 | 0.0 / 0.1 | 51.2 / 50.5 |
| UR-FUNNY | r2 | 4.3 / 7.0 | 0.0 / 0.1 | 53.1 / 50.5 |
| MOSEI | r1 | 12.2 / 13.0 | 43.2 / 0.3 | 72.5 / 66.6 |
| MOSEI | r2 | 10.9 / 13.0 | 6.4 / 0.3 | 70.9 / 66.6 |

On UR-FUNNY the neighbours are close to random apart from length. On MOSEI, 43 % of the neighbours in the vision reference come from the same video: the conditional losses then compare against moments of the same speaker.
