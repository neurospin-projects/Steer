# STEER_CEILING: can an encoder trained for one unique factor learn more of it than the plain encoder?

Written 2026-12-24 before any result. Trifeature, seed 42, 200 epochs, no removal.

**Why.** A1 at epoch 200 learns texture and deformation, but gains only about 2 points (linear) from the centroid to a factor's own vertex. P, one plain encoder, reaches the level of A1's best vertex. If specialists do not beat P either, the present objectives leave no accuracy to gain by specialising.

**Run S = P with one change.** L_R still trains the heads r1 and r2, but its gradient no longer reaches the encoders. Encoder 1 learns only from L_U1 (deformation), encoder 2 only from L_U2 (texture). The encoders share no parameter, so one run contains both specialists. They cannot be trained in separate runs without another change: each conditional loss uses the shared head of the other encoder as its detached reference.
Same starting weights, data order, augmentations, loss weight (1/3), optimiser, schedule and updates as P.

**Reading**, epoch 200, held-out 3,000, test next to it, S minus P in deformation (h1) and texture (h2), each factor alone:

| result | reading |
|---|---|
| at least +5 linear, MLP and test positive | there is accuracy to gain: conditioning is too weak |
| at most +2 for both probes | no accuracy to gain by specialising with these objectives |
| otherwise | undecided, seeds 43 and 44 |

Also reported: shape kept in h1 and h2 (what a specialist drops by itself), wanted and unwanted information in the four heads, output size.

**Limits.** One seed. The references r come from specialised encoders, so they can be weaker than in P; the shape read from r1 and r2 is reported to check this. The ceiling is that of these objectives, not of supervised training.

Checked: gradient on each encoder equals that of its own objective alone (0.0), heads as in P (0.0), one-epoch run.
