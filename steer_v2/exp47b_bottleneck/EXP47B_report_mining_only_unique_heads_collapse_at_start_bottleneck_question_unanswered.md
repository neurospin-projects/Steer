# EXP47 Step B: mining-only unique heads collapse at the start; the bottleneck question is unanswered

2026-12-23. Trifeature V2, seed 42, 12 of 12 runs complete. [Protocol](EXP47B_protocol_factor_only_positives_and_noise_bottleneck.md). Held-out [test].

## Verdict

- **All success criteria fail at both noise levels.** The kill criterion is met: both unique specialists are below 1 bit.
- **The cause is a training collapse, not evidence against the bottleneck.** The unique heads fail even at σ = 0. Whether training under noise creates a shared / unique trade-off was not tested.

## Evidence for collapse

| run | L_U1, start → end (chance 5.95) | L_U2 | mean cosine of the head (1 = collapsed) |
|---|---|---|---|
| σ 0, U1 specialist | 5.94 → 5.76 | – | u1 0.96 |
| σ 0, U2 specialist | – | 5.95 → 5.95 | u2 1.00 |
| σ 0, centroid | 5.94 → 5.11 | 5.95 → 5.95 | u1 0.80, u2 1.00 |
| σ 0.25, centroid | 5.94 → 5.94 | 5.95 → 5.94 | all four heads about 1.00; L_R also stays at chance (4.85 → 4.86) |
| σ 0.35, centroid | 5.94 → 5.95 | 5.95 → 5.95 | u1, u2 about 1.00; r1, r2 0.39 |

- All images start with almost the same embedding (cosine 0.99). In the σ = 0 centroid run, the texture-objective gradient on encoder 2 falls from 0.41 to about 0.0004 early in training and stays there.
- **Ruled out:** wrong partners (the trainer's own partners are 58 % / 67 % correct and 1 % same shape) and a wrong loss (0.24 with perfect partners, 8.6 with random embeddings).
- **Likely reason (not tested):** a noisy partner from a different shape gives too weak a signal to leave the initial state. Earlier mined runs mostly kept an instance positive, and the mining-only variant of Exp26 was already unstable.

## What can still be said

- **U1 did start learning at σ = 0 when L_R shaped the encoder.** Deformation ← u1 is 71 [66] linear, 58 [62] MLP. The U1 specialist alone has 33 [36] and 30 [26].
- **R alone trains through the channel at σ = 0.25** (2.98 bits of shape in noisy h1), but no better than the model trained without noise and read through the same noise (2.97).
- The centroid collapsed at σ = 0.25 but not at 0.35. With one seed, no trend in σ should be read from this.

## Consequence

Do not launch the prepared Step C. A fair retest would need a start that does not collapse, for example a standard SimCLR warm-up as in Exp48. It is not proposed as the next step.
