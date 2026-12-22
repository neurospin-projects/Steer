# EXP47 protocol: does noise make the unwanted factor inaccessible before the wanted one?

Frozen 2026-12-22, before any result on these checkpoints. Step A of `STEER_V2_DIAGNOSIS_why_not_working_and_plan.md`. Trifeature V2, evaluation only, no retraining.

The rules below were written before the code check. That check ran one older Exp07 checkpoint (not among the 18); the rules and noise levels were not changed after it.

## Question

As noise grows on a representation, does the unwanted factor become inaccessible before the wanted factor deteriorates?

| head | wanted | unwanted |
|---|---|---|
| r1 | shape | deformation |
| r2 | shape | texture |
| u1 | deformation | shape |
| u2 | texture | shape |

h1 and h2 are measured too. They have no unwanted factor, so they are read as unique vs shared.

## Checkpoints (18 = 6 models × seeds 42 / 43 / 44, final weights)

- Exp27 D (`exp27_cond_d9600unifullexcl`) and the uniform-weight conditional model (`exp29_cond_unifull_uniform`): at R, U1, U2 and C.
- Fixed models without preference input (`exp29_off_unifull_C / R / U1 / U2`): one encoder each, so one evaluation point.
- In a specialist, the heads of objectives with zero weight were never trained. They are reported but not interpreted.

## Noise calibration

- z̃ = z + s·ε, with ε ~ N(0, I_d) and **s = ρ · RMS‖z‖ / √d**.
- ρ is the ratio of noise norm to representation norm. The per-dimension signal-to-noise ratio is 1/ρ² for every head, for h, and for every preference and checkpoint.
- ρ ∈ {0, 0.4, 0.8, 1.2, 1.6, 2.4, 3.2, 4.8}. For the heads (unit norm, d = 256), σ = ρ/16, so ρ = 1.6 is the σ = 0.1 of the diagnosis.
- At equal ρ, h (d = 512) has twice the channel capacity of a head (d = 256). Compare heads with heads.

## Probes, at every ρ

| probe | fitted on | tested on |
|---|---|---|
| frozen linear, frozen MLP | clean train (existing evaluation recipe) | noisy held-out and test |
| refitted linear, refitted MLP | noisy train at the same ρ, model selection on noisy val | noisy held-out and test |

- Refitted linear: 4 stacked noise draws. Refitted MLP: same network, fresh noise every epoch.
- Accuracies average 5 test noise draws. Both test sets are reported (3,000 held-out, 200 test). Bits are lower bounds from the refitted probes.
- Frozen probes measure mismatch with a fixed decoder. Only refitted probes speak about accessibility at that noise level, so **verdicts use the refitted probes**.

## Decision rules

Retained(ρ) = (accuracy(ρ) − chance) / (accuracy(0) − chance), per seed and per probe type. A condition must hold at one common ρ for **both** refitted probes and **all** seeds.

| verdict | condition |
|---|---|
| UNINFORMATIVE | clean wanted factor < 2 × chance |
| ALREADY ABSENT | clean unwanted factor < chance + 10 points |
| UNWANTED LOST FIRST | unwanted retained ≤ 0.25 while wanted retained ≥ 0.90 |
| WANTED LOST FIRST | the reverse |
| PARTIAL / PARTIAL REVERSED | gap in retained ≥ 0.25 in favour of the wanted / unwanted factor |
| JOINT DECAY | none of these |

**Gate for Step B:** on Exp27 D at the centroid (held-out), r1 is UNWANTED LOST FIRST, and at that ρ u2 retains more shape than texture. Otherwise the gate is not passed, and Step B is not built without discussion.

## What the result can and cannot say

- It can say which factor is less robust to isotropic noise, that is, which one has less energy for these decoders.
- **It cannot show subspace separation or disentanglement.** A factor can lose accuracy first because it is encoded at low amplitude in the same directions, because it started from lower accuracy, or because its classes are harder.
- Accuracy at ceiling (shape near 100 %) hides early degradation. Bits and between-class variance shares are reported next to it for that reason.
- The clean representation still contains whatever the clean probes read.
