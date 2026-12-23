# EXP47: noise hides the unique factor in the shared heads first; the Step B gate is not passed because of u2

2026-12-23. Trifeature V2, 18 existing checkpoints (6 models × seeds 42 / 43 / 44), no retraining. All 18 evaluations are complete. The clean frozen linear probes reproduce the earlier evaluations exactly (0.00 points over 432 probes).

ρ is noise norm / representation norm, the same for every representation. Numbers are held-out 3,000 [test 200], mean of 3 seeds, refitted linear / refitted MLP. Rules: [protocol](EXP47_protocol_noise_sweep_accessibility_of_wanted_vs_unwanted_factors.md).

## Verdict

1. **Shared heads: yes.** In r1 and r2 of Exp27 D at the centroid, the unwanted factor becomes inaccessible before shape deteriorates, in all seeds, for both refitted probes and on both test sets.
2. **Unique heads: no.** Neither u1 nor u2 meets the criterion.
3. **Gate for Step B: NOT PASSED.** The r1 condition holds. The u2 condition fails in one seed with the linear probe (0.53 vs 0.55).
4. **Exploratory:** under a common noise level, Exp27 D changes the decodable bits of every factor by about 1.1–1.6 between opposite vertices. The uniform-weight control changes them by at most 0.04. Unique factors still gain little over the centroid.

None of this shows subspace separation or disentanglement. The clean heads still contain the unwanted factor.

## 1. Exp27 D at the centroid

| head | factor | clean | ρ = 1.6 | ρ = 2.4 | verdict (held-out and test) |
|---|---|---|---|---|---|
| r1 | shape (wanted) | 98 / 97 | 97 / 97 | **96 / 96** | UNWANTED LOST FIRST at ρ = 2.4 |
| | deformation | 75 / 77 | 23 / 34 | **17 / 23** | |
| r2 | shape (wanted) | 100 / 100 | 100 / 100 | **100 / 100** | UNWANTED LOST FIRST at ρ = 2.4 |
| | texture | 56 / 53 | 19 / 23 | **16 / 17** | |
| u1 | deformation (wanted) | 81 / 84 | 71 / 75 | 64 / 66 | JOINT DECAY |
| | shape | 93 / 93 | 54 / 70 | 40 / 55 | |
| u2 | texture (wanted) | 55 / 54 | 40 / 45 | 33 / 41 | JOINT DECAY |
| | shape | 99 / 99 | 80 / 93 | 63 / 83 | |

- Test-200 values for every cell are in the tables.
- **The leak in r1 and r2 is encoded weakly.** Deformation is 0.9 % of the between-class variance share in r1, against 84 % for shape. Texture is 0.8 % in r2, against 94 %.
- **u1 loses shape faster than deformation**, but both decay, so the rule is not met.
- **u2 keeps shape at least as well as texture.** It is the weakest head.
- **Frozen probes exaggerate the loss for weak factors.** Refitting recovers part of it, so verdicts from frozen probes alone would be too favourable.

## 2. Other models and preferences

| model | r1 | r2 | u1 | u2 |
|---|---|---|---|---|
| Exp27 D at R | unwanted first (ρ 1.6) | texture already absent | joint decay | no texture |
| Exp27 D at U1 | partial | unwanted first (ρ 2.4) | partial | joint decay |
| Exp27 D at U2 | partial | partial | joint decay | joint decay |
| uniform weights, all 4 points | unwanted first (ρ 3.2) | unwanted first (ρ 3.2) | joint decay or partial | joint decay |
| fixed C, no preference | unwanted first (ρ 3.2) | unwanted first (ρ 3.2)* | partial | joint decay |

\* Partial on the 200-image test set. Specialists have untrained heads for zero-weight objectives, so their full rows are left to the tables.

**Shared-head selectivity under noise does not need the preference.** The uniform and fixed models have it too, at a higher noise level.

## 3. The gate

- r1: at ρ = 2.4, retained shape is 0.98–0.99 and retained deformation 0.11–0.22 in every seed. **Condition met.**
- u2 must retain more shape than texture at the same ρ, for all seeds and both probes:

| probe | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| refitted linear (shape / texture) | 0.68 / 0.54 | 0.60 / 0.44 | **0.53 / 0.55** |
| refitted MLP | 0.85 / 0.70 | 0.80 / 0.69 | 0.82 / 0.73 |

- One of six comparisons fails, by 0.02. The prespecified result is **not passed**, and the rule is not relaxed here.
- That condition checked the claim that u2 needs new positives. It is not about whether noise acts on the leak.

## 4. Exploratory: preference effect on h under noise

Not prespecified; ρ = 2.4 is the gate's level, and every level is in the exploratory table. Bits are decoder lower bounds.

| factor, encoder | D, clean: own − opposite vertex | D, ρ = 2.4: own − opposite | uniform control, ρ = 2.4 | D, ρ = 2.4: own − centroid | fixed specialist − fixed centroid, ρ = 2.4 |
|---|---|---|---|---|---|
| shape, h1 | +0.24 | **+1.08** [+1.10] | −0.02 | +0.51 | +0.54 |
| shape, h2 | +0.04 | **+1.13** [+1.21] | −0.02 | +0.45 | +0.32 |
| deformation, h1 | +1.03 | **+1.55** [+1.64] | −0.02 | +0.24 | +0.02 |
| texture, h2 | +2.26 | **+1.37** [+1.40] | −0.04 | +0.13 | +0.10 |

- **Shape steering, invisible on clean h, appears once capacity is limited.** This matches the diagnosis: the preference moves how strongly shape is encoded.
- The noise is identical at every preference and the uniform control shows nothing, so the effect comes from the preference-weighted training.
- **The unique side is still weak.** Most of the unique range is loss at the R vertex. A model trained only on U1 or U2 barely beats the centroid even under noise. Noise at evaluation alone does not create a trade-off for the unique factors.
- Shape range is below 1 bit in one seed for h1 (0.94) and one for h2 (0.74).

## 5. Consequences

- **Correction to the diagnosis (§3.3).** On older Exp07 checkpoints, shape was the more robust factor in u1. On Exp27 D, with mined positives, it is the less robust one. The need for new positives is therefore clearest for u2.
- **Step C's bar moves.** Its control (trained without noise, evaluated with noise) already gives about 1.1–1.5 bits. Training with noise must beat that, so the ≥ 1-bit criterion alone would prove nothing.
- **The question for Step B** is whether *training* under noise makes a unique specialist better than the centroid. That gap is now 0.02–0.10 bits; the criterion is 0.5.
- **A claim within reach without new training:** under a common capacity limit, STEER's preference changes decodable shared and unique information, and a uniform-weight model does not. It needs a confirmation with ρ fixed in advance, and the weak own-vs-centroid gain for unique factors must be reported.

## Limits

- Noise sensitivity ranks factors by encoding strength for these decoders. A factor may also decay first because it starts lower or has harder classes.
- Shape starts near 100 %, which hides early degradation.
- One synthetic benchmark, 3 seeds, isotropic noise.

Files: `EXP47_tables_noise_sweep.md` (all heads, probes, levels, both test sets), `EXP47_exploratory_preference_effect_under_noise.md`.
