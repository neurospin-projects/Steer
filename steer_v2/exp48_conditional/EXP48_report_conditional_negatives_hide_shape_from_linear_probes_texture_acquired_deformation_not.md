# EXP48: conditional negatives hide shape from linear probes; texture is acquired, deformation is not

2026-12-23. Trifeature V2, seed 42, 4 of 4 configurations complete; verification and Stage A gates passed. [Protocol](EXP48_protocol_shared_conditioned_SimCLR_and_joint_dimension_reduction.md). Values are held-out 3,000 [test 200], in %, linear / MLP.

## Verdict

- **No configuration is "promising" under the prespecified rule.** Shape is kept and nothing collapses, but deformation and linear texture miss the strongest existing models.
- **Conditional weighting works in the intended direction.** It strongly lowers the shape a linear probe reads from u1 and u2, at a small cost.
- **It does not remove shape.** An MLP still reads 89–97 %.
- **The encoder is essentially unchanged by the weighting.** The effect sits in the heads.

## 1. Final models

| | A: original, SimCLR | B: original, conditional | C: reduced, SimCLR | D: reduced, conditional | strongest existing |
|---|---|---|---|---|---|
| shape ← r1 (wanted) | 99 / 99 | 99 / 98 | 99 / 99 | 98 / 98 | 99 |
| shape ← r2 (wanted) | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 |
| **deformation ← u1 (wanted)** | 52 / 66 | 48 / 64 | 42 / 62 | 39 / 59 | **83 / 85** |
| **texture ← u2 (wanted)** | 57 / 60 | 55 / 62 | 51 / 60 | 48 / **65** | **62 / 61** |
| shape ← u1 (unwanted) | 95 / 95 | 74 / 90 | 91 / 94 | **44** / 89 | 93 / 92 |
| shape ← u2 (unwanted) | 100 / 99 | 92 / 98 | 100 / 99 | **65** / 93 | 99 / 98 |
| deformation ← r1 (unwanted) | 58 / 66 | 56 / 60 | 41 / 59 | 40 / 53 | 75–79 |
| texture ← r2 (unwanted) | 59 / 58 | 61 / 59 | 55 / 57 | 57 / 60 | 56–62 |
| fresh-critic AUC u1·r2 / u2·r1 | 0.94 / 0.96 | 0.90 / 0.91 | 0.94 / 0.96 | **0.83 / 0.80** | – |

Test-200 values are in the tables. "Strongest existing" for unwanted rows gives typical values of the reference models, not a best case. The reference MLP uses a slightly different early-stopping split.

## 2. Factorial reading

Effect = linear and MLP agree in sign and both reach 3 points on held-out. One seed.

| contrast | effects (linear / MLP) |
|---|---|
| B − A: conditional, original size | shape ← u1 −20.6 / −5.1 |
| D − C: conditional, reduced size | shape ← u1 −46.8 / −4.4; shape ← u2 −34.7 / −6.9; deformation ← u1 −3.5 / −3.1 |
| C − A: reduction | deformation ← r1 −16.9 / −6.9; deformation ← u1 −9.5 / −4.3 |
| D − B: reduction under conditional | shape ← u2 −27.2 / −5.0; deformation ← r1 −15.7 / −7.1; deformation ← u1 −9.5 / −4.8 |
| interaction | shape ← u2 −26.9 / −5.0 |

- **Conditional learning did not improve unique information.** Deformation falls slightly. Texture in D rises for the MLP (+4.4) and falls for the linear probe (−3.2), so it is not an effect.
- **Reduction costs deformation in u1,** as 64-d heads did in Exp27h, and lowers the deformation leak in r1.
- **The two mechanisms reinforce each other on shape in u2.**

## 3. Mechanism

- The weighting ran as designed: 124–131 effective negatives against a target of 127, and weighted negatives were much closer in shared space than uniform ones.
- **Hidden rather than removed.** The gap between linear and MLP shape in D (44 vs 89 in u1) matches the pattern seen with HSIC in Exp43. Unlike there, the fresh-critic AUC also falls clearly (0.94 → 0.83 and 0.96 → 0.80), so the dependence is weaker, not only rotated.
- **Deformation is limited in the encoder.** h1 holds 50–52 / 62–70, against 78–80 / 85 in the models with mined positives. No head objective can recover what h1 lacks.
- Texture grew strongly during Stage B (u2 33 → 57 linear in A). Deformation barely moved (54 → 52), so it had already reached its plateau by epoch 30.

## 4. Position in the three-step programme

| step 1 requirement | status |
|---|---|
| r1, r2 carry shape | met |
| u2 carries texture | met for the MLP probe, 5–14 points short for the linear one |
| u1 carries deformation | **not met** (59–66 MLP against 85) |

## 5. Options (nothing built)

1. **More updates for the same objective.** In Exp14b, four times more updates raised deformation by 8 points and texture by 16 with instance objectives, but it brought back memorisation in the shared heads. Uses no domain knowledge; unlikely to close a 20-point gap alone.
2. **Start CLUB from D on the texture side,** where the unique information is present and the dependence is already lower.
3. **CLUB mechanism test from `exp29_off_unifull_C`,** which has both unique factors but uses mined U1 positives.

One seed: every effect here is a pilot result.
