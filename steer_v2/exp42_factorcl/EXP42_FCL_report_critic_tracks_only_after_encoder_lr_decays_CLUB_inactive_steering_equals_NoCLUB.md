# EXP42 STEER-FactorCL-C1: the critic tracks the encoder only once the encoder's learning rate has decayed below its own, so CLUB acts in the last ~10 % of training and steering matches NoCLUB

Trifeature V2 only. Seeds 42/43/44, 200 epochs, β 0.5.

- **Design:** `EXP42_STEER_FactorCL_C1_design.md`.
- **Analysis:** `analyze42fcl.py`.
- **Tables:** `icml_outputs/jeanzay/exp42_factorcl/20261221/summary/EXP42_FCL_tables.md` (held-out 3000 is primary; test 200 is in the same file).
- **Readings:** prespecified in the `analyze42fcl.py` header, from the user's pilot thresholds set before training.
- **Comparisons:** STEER V2.0, NoCLUB, the Exp40 F05h arm (C0, β 0.5, cap), and the Exp29 routed specialists. All are evaluated with the same `evalfast`.

## Training status

- All 3 seeds finished with no NaN and no divergence. Monitoring is complete at 0/10/30/50/100 %.
- **Signed CLUB, as instructed: no clamp or cap was introduced.** The signed estimate went negative mid-training: C21 online CLUB −0.28 with AUC 0.29 at epoch 20. That is the encoder exploiting the critic. The run did not diverge, so no run was stopped.
- **End of training:** at epoch 200 CLUB was rising steeply. The CLUB/SSL gradient ratio on the modality-2 U adapters went 0.05 → 0.76 between epochs 100 and 200.

## Mechanism (the main result)

| epoch | X12 | X21 | CC | critic loss | CLUB/SSL ratio U-ad 1 / 2 | encoder lr / critic lr |
|---|---|---|---|---|---|---|
| 20 | +0.039 | −0.063 | +0.044 | +0.26 | 0.03 / 0.08 | 2.9 |
| 60 | +0.013 | −0.025 | +0.005 | +0.05 | 0.01 / 0.04 | 2.4 |
| 100 | +0.009 | −0.002 | +0.036 | −0.00 | 0.01 / 0.05 | 1.5 |
| 140 | +0.000 | +0.019 | +0.041 | −0.02 | 0.01 / 0.20 | 0.6 |
| 180 | +0.029 | +0.031 | +0.129 | −0.15 | 0.03 / 0.23 | 0.07 |
| 200 | +0.430 | +0.303 | +0.838 | −1.19 | 0.15 / 0.76 | ≈ 0 |

- **What drives it:** the encoder follows STEER V2.0's cosine schedule (3e-4 → 0). The critic uses FactorCL's constant Adam 1e-4 with one step per encoder step.
- **Before about epoch 120** the encoder learning rate is above the critic's:
  - the online critic is at chance (AUC 0.49–0.55);
  - its gradient is orthogonal to a refit critic's (cos −0.03 to +0.03);
  - its gradient norm is 0.4–0.8 % of the refit critic's.
- **After about epoch 120** the critic starts to catch up. The CLUB estimates and the penalty grow mainly in the last 10–20 epochs, when the encoder can barely move.
- **Official FactorCL** trains encoder and critic at the same constant learning rate (1e-4). STEER's 3:1 cosine-decayed encoder learning rate is the one inherited setting that breaks the FactorCL tracking assumption.
- This is the same blind-critic failure Stage B1 found for C0. It is now traced to the encoder-to-critic timescale ratio, not to the critic architecture or the target.

## The six questions (held-out; mean ± sd; rule from the analysis header)

**1. Critic reliability: improved only at the end, and the rule FAILS.**
- At the final checkpoint:
  - online AUC is 0.63 ± 0.06 (C12) and 0.57 ± 0.02 (C21), against refit critics at 0.82 and 0.75;
  - gradient cosine with the refit critic is 0.50 and 0.55 (≈ 0.00 in B1).
- The rule requires AUC ≥ 0.75.
- During 90 % of training the critic is blind (table above).

**2. Reduction of redundant information: FAILS.** On the SSL representations at the centroid, CLUB did not remove shape; it slightly increased it.

| | shape ← u1 | shape ← u2 | fresh-critic AUC u1·r2 | u2·r1 |
|---|---|---|---|---|
| STEER-FactorCL-C1 | 97.6 ± 0.5 | 100.0 | 0.964 | 0.963 |
| NoCLUB | 89.6 ± 0.8 | 99.8 | 0.942 | 0.959 |
| STEER V2.0 | 92.9 ± 0.4 | 99.6 | 0.946 | 0.962 |

- **Hiding check:** a refit critic sees less dependence on the dedicated CLUB heads (AUC 0.82 / 0.75) than on the SSL representations (0.96 / 0.96).
- That gap is already present at initialisation (0.73 vs 0.87) and does not widen during training. There is no evidence that the heads actively hide information. But the head-level estimate understates the dependence the representation actually carries.

**3. Unique information is preserved: PASSES.**
- At the centroid head level, u1 → deformation is 82.8 ± 3.1 (NoCLUB 81.7) and u2 → texture is 50.9 ± 9.0 (NoCLUB 46.5).
- No collapse: erank(u1, u2) is 134 / 135 (NoCLUB 137 / 153).
- Texture varies a lot across seeds (sd 7–9 pp).

**4. Encoder-level specialisation: the rule PASSES, but the steering is not better than NoCLUB.**

| encoder level, own vertex − centroid | U1 (h1 → deformation) | U2 (h2 → texture) | 15-point span U2 |
|---|---|---|---|
| STEER-FactorCL-C1 | +3.0 ± 1.8 (+3.5 / +4.5 / +1.1) | +4.8 ± 1.7 (+4.2 / +6.7 / +3.6) | 47.5 ± 14.6 |
| NoCLUB | +4.4 ± 0.7 | +4.7 ± 2.4 | 32.8 ± 5.1 |
| STEER V2.0 | +3.2 ± 2.0 | +6.8 ± 2.7 | 55.5 ± 4.8 |
| Exp40 F05h | +1.0 ± 0.4 | +6.6 ± 1.3 | 40.7 ± 5.5 |

- **Spans:** the larger spans come from the R vertex erasing texture (16.4 %), the pattern already seen in Exp27/28. They do not come from extra gain at the U vertices.
- **Shape (R):** saturated at 100 % for every arm and probe, so R steering cannot be measured here.
- **Conclusion:** since NoCLUB steers as much, the encoder-level steering comes from SSL weighting and routing, not from CLUB.

**5. Recovery of the fixed specialists: U1 PASSES, U2 FAILS.**
- **U1:** the own-vertex encoder reaches 76.7 ± 1.6, against 72.8 ± 13.6 for the routed specialist (unstable).
  - Exp29's plain U1 specialist reached 79.6, under another probe protocol.
- **U2:** 63.3 ± 6.0 against 71.2 ± 4.4, i.e. −7.9 pp. STEER V2.0 is at 69.1.
- **1-shot / 25-shot at own vertex:** FCL is below STEER V2.0 (U1 1-shot 22.9 vs 27.7; U2 25-shot 48.7 vs 56.1).

**6. Consistency across seeds: partial.**
- On held-out, U1 specialisation is below 3 pp in seed 44 (+1.1). U2 holds in all three seeds.
- On the 200-image test split, one seed is negative for both U1 (−0.5) and U2 (−4.0).
- Q1 and Q2 fail in every seed.

## Verdict

- **Overall:** STEER-FactorCL-C1 does not make CLUB work.
- **Why:** adopting FactorCL's critic, heads, C1 target, signed estimator and update order does not change the outcome. The critic still cannot track an encoder whose learning rate is up to 3× its own. CLUB therefore acts only once training is nearly over.
- **Effects:**
  - no reduction of redundant information;
  - unique information is preserved;
  - no collapse;
  - encoder steering equal to NoCLUB's;
  - U2 is weaker than in STEER V2.0.
- **What it does show:** the order of encoder and critic steps, recomputing the critic's inputs, and the choice of target are not the binding constraint. The binding constraint is the encoder-to-critic timescale ratio.

## Open methodological question (user's decision)

The smallest test that addresses this cause changes only the timescale. Possible forms:
- (a) critic learning rate ≥ encoder learning rate;
- (b) more critic steps per encoder step: `num_club_iter = 5`, the default of FactorCL's `synthetic_model.train_sup_model`;
- (c) a constant encoder learning rate of 1e-4, as in official FactorCL.

Each one departs from either the STEER V2.0 recipe or the notebook setting the user prescribed (one critic step). None has been built or launched.
