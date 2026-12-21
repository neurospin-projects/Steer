# EXPERIMENT 41: direct cross-modal residual contrastive learning and failure analysis (protocol, 2026-12-21)

**Scope:** Trifeature V2 only.
**Trainer:** the Exp40 optimised trainer (F5: grouped backward, 5-preference chunks, fast CLUB), launched after the Exp40 equivalence gate.
**Theory:** `EXP41_THEORY.md`.

## Architecture (`train.py --exp exp41`, `fast40.py`)

```
h_k = f_k(X_k, λ)          r_k = g_Rk(h_k)               (shared heads unchanged)
e_1 = h_1 − α(t) sg(P_21(h_2))      e_2 = h_2 − α(t) sg(P_12(h_1))
u_k = g_Uk(e_k)            L = λ_R L_R + λ_U1 NT-Xent/mined-unified(u_1) + λ_U2 NT-Xent(u_2)
```

- **What is not used:** no CLUB, no residual distillation, no covariance penalty, no adaptive read-out.
- **Mined partner:** the mined U1 partner (an extra M1 view) gets its **own** M2 view, so the partner's residual uses its own pair.
- **Predictors:**
  - linear 512 → 512;
  - one Adam step (lr 1e-3) per encoder step on MSE(sg h_1, P_21(sg h_2)) + MSE(sg h_2, P_12(sg h_1)), pooled over the step's 15 preferences (view a);
  - only P is updated; P is never in the encoder optimiser;
  - trained during the warm-up too (α = 0).
- **Routing:** exclusive routing is unchanged. Verified: L_U1 reaches neither enc_m2 nor the predictors; L_U2 does not reach enc_m1.
- **Inference:** α = 1. **Both modalities are required at inference** for u_1 and u_2.

## Arms (3 seeds, 200 epochs, 15 preferences, PaLoRA, mined unified U1, all-layer LoRA, exclusive routing)

| arm | configuration | source |
|---|---|---|
| A | STEER V2 with CLUB | reused `exp27_cond_d9600unifullexcl` (legacy trainer, β 0.5); Exp40 A05 (fast trainer) |
| B | NoCLUB | reused `exp29_cond_unifullexcl_club0`; Exp40 B (fast trainer) |
| C | Exp37 residual distillation | reused `exp37_cond_res` |
| D | Exp38 same-modality residual | reused `exp38_cond_immediate` / `progressive` (Exp38 eval) |
| E | cross-modal residual from initialisation (α = 1) | `exp41_cond_E` |
| F | cross-modal residual, progressive (α: 0 to 10 %, linear to 1 at 30 %) | `exp41_cond_F` |
| G | F with predictors fitted on randomly re-paired (h_1, h_2) within each preference | `exp41_cond_G` |
| H | F, preference-independent (fixed centroid) | `exp41_fixed_H_C` |

**Frozen-encoder control:** the post-hoc cross-modal ridge residual `e_k^post = h_k − Ridge(h_other → h_k)` on every model, including A, B, C and D.

## Diagnostics before training (run first; the `ref` array depends only on the smoke job)

**1. theory41.** Toy checks of §2 of the theory, each against the closed form:

| scenario | shared left in e1 | U1 kept | U2 injected |
|---|---|---|---|
| ideal | 0 | 1 | 0 |
| noise | 0.04 | 1.00 | 0.00 |
| half of R unobserved | 0.50 | 1.00 | 0.00 |
| ρ(R, U1) = 0.5 | 0.00 | 0.75 (= 1 − ρ²) | 0.00 |
| ρ(R, U2) = 0.5 | 0.00 | 1.00 | 0.00 |
| rank-2 predictor | 0.50 | — | 0.50 |
| OLS on 40 samples | 0.66 | — | 0.64 |
| preference change of the unique gain only | ≈ 0 | — | — |

**2. diag41_exp38** (local result, `icml_outputs/exp41_cross_residual/`). Per preference, it measures the deformation / texture removed by h − P(r):
- M1: +6 to +8 pp at the U1 and U2 vertices, ≈ 0 at the centroid;
- this explains 60–75 % of the U1 inversion;
- prespecified verdict: SUPPORTED in 1 / 3 arms, INCONCLUSIVE in 2 / 3. The removal tracks low λ_R rather than high λ_U1.

**3. diag41_exp37.** Decomposes target 85 → specialist 74 → conditional 57 into:
- unpredictability: ridge E[e1 | t1(X1)]; prep37 already gives R² 0.94;
- augmentation;
- student capacity / optimisation (the trained specialist);
- conditional optimisation.

**4. Oracle residual.** h_k − E_train[h_k | shape label], probed in every model, diagnostic only. It isolates residualisation failure from contrastive or conditional failure.

**5. Counterfactual leakage** (`evalfast`):
- M2 swapped for a same-shape, different-texture image, and M1 swapped for a same-shape, different-deformation image;
- measured: change of the residual, change of its own-factor predictions, and accessibility of the swapped-in factor.

## Prespecified decision rules (final weights, held-out, "robust" = mean and ≥ 2/3 seeds)

| hypothesis | prediction (support) | rejection |
|---|---|---|
| H1 failure to estimate the shared component | shape from e1 at C > oracle e1 + 20 pp, and the trained P has R² < post-hoc ridge − 0.05 | shape from e1 ≤ oracle + 10 pp |
| H2 removal of useful unique information | deformation from e1 < h1 − 3 pp (texture from e2 < h2 − 3 pp) | within 3 pp |
| H3 injection from the other modality | texture from e1 > 15 % (chance 10) or the swapped-in texture is predictable from e1 > 15 %; symmetric for e2 | ≤ 15 % and own predictions change < 5 % under swaps |
| H4 insufficient unique supervision | u_k accessibility of its own factor < e_k − 5 pp (the head loses what the residual has) | u_k ≥ e_k − 5 |
| H5 false negatives in contrastive learning | the oracle residual or e_k carries the factor while u_k does not, and G (shuffled) ≈ F | u_k tracks e_k |
| H6 failure of conditional optimisation | specialist recovery: the fixed specialist's own-factor accuracy > conditional own-vertex accuracy + 5 pp, while H ≈ the specialist | conditional within 5 pp |
| H7 excessive / premature residualisation | E (immediate) worse than F (progressive) by ≥ 3 pp on own-vertex accuracy, or collapse in E only | E ≈ F |

**Success of the cross-modal residual:** all of the following, robust.
- **REMOVES_SHARED:** shape from u_k at C ≤ B − 10 pp.
- **PRESERVES_UNIQUE:** own factor from u_k at its vertex ≥ B − 2 pp.
- **NO_INJECTION:** H3 rejected.
- **BETTER_STEERING:** own vertex − C at the head level ≥ B + 2 pp for U1 or U2, with own − best other ≥ 0.
- **NONCOLLAPSED:** erank ≥ 50 % of B's.
- **CONTROL_G:** G does not reproduce the gain (G < F − 3 pp).
- **LEARNED_STEERING:** F's own − C exceeds H's seed SD, and exceeds the frozen post-hoc residual on B.

**Final report:** for each of H1–H7, the hypothesis, its prediction, the observation, supported / rejected, and the smallest correction justified. Deliverables: `EXP41_THEORY.md`, `EXP41_PROTOCOL.md`, `EXP41_FINAL_REPORT.md`.

**Stop condition:** no new residual architecture or loss without an identified mechanism. No real data.
