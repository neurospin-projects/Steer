# EXPERIMENT 38 — End-to-end residual pathway in STEER V2 (protocol, 2026-12-20)

**Scope (revised by the user):** Trifeature V2 only. No real-data training.

**Infrastructure:** Jean Zay (standing instruction; the spec said TGCC).

## Architecture (Trifeature arm-D recipe, CLUB off; nothing else changed)

Per modality m and preference λ:

```
h_m = f_m(x_m, λ)                               (512-d, L2-normalised encoder output)
r_m = g_Rm(h_m)                                 (256-d shared head)
s_m = P_m(r_m)                                  (P_m: linear 256 -> 512, the shared-component predictor)
e_m = h_m - α(t) · stopgrad(s_m)                (residual)
u_m = g_Um(e_m)                                 (unique head reads the residual)
L   = λ_R L_R + λ_U1 L_U1 + λ_U2 L_U2           (original objectives: InfoNCE for R; the mined unified U1 NT-Xent and NT-Xent U2,
                                                 computed on u; the mined partner view goes through the same pathway)
```

- **Predictor update:** one Adam step (constant lr 1e-3) per encoder step on `MSE(stopgrad(h), P(stopgrad(r)))`, pooled over the 15 preferences of the step (view a of each modality). Only P is updated; P is not in the encoder optimiser.
- **Inference:** α = 1.
- **Routing:** exclusive routing is unchanged. The stop-gradient means L_Uk never reaches r_k or P_k.

## Arms (3 seeds each, 200 epochs, PaLoRA, 15 preferences per step)

| arm | α(t) | name |
|---|---|---|
| A, NoCLUB + shadow predictor | 0 throughout; P is trained but never subtracted (the objective is identical to Exp29 club0) | `exp38_cond_noresid` |
| B, immediate | 1 throughout | `exp38_cond_immediate` |
| C, delayed | 0 for t ≤ 0.1, then 1 | `exp38_cond_delayed` |
| D, progressive | 0 for t ≤ 0.1; ramps linearly to 1 by t = 0.3; then 1 | `exp38_cond_progressive` |

- **Reused references:**
  - Exp29 `cond_unifullexcl_club0` (NoCLUB, final);
  - Exp27 D (STEER V2.0 with CLUB);
  - Exp37 `cond_res` (residual distillation) and `cond_covweak`;
  - fixed specialists: Exp29 `fixed_unifullexcl_{R,U1,U2,C}` and Exp37 `fixed_club0_{U1,U2,C}`.
- **Arm A** reproduces NoCLUB with diagnostic checkpoints and a predictor fitted alongside, so the residual components can be measured for it too.
- **Not trained** (outside the revised scope): a preference-independent residual model and the shared-only warm-up arm E. Section 15's "same pathway on a preference-independent encoder" therefore cannot be decided.

## Diagnostic checkpoints

- Epochs 0, 10, 20, 40, 60, 100, 150 and final, i.e. 0 / 5 / 10 / 20 / 30 / 50 / 75 / 100 %.
- The predictors and their optimiser states are saved with each.
- Per-epoch log: predictor train MSE, held-out predictor MSE, norms of h, P(r) and e, ‖e‖/‖h‖, R² of h from P(r), α.

## Pre-launch tests (`verify38.py`, local 2026-12-20: RESIDUAL PATHWAY PASS)

- shapes;
- α = 0 is identical to the model without the pathway;
- stop-gradient (no gradient into r or P from L_U);
- routing at U1 / U2 / centroid / mixed / R;
- predictor-only step;
- encoder-only step;
- checkpoint reload;
- all four schedules.

## Evaluation (`eval38.py`)

- **What is probed:** h, r, fused R̂, P(r), e and u at the 15-point grid plus the centroid (final weights). Probes measure shape, deformation and texture accessibility, on held-out 3000 and test 200.
- **Controls at R / U1 / U2 / C:**
  - α = 0 bypass;
  - post-hoc ridge predictor (the converged linear optimum, which also audits convergence);
  - shuffled-pair predictor;
  - norm-matched random projection;
  - fixed R-heavy shared reference.
- **Geometry:** effective rank, dead dimensions, norms.
- **Gradients:** routed norms and shares, cos(U, R) on the base, aggregate vs centroid.
- **Training stages:** the same probes and controls at R / U1 / U2 / C.

Prespecified criteria and the primary checkpoint (final) are in the header of `analyze38.py`.

## Flag recorded before any result

On a barely trained model, a post-hoc linear ridge predicts h from r with held-out R² 0.96–0.99. If r keeps (almost) all of h after training too, a converged P subtracts nearly everything, unique information included. The predictor-control table and the e / u accessibility test this directly. The smoke run reports it on the trained NoCLUB reference.

## Launch (Jean Zay)

1. **On neurospin:**
   ```
   bash steer_v2/jeanzay/push_exp08.sh
   ```
2. **On Jean Zay:**
   ```
   J=$(sbatch --parsable --time=02:00:00 --export=ALL,MODE=smoke,EXP38_DATE=20261220 steer_v2/jeanzay/exp38.slurm) && AFTER=$J EXP38_DATE=20261220 bash steer_v2/jeanzay/submit_exp38.sh
   ```
3. **Pull:**
   ```
   bash steer_v2/jeanzay/pull_exp38.sh
   ```

**Stop condition:** report on Trifeature, then wait. No real-data transfer, no replacement of STEER V2.0.
