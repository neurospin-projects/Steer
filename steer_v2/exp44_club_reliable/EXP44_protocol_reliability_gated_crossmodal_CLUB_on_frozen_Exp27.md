# EXP44 protocol: reliability-gated cross-modal CLUB on the frozen Exp27 STEER V2.0 checkpoint (Trifeature V2, seed 42, centroid)

This protocol was frozen before any Jean Zay run. Code: `steer_v2/exp44_club_reliable/` (`critic44.py`, `train44.py`, `verify44.py`). Launcher: `steer_v2/jeanzay/exp44.slurm`.

## 1. Starting checkpoint

- **Checkpoint:** `exp27_cond_d9600unifullexcl_s42` (STEER V2.0: conditional PaLoRA, unified mined U1, exclusive routing, CLUB 0.5 on own-modal targets, 200 epochs).
- **Preference:** fixed at the centroid (1/3, 1/3, 1/3).
- **Reproduction:** the snapshot `s000` of the control arm holds the Exp27 weights unchanged. It is re-evaluated with evalfast (linear and MLP probes, held-out and test sets) and mon42, then compared with the existing Exp27 evaluation. Any difference above 0.5 pp is reported.
- **Existing Exp27 seed-42 evaluation (centroid, held-out, linear):**

  | Representation | Factor | Linear % | MLP % |
  |---|---|---|---|
  | u1 | deformation | 81.1 | 83.7 |
  | u2 | texture | 50.0 | 48.1 |

  - This is the weakest texture seed of the three: s43 52.6, s44 61.2.
  - **Adequacy gate:** own unique factor ≥ 30 % and shape ≥ 30 % (the Exp43 gate). It is met.
- **Frozen:** both encoders (base and every LoRA adapter), `proj_r1`, `proj_r2`, and the Exp27 own-modal critics (not used).
- **Trainable:** `proj_u1` and `proj_u2`, plus the Exp44 critics in their own fitting phases only.
- **Drift check:** after every block, the run aborts if any frozen tensor changed.

## 2. Critic and CLUB convention

- **Critic:** `pareto_ssl.factorcl.CLUBInfoNCECritic(256, 256, 512, 1, "relu")`, i.e. Linear(512,512), ReLU, Linear(512,512), ReLU, Linear(512,1). Verified in `verify44`. Optimiser: Adam, lr 1e-4, constant.
  - *Difference from Exp27:* Exp27 trained its critics with Adam at 3e-4, cosine-decayed together with the encoder, one step per encoder step, on own-modal targets.
- **Directions (cross-modal):**
  - C12 = CLUB(u1, sg r2);
  - C21 = CLUB(u2, sg r1).
- **Estimate:** `critic(x=u, y=r)` = mean_i T(r_i, u_i) − mean_ij T(r_i, u_j).
- **Critic loss:** `learning_loss(u, r)` = −(mean_i T_ii − mean_i logsumexp_j T_ij + log B), the FactorCL InfoNCE objective.
- **Penalty (Exp27 convention, unchanged):** beta · clamp(C, min=0). The signed estimate and the clamped fraction are logged.
- **During head updates:** critic parameters are frozen, but the gradient flows through the critic into u. Neither u nor the critic input is detached; r is detached.

## 3. Critic fitting (label-free)

- **Cached pool:** frozen h1, h2, r1, r2 on 2 augmented passes over the 9,600 training pairs (19,200 rows), view a of each modality, with its own RNG.
  - The critic inputs u = proj_u(h) are recomputed after every block of head updates.
  - 1,280 training-pair indices (all their augmented rows) are held out from critic training. They form fixed validation batches of 128.
- **Batches:** critic training batches are fresh random batches of 128 from the remaining rows.
- **Reference critics:** two per direction, independently initialised. Each is trained until its held-out InfoNCE loss has not improved by more than 0.005 nats over 10 evaluations (one every 50 updates). The best-validation weights are then restored (early stopping).
  - *Why early stopping:* the cache is finite, and critics overfit it (found in the synthetic checks).
- **Criterion A:** the main critic's held-out loss must be within 0.1 nats of the best reference. The references are the "further optimised" estimate, so passing A also means further optimisation does not substantially improve the loss. The InfoNCE floor −log 128 is logged but is never a requirement.
- **Criterion B:** checked against **every** reference, on identical validation batches:
  - gradient cos ≥ 0.7 for both:
    - d C / d u, **tangential component**: u is L2-normalised, so the radial component has no effect on u and only inflates cosines (found in the smoke test);
    - the induced gradient on the unique-head parameters;
  - norm ratios in [0.5, 2] for both;
  - batches where any gradient norm is below 1e-7 are excluded from directional comparisons and counted.
- **Reference self-agreement:** the two references must pass B against each other. Otherwise the result is a **critic-reliability failure**: the club arm stops and reports it, and the thresholds are not relaxed.
- **AUC:** logged as a diagnostic only, never used as a gate.
- **Gate procedure:** the main critic trains in chunks of 25 updates, with the gate checked after each chunk.
- **Budgets (prespecified):**

  | Phase | Main critic | Each reference |
  |---|---|---|
  | Initial fit | 30,000 updates | 30,000 updates |
  | Each refresh | 3,000 updates | 3,000 updates (warm start) |

  - Budget exhausted without passing the gate: stop and report.
- **Fresh refit:** every 5 refreshes, one reference is refitted from scratch and its agreement with the warm references logged. If it disagrees, it replaces the worse-agreeing warm reference, and the event is counted.

## 4–5. Information removal and alternation

- **Objectives:** the original Exp27 unique objectives at the centroid:
  - L_U1 = unified mined U1 (`train.unified_u1`, "unified", alpha 1, mining file `mining9600_s42`);
  - L_U2 = NT-Xent.
- **Combined gradient, per unique head (Exp39 cap):**
  - g = g_SSL + alpha · g_CLUB;
  - alpha = min(0.5, 0.5 · ‖g_SSL‖ / (‖g_CLUB‖ + 1e-8));
  - computed on that head's own parameter gradients. Under exclusive routing, the unique head receives exactly these contributions.
- **Optimiser:** AdamW, lr 3e-4 constant, weight decay 1e-4. Identical in both arms.
- **Schedule:**
  1. Initial critic fit and gate.
  2. 10 head updates.
  3. Recompute the critic inputs.
  4. Warm-refit the references.
  5. Refresh the main critic until the gate passes.
  6. Repeat.
- **Pilot length:** 300 head updates, i.e. 30 refreshes.
- **Measured and reported:** critic updates per refresh, refresh time and total wall time, to size any longer continuation.

## 6. Arms

| Arm | Gradient applied to the unique heads | Critics |
|---|---|---|
| Control | g_SSL only | fitted and gated exactly as in the club arm, as a diagnostic: the CLUB estimate is measured in both arms |
| Club | g_SSL + alpha · g_CLUB | gated as above; a failed gate stops the arm |

- **Matched in both arms:** checkpoint, critic pool, data order, augmentations, mining, optimiser, number of updates.
- **Data independence:** the head-data sampler and its workers have their own generators, so critic work cannot change the head batches. Checked locally: identical step-1 and step-2 losses in both arms.

## 7. Monitoring

- TensorBoard at `icml_outputs/jeanzay/exp44_club_reliable/<date>/tb/{control,club}_s42`.
- Custom-scalar groups for critic reliability, CLUB optimisation and losses.
- All tags listed in the spec, under `critic12/`, `critic21/`, `club/`, `grads/`, `updates/`, `losses/`, `health_*`, `dependence/`, `retrieval/`, `routing/` and `compute/`.

## 8. Evaluation and prespecified criteria (labels used only here)

- **Probes:** evalfast at s000 (the reproduction), s030, s090, s150 and final, covering h1, h2, r1, r2, u1 and u2. Linear probes on the held-out and test sets; MLP probes on h and u.
- **mon42:** at s000, s150 and final: fresh refitted-critic dependence (AUC), shared-head unique leakage, effective rank.
- **HSIC and linear CKA:** complementary diagnostics only.

**Success criteria, per unique head (club arm, against both s000 and the control):**

| Criterion | Requirement |
|---|---|
| S1 | shape from u_k drops ≥ 10 pp in the linear **and** MLP probes, held-out |
| S2 | own unique factor (deformation from u1, texture from u2) loses ≤ 3 pp |
| S3 | no collapse: no unique loss > 3 pp together with (erank < 50 % of control, or mean cosine > 0.9, or dead fraction > 0.5) |
| S4 | gate passed at every refresh during active removal (reliable critic gradients) |
| S5 | frozen drift = 0 (enforced) |

- **Classification:**
  - SUCCESS: both heads pass;
  - PARTIAL: one head passes, with the asymmetry explained;
  - NEGATIVE: the dependence estimate drops but unique information is lost;
  - INEFFECTIVE: S1 fails;
  - CRITIC-RELIABILITY FAILURE: the gate is unattainable.

## 9. Known risk, found before launch (synthetic checks in `verify44`)

- **Strong dependence:** with u = normalise(3 W r + noise), two independently initialised, converged critics reach validation losses of −4.58 and −4.62, near the floor of −4.85. Their gradients agree only at cos ≈ 0.56 (norm ratio ≈ 0.97), below the 0.7 threshold.
- **Interpretation:** when dependence saturates the InfoNCE bound (log B), many critics fit the data equally well. Their derivatives with respect to u are not pinned down.
- **Expected consequence:** if the real u_k–r_other dependence is in this regime (fresh-critic AUC ≈ 0.95 in Exp43), the club arm may stop with a critic-reliability failure. That is the prespecified outcome, and the thresholds are not relaxed.
- **Measurement:** the verify job's 20-update dry run on the real Exp27 weights logs the reference agreement on real data.

## Scope

- One seed; no grid; no preference variation; no real data.
- Additional seeds only if the pilot demonstrates the mechanism.
- Results, tables and report go to the bridge under `experiments/exp44/`. Then stop for discussion.
