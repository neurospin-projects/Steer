# EXPERIMENT 40: optimised STEER trainer and the Experiment 39 CLUB variants on Trifeature (protocol, 2026-12-21)

**Scope:** Trifeature V2 only (user directive 2026-12-21: synthetic only until the framework is validated). No real-data run. The running Exp39 jobs are untouched.

**Infrastructure:** Jean Zay H100. Every job prints `nvidia-smi` (GPU recorded per job).

## Part I — Computation (all measured locally on an H100 NVL, `verify40.py`; repeated on Jean Zay by the smoke and bench jobs)

**Implementation (`exp40_fast_club/fast40.py`, `train.py --exp exp40 / exp41`).**
- The legacy trainer (`--exp exp29`, `exclusive_step` / `critic_step`) is unchanged and stays the reference.
- Optional flags:
  - `--batch-prefs`: stacked preferences. Merged per-preference kernels via ONE grouped convolution (`groups = 15`) and a batched matmul. The factored per-sample LoRA (`batch = "factored"`) is kept for comparison.
  - `--group-backward`: one `autograd.grad` per routed group instead of per group × preference.
  - `--pref-chunk k`: grouped forward / backward in chunks of k preferences. Exact; bounds memory.
  - `--fast-club`: exact critic decomposition `W[y;x] + b = (W_y y + b) + W_x x`, `T0 = diag(T1)`, row-blocked exact backward (`--critic-chunk`).
- No BatchNorm or dropout in the Trifeature model, so stacking preferences changes no statistics.
- Every loss stays per-preference: own positives, negatives, mined partners and CLUB pairs.

**Numerical equivalence:**

| | relative gradient error | context |
|---|---|---|
| grouped backward | 1e-7 – 2e-4 | strict fp32 |
| batched (merged kernels) and the factored form | 4.7e-3 – 4.3e-2 | under TF32 |
| legacy trainer's own TF32-vs-fp32 error | 1.4e-2 – 4.1e-2 | noise floor |
| fast critic | 1.3e-5 | strict fp32, unsaturated critic |
| one full optimiser step (critic + routed encoder + AdamW) | parameters within 2·lr of legacy | |

- The factored conv form differs by ~1e-3 even in strict fp32 with deterministic cuDNN (source not isolated).
- Routing:
  - every CLUB route and weighting reaches exactly the prespecified groups;
  - the r head is never reached;
  - the critic step writes no encoder gradient;
  - the cap ratio equals c on the accumulated U-adapter gradient.

**Speed (s / optimiser step, 15 preferences, batch 128, mined U1, all-layer LoRA; peak GB):**

| implementation | NoCLUB | CLUB β 0.25 | CLUB prog + cap 0.5 | CLUB 5 critic steps | backward calls |
|---|---|---|---|---|---|
| legacy | 1.65 (3.3) | 2.39 (56.9) | — | — | 45 |
| S unoptimised fast40 | 0.88 (30.7) | 1.70 (35.9) | 1.70 | 4.14 | 45–75 |
| C grouped | 0.90 (30.7) | 1.72 (35.9) | 1.74 | 4.17 | 5 |
| D batched + grouped | 1.02 (42.0) | 2.00 (43.9) | 2.00 | 4.44 | 5 |
| D, factored conv | 1.60 (39.0) | 2.74 (40.9) | 2.73 | 5.20 | 5 |
| E = D + fast CLUB | 1.03 (42.0) | 1.80 (43.3) | 1.76 | 3.42 | 5 |
| F = S + fast CLUB | 0.87 (30.7) | 1.50 (32.0) | 1.50 | 3.17 | 45–75 |
| **F5 = grouped, chunk 5 + fast CLUB (chosen)** | **1.00 (11.9)** | **1.66 (13.5)** | **1.62** | **3.30** | 15 |

- Batching the preferences does **not** pay on Trifeature: one merged convolution per preference is already efficient on 64 × 64 images.
- The "S" path (all 15 preference graphs kept, as fast40 does) is ~1.9× faster than legacy on NoCLUB. The source of that difference has not been isolated.
- F5 is chosen because it fits 4 runs per H100 (13.5 GB) at ≤ 10 % over the fastest variant.

**Concurrency** (F5, CLUB β 0.25, 1 epoch of 15 steps + per-epoch validation, local H100 NVL):

| runs / GPU | s / epoch each | throughput | GPU busy (median) | peak GPU mem total | CPU / run | host RSS / run |
|---|---|---|---|---|---|---|
| 1 | 44 | 1.0× | 89 % | 16 GB | 230 % | 7.6 GB |
| 2 | 60 | 1.47× | 99 % | 31 GB | 195 % | 8.2 GB |
| 3 | 83 | 1.59× | 99 % | 45 GB | 175 % | 8.3 GB |

The grid runs **2 trainings per GPU**: 1.47× throughput, each run 1.36× longer. The Jean Zay `bench` job repeats this table on its own H100.

## Training equivalence (prespecified before any trajectory; `equiv40.py`, gate of the main grid)

- **Runs:** 10-epoch matched trajectories, seed 42:
  - NoCLUB: legacy, legacy repeat, fast F5;
  - CLUB 0.5: legacy, legacy repeat, fast F5;
  - prog + cap 0.5: unoptimised fast40 vs F5;
  - 5 critic steps: unoptimised fast40 vs F5.
- **Floor:** legacy vs legacy-repeat (cuDNN / TF32 nondeterminism).
- **Criteria:**
  - **T1:** every epoch, relative train and validation objective difference ≤ max(2 %, 2 × floor).
  - **T2:** probes at R / U1 / U2 / C × 3 factors × {h1, h2, fusedR, u1, u2}, |Δ| ≤ max(3 pp, 2 × floor) for ≥ 95 % of comparisons.
- **Gate:** the main grid starts only if all four pairs pass.
- **Full-length check:** fast B vs the legacy `exp29_cond_unifullexcl_club0`, and fast A05 vs the legacy `exp27_cond_d9600unifullexcl`, over 3 seeds. Prespecified: every factor's own-vertex and centroid accuracy within 2 pp or 2 seed-SD.

## Part II — Exact Exp39 manifest transferred to Trifeature

- **Common to every arm:**
  - Trifeature reference recipe (exp27 D / exp29): mined unified U1, all-layer LoRA, 9,600 pairs, 200 epochs, PaLoRA, 15 preferences per step, exclusive routing;
  - critic Adam at lr 3e-4 with cosine annealing;
  - 3 seeds.
- **CLUB coefficient:** the Trifeature reference is β = **0.5**, against 0.25 in Exp39 on real data. Exp39's coefficients are kept, and A05 (β 0.5) is added as the synthetic reference.

| arm | β | routing of CLUB_k | r_k | weighting | ramp α(t) | critic warm-up | critic steps | cap c (β_max) | preference |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.25 | base_k + U adapters_k + u_k head | stop-grad | λ_Uk | const | — | 1 | — | conditional |
| A05 | 0.5 | same | sg | λ_Uk | const | — | 1 | — | cond |
| B | 0 | — (no critic) | — | — | — | — | — | — | cond |
| G | 0.25 | same | sg | global (1) | const | — | 1 | — | cond |
| P | 0.75 | same | sg | λ_Uk (budget = G) | const | — | 1 | — | cond |
| NB | 0.25 | U adapters_k + u_k head only | sg | λ_Uk | const | — | 1 | — | cond |
| E | 0.25 | base route | sg | λ_Uk | 0 ≤ 10 %, linear to 1 at 30 % | on | 1 | — | cond |
| E0 | 0.25 | base | sg | λ_Uk | progressive | off | 1 | — | cond |
| F01 | 0.25 | base | sg | λ_Uk | progressive | on | 1 | 0.1 (0.25) | cond |
| F05 | 0.25 | base | sg | λ_Uk | progressive | on | 1 | 0.5 (0.25) | cond |
| K | 0.25 | base | sg | λ_Uk | const | — | 5 | — | cond |
| FK | 0.25 | base | sg | λ_Uk | progressive | on | 5 | 0.5 (0.25) | cond |
| X | 0.25 | base | sg | λ_Uk at the centroid | progressive | on | 1 | 0.5 (0.25) | preference-independent (fixed C) |

**Notes on the manifest:**
- **No redundant arms.** Asymmetry (sg r) and λ-weighting are already STEER V2, so Exp39's "C" and "D" are A (Exp39 audit).
- **Cap measurement.** The cap is computed on the accumulated U-adapter gradients (conv + final adapters of modality k), and its activity is logged.
- **Total:** 39 trainings plus the 12 of Exp41 = 51, run as 26 GPU tasks.

## Part III — Evaluation (`evalfast.py`, final weights; snapshots at 0 / 5 / 10 / 20 / 30 / 50 / 75 %)

- **Probes:**
  - 15-point grid + centroid, held-out 3000 and test 200;
  - full linear probes of shape / deformation / texture for h1, h2, r1, r2, fusedR, u1, u2, concat [h1, h2] and fused [R̂, u1, u2];
  - 1-shot and 25-shot (3 draws) and MLP probes at R / U1 / U2 / C.
- **Separation:** CKA, ridge u ↔ r, RBF-HSIC with a permutation null, erank / dead dimensions / norms.
- **Critic** (`critic36 --which`): the run's own online critic against refitted critics at 10 %, 30 % and final. Saved critics and the critic optimiser are in every checkpoint.
- **Training logs (per epoch):** effective β, raw and AdamW-preconditioned CLUB / SSL ratios on U adapters, head and base, cap activity, critic updates, CLUB estimates.

## Prespecified success criteria (§24; final weights, held-out; "robust" = mean and ≥ 2/3 seeds)

1. **Quality:**
   - every factor at the centroid and at the validation-selected preference, from concat and fused (full and 25-shot), ≥ B − 2 pp;
   - fusedR shape at C ≥ B − 2 pp (shared preserved).
2. **Selectivity:** head level (fusedR → R, u1 → U1, u2 → U2), own vertex − centroid ≥ A's + 2 pp for at least one factor, robust, and no factor below A − 2 pp.
3. **Direction:** own − best other vertex ≥ 0 for R, U1 and U2 (robust).
4. **Overlap:**
   - shape from u1 and from u2 at C lower than A by ≥ 5 pp;
   - deformation / texture from r1 / r2 not higher than A + 2 pp;
   - HSIC ratio (u_k, r_k) not higher than A's.
5. **No collapse:** erank(u_k) ≥ 50 % of B's and dead dimensions ≤ 25 %, final and at every snapshot.
6. **Conditioning beyond X:** the arm's head-level own − centroid exceeds X's seed SD at the centroid for that factor (X has no preference response by construction).
7. **Practical:** wall time ≤ 1.5 × B's.

**Ranking (§25):** passes of criteria 1–7, then steering, quality, separation, seed stability and cost. At most two configurations are recommended for real data.

**Stop condition:** report Trifeature results and wait. No new objectives, no real-data launch.
