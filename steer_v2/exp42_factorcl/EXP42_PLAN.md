# EXP42: FactorCL mechanism, critic reliability and alternative CLUB targets (Trifeature only). Readiness plan, 2026-12-21

**Source of the protocol:** the user's Exp42 directive (identical to `directions/EXP42_PROTOCOL.md` on the bridge, which could not be pulled from this shell).

**Constraints:**
- Trifeature only. No real-data training, even if the results are positive.
- STEER V2.0 is not replaced automatically.
- Each stage runs only after the user authorises it.

## 0. Reconciliation with existing work (no duplication)

| item | existing | consequence for Exp42 |
|---|---|---|
| "FactorCL" baseline (Exp30 `factorcl_heads`, 3 seeds, Trifeature) | NOT FactorCL. V1 code (`pareto_ssl/benchmark.py`): within-modal CLUB(proj_u(h), sg proj_r(h)) + InfoNCE / NT-Xent. No conditional MI terms, no augmentation-conditioned critics. AdamW critic (wd 1e-4), clip 1.0, 1 critic step, critic BEFORE the encoder step on detached current-batch inputs | kept only as a reference ("V1 within-modal CLUB, preference-independent"). F0 / F1 need a genuine FactorCL-SSL implementation from the official repository |
| NCE-CLUB critic | `pareto_ssl/factorcl.py` `CLUBInfoNCECritic` (copy of FactorCL's): MLP([y; x]), 1 hidden layer 512, ReLU; CLUB = mean T0 − mean T1; InfoNCE learning loss | Stage A verifies it byte-for-byte against the official `critic_objectives.py`. The Exp40 fast critic (exact decomposition, row-blocked backward) is already verified against it: loss to 1e-6, gradients 1.3e-5 (fp32) |
| STEER critic training (Trifeature) | Adam (no wd), lr 3e-4 cosine, **no clip**, 1 step, critic step before the encoder step; **pooled over the 15 preferences: N = 1,920, 3.7 M pairs** (P0) | Section-2 differences already visible: optimiser, wd, clip, pooling |
| Critic diagnostics | `exp36/critic36.py`: original online critic vs continued (A_then_B) vs fresh refit, AUC, gradient cosine (Trifeature provider; `--which` added in Exp40) | extended rather than rewritten. Section 5 also needs score distributions, drift / adjacent-checkpoint evaluation and the P0–P4 strategies |
| Alternative CLUB targets C1 / C2 | implemented 2026-12-21 (uncommitted, **unverified**): `--club-target own/other_r/other_h` in train.py / fast40.py / common.load (critic width 256 + 512 for other_h); `verify42.py` interrupted before running | kept. C3 (u1 ↔ u2, directional routing) still to implement |
| Trifeature references (3 seeds each) | STEER V2.0 = `exp27_cond_d9600unifullexcl` (β 0.5); NoCLUB = `exp29_cond_unifullexcl_club0`; preference-independent matched = `exp29_fixed_unifullexcl_C`; fixed specialists `exp29_fixed_unifullexcl_{R,U1,U2}`; SimCLR = `exp30 simclr_both` | reused |
| **STEER F05 on Trifeature** | **does not exist**: it is in the Exp40 grid, which has not started (gate decision pending) | ambiguity A1 |
| Optimised trainer (Exp40 F5) | equivalence passed for NoCLUB, CLUB 0.5 and F05 (TF32-perturbation gate); failed only for K (5 critic steps, collapsing) | Exp42 training uses F5 (grouped backward, 5-preference chunks, exact critic). **No preference batching**: measured slower on Trifeature |

## 1. Stages, gates and outputs

| stage | content | needs training? | gate to the next stage |
|---|---|---|---|
| **A. FactorCL audit + numerical equivalence** (§1–3) | Read the paper, official `critic_objectives.py`, `multibench_model.py`, the synthetic and MultiBench notebooks, App. D.1 and Alg. 3. Write the mathematical formulation, architecture diagram and line-by-line comparison table. Numerical equivalence (scores, InfoNCE loss, NCE-CLUB penalty, gradients on critic params and inputs, one optimiser step) on identical tensors: official vs `pareto_ssl.factorcl` vs Exp40 fast / blockwise critic | no (CPU / one GPU, minutes) | every discrepancy explained as intended or a bug |
| **B. Critic diagnostics on existing checkpoints** (§5–7, frozen) | Online vs continued vs fresh critics at 0 / 10 / 30 / 50 / 100 %. AUC, InfoNCE vs floor log N, score distributions, gradient cosine / norm ratio, encoder and head CLUB gradients, erank. Representation drift and adjacent-checkpoint critic transfer. P0 / P1 / P2 / P3 / P4 / P0-matched critics on frozen representations (convergence, alignment, timing). Models: STEER V2.0, NoCLUB, fixed-C (and the Exp30 V1 reference) | no (frozen) | critic strategy chosen for S01 / S11 (or "pooling not the cause") |
| **C. Semantic gradient analysis** (§8–9) | Per modality and preference: CLUB-gradient alignment with the R / U1 / U2 objective gradients and with diagnostic supervised-probe gradients for shape / deformation / texture (labels never in SSL). Formulations C0, C1, C2, C3 on frozen checkpoints; small controlled perturbations along −∇CLUB to validate. Leakage, linear and nonlinear dependence | no | **at most two** of C1–C3 selected |
| **D. FactorCL training** (§4) | F0 faithful FactorCL-SSL (image adaptation documented), F1 matched backbone, 3 seeds each | yes (6 runs) | |
| **E. Fixed-preference specialists** (§10) | per selected formulation: fixed R / U1 / U2 / C, 3 seeds | yes (≤ 24 runs) | a candidate whose U1 (U2) specialist is not ≥ 3 pp better than its centroid on deformation (texture), consistently, is stopped |
| **F. Conditional STEER 2 × 2** (§11) | S00 / S01 / S10 / S11 at the F05 cap (c 0.5) + matched preference-independent model with the winning objective, 3 seeds | yes (15 runs) | |
| **G. Evaluation and report** (§12–15) | `evalfast` (exists: grid probes, 1 / 25-shot, MLP, oracle / post-hoc controls, separation, leakage) + adapter-off, fixed-probe cross-preference transfer, both evaluation sets, specialist recovery under both definitions; Q1–Q12 | no | thresholds frozen before stage F |

## 2. Configuration manifest (common to every training)

- **Data and schedule:**
  - Trifeature V2, 9,600 pairs (2,400 per epoch), 200 epochs, batch 128;
  - mined unified U1 (label-free), all-layer LoRA, PaLoRA annealing, 15 preferences per step;
  - exclusive routing, AdamW lr 3e-4 with cosine schedule;
  - final weights primary; `--val-every 5`; seeds 42–44.
- **Trainer:** Exp40 F5 (grouped backward, `--pref-chunk 5`, exact fast critic); 2 runs per H100.
- **Critic default (P0):** as STEER V2.0. Alternative critic strategies only as selected in stage B.

## 3. Estimated compute (H100; measured Exp40 timings, 2 runs per GPU)

| stage | runs | GPU-h (approx.) | wall clock |
|---|---|---|---|
| A | — | < 0.5 | same day |
| B | frozen-critic fits on 4 models × 3 seeds × 5 checkpoints × 6 strategies | 6–10 | a few hours |
| C | gradients and perturbations on frozen checkpoints | 2–4 | hours |
| D | 6 FactorCL runs (single preference: far cheaper per step than STEER) | ~4–6 | ~2 h |
| E | ≤ 24 fixed specialists (~0.5–0.8 h each) | ~15 | ~4 h |
| F | 15 conditional runs (~2.7 h each at 2 per GPU) | ~45 | ~6–7 h |
| G | evaluations (~1 h each, CPU-heavy probes) | ~50 | parallel |
| **total** | | **~120–130** | spread over the gates |

## 4. Remaining ambiguities (need the user's decision)

1. **A1. F05 on Trifeature** is a required reference, but it only exists in the blocked Exp40 grid. Either:
   - (a) unblock Exp40 (K / FK decision) and reuse its F05; or
   - (b) train F05 (3 runs) inside Exp42.
2. **A2. β of the F05 cap:** Exp39 F05 used β_max 0.25 (real-data reference); the Trifeature STEER V2.0 reference uses β 0.5. Proposed: **β_max 0.5** (Trifeature reference), with A1 using the same.
3. **A3. Faithful FactorCL-SSL on images (F0).** The official SSL version uses augmentation-conditioned critics (X1′, X2′) and was written for vector / MultiBench encoders. The image adaptation is decided after stage A reading: same augmentations as STEER for X′, AlexNet encoders, the official critic and head layout. It will be documented before training.
4. **A4. Official code access.** Read from the public GitHub repository (network fetch, read-only). Nothing is uploaded.
5. **A5. Bridge sync.** This shell cannot pull or push the bridge (no GitHub credentials). Each publication is committed locally and pushed by the user from VS Code, as for Exp39.
6. **A6. Thresholds.** The pilot specialisation threshold is 3 pp own-vertex (and own-specialist vs centroid), consistent in ≥ 2/3 seeds, with own-vertex loss ≤ 2 pp against NoCLUB. They will be frozen in `EXP42_PROTOCOL_FROZEN.md` before stage F.
