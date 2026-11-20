# PRISM — ablation catalogue

Every ablation axis, what has been run, the numbers, and where the artifacts live.
Companion to `SUPPLEMENTARY_MATERIAL.md` (setup, dimensions, data generation).

Two metric families are used and must never be mixed in one table:

- **Trifeature** — per-task 1-shot linear-probe accuracy, best over the 15 preferences
  *within each seed*, then mean ± sd over seeds; plus **PCG** (Pareto coverage gain) over
  the 3-objective front. Baselines are single points, so they get no preference selection.
- **MultiBench** — binary **acc2 (zero-included)** on test, probe fitted on the valid split
  (legacy protocol), λ selected per seed on validation. Non-neutral acc2 and AUC also logged.

---

# 0. Where things live

| what | path |
|---|---|
| Supplementary material (setup, dims, data gen, placement ablation) | `SUPPLEMENTARY_MATERIAL.md` |
| This catalogue | `ABLATIONS.md` |
| Placement ablation raw runs | `pareto_ssl/tri_ablation/{sweep,test}/_parts/<placement>_a<alpha>_s<seed>/` |
| Placement ablation launcher | `pareto_ssl/trifeature/jeanzay/launch_placement_ablation.sh` |
| Trifeature main sweep (PRISM arms + baselines, corr00/25/50) | `pareto_ssl/results_corr_sweep/_parts/` |
| Trifeature colour pair (M3/M2) | `pareto_ssl/results_M3M2/_parts/`, `pareto_ssl/results_M3M2_m3nocolor/_parts/` |
| MultiBench checkpoints + λ curves | `pareto_ssl/multibench/results/Output/multibench/<ds>/approach<N>/<run>/readout_dim/` |
| MultiBench baseline probes | `pareto_ssl/multibench/results/Output/probe/multibench/<ds>/approach2/` |
| Loss-weighted baseline control | `EXPERIMENT_loss_weighted_baselines.md` |
| Model-PID across the simplex | `RESULTS_model_pid_trifeature.md`, `pareto_ssl/multibench/pid_analysis/` |
| λ-stability / readout history | `REPORT_decompR_and_readout.md`, `RESULTS.md` |
| Consensus λ selection | `pareto_ssl/multibench/consensus_pick.py` (authoritative) |

---

# 1. Status at a glance

| # | ablation axis | status | headline |
|---|---|---|---|
| A1 | Conditioning **placement** (enc / proj / both) × strength α | **done**, 5 seeds | `both` is worst; enc ≈ proj on HV, enc wins on λ-axis quality |
| A2 | **λ_club** (CLUB decorrelation weight) | **done**, 5 seeds, 4 datasets | **β = 0.25 is best on all three MultiBench sets**; the per-dataset arms currently reported are partly historical |
| A3 | **Read-out** (dim / dim_pca / dim_rand / amp / none) | **done**, 5 seeds | allocation matters, *which* coordinates does not; PCA read-out collapses |
| A4 | **Modality pair × augmentation** (M1/M2 vs M3/M2, simclr vs nocolor) | **done**, 5 seeds | augmentation destroys the factor it is invariant to (+0.165 U1 from `nocolor`) |
| A5 | **Factor–label correlation** (corr00 / 25 / 50) | partial (n=1–3 off corr00) | PRISM holds up as R/U correlation rises |
| A6 | **Baseline width matching** (FactorCL proj_dim ladder) | **done** 70/400, **640 pending** | 6× the readout budget buys FactorCL < 2 points |
| A7 | **FactorCL full-concat control** `[R,U1,U2]` at PRISM's budget | **done**, 5 seeds | PRISM +4.75 acc2 at 64 dims, 5/5 seeds, p = 0.0036 |
| A8 | **Loss-weighted baselines** (15 weightings of GMC/CoMM/FactorCL) | **done**, MOSEI + multitask | best-of-15 baseline still below PRISM; 0 weightings shared across tasks |
| A9 | **Probe-fit protocol** (valid / train / trainval) | done MOSEI + UR-FUNNY; MOSI 3-way | train-fit lifts everyone, keeps the ordering |
| A10 | **Model PID across the simplex** | done Trifeature; MOSEI invalid | information follows λ monotonically (ρ ≈ +0.95 on all three axes) |
| A11 | **M preferences per minibatch** (M ∈ {1,3,5,15}) | **done** — 5 settings, 5 seeds | accuracy flat down to M = 5 at 3.8–4.3× less compute; the exception is UR-FUNNY at β = 0.25 (M=5 −1.47, p = 0.017) |
| A12 | **Annealing mode** (power vs linear centre-to-target) | **implemented, not run** | — (the only unrun item of the two) |
| A13 | **LoRA rank / LoRA LR multiplier** | **never swept** | rank 4, 10× LR inherited, untested |
| A14 | **Encoder width** (`enc_dim`) for baselines | **never swept** | the real FactorCL bottleneck (40-d) |
| A15 | **Preference grid resolution** (simplex side) | **never swept** | side 5 = 15 preferences throughout |
| A16 | **Epoch budget** | launcher exists, unreported | `launch_epoch_ladder.sh` |

---

# 2. Done — with numbers

## A1. Where should the preference act?  (Trifeature, corr00, test, 5 seeds)

Full protocol and the α-sweep in `SUPPLEMENTARY_MATERIAL.md` §S3. Selected on validation
with 3 seeds (α = 8 won for all three placements), read once on test with 5 seeds.

| placement | α | PCG | best R | best U1 | best U2 | dW/W enc | dW/W head |
|---|---|---|---|---|---|---|---|
| **enc** | 8 | **0.2198 ± 0.0077** | 0.9998 | **0.2728** | 0.3714 | 0.796 | — |
| proj | 8 | 0.2138 ± 0.0103 | 0.9948 | 0.2010 | **0.4149** | — | 1.106 |
| both | 8 | 0.2029 ± 0.0095 | 0.9969 | 0.1829 | 0.3909 | 0.846 | 1.231 |

Independently, in the main corr00 sweep at λ_club = 0.5 (same conclusion, different harness):

| placement | PCG | best R | best U1 | best U2 |
|---|---|---|---|---|
| enc | 0.2198 ± 0.0077 | 0.9998 | 0.2916 ± 0.0266 | 0.3746 ± 0.0396 |
| proj | 0.2020 ± 0.0079 | 0.9961 | 0.1960 ± 0.0136 | 0.3531 ± 0.0376 |
| both | 0.1934 ± 0.0077 | 0.9949 | 0.1899 ± 0.0139 | 0.3440 ± 0.0352 |

On MOSEI the proj arm is additionally **λ-inert** (flat curve, seed-pair ρ = −0.05,
consensus λ ranked 11/15), which is the actual reason to prefer `enc` — not hypervolume.

**Answers:** "why not condition everything?" — tried at three strengths, consistently worst.

## A2. λ_club sweep  (5 seeds, valid fit, `dim` read-out)

Updated 2026-09-24. **Two cells that drove the original arm choices were single-seed and
wrong by ~5 points** (AV-MNIST lc 0.25 / lc 1.0); both are now 5 seeds. Numbers below are
at the **consensus λ** — the protocol actually reported — not per-seed argmax; on MOSEI the
two rules rank the arms differently.

**Per-seed argmax** (the selection rule, complete in every cell):

| dataset | lc 0 | lc 0.25 | lc 0.5 | lc 1.0 | reported arm |
|---|---|---|---|---|---|
| MOSEI | 64.84 ± 3.88 | **65.83 ± 1.34** | 63.90 ± 2.49 | 59.79 ± 1.45 | lc 0.25 |
| UR-FUNNY | 59.24 ± 2.72 | **59.77 ± 1.99** | 58.56 ± 0.52 | 58.09 ± 0.78 | lc 1.0 |
| AV-MNIST † | — | **69.43 ± 0.45** | 69.16 ± 0.53 | 68.24 ± 0.94 | lc 0.5 |
| MOSI | — | 57.81 ± 2.47 | 57.76 ± 3.79 | **58.31 ± 4.06** | lc 1.0 |

**At the consensus λ** (what gets reported; blanks = consensus round never run):

| dataset | lc 0 | lc 0.25 | lc 0.5 | lc 1.0 |
|---|---|---|---|---|
| MOSEI | **68.38 ± 0.17** (n=3) | 66.41 ± 0.79 | 65.47 ± 1.15 | 60.22 ± 1.65 (n=3) |
| UR-FUNNY | — | **59.51 ± 0.83** | 57.60 ± 1.73 | 58.19 ± 1.76 |
| AV-MNIST † | — | **69.45 ± 0.50** | 69.16 ± 0.53 | 68.30 ± 0.90 |

† AV-MNIST is 10-class, so its cells are **top-1 accuracy**, not acc2.

Trifeature: CLUB barely moves it. PCG lc 0 → 0.2382 ± 0.0080, lc 0.5 → 0.2198 ± 0.0077,
lc 1.0 → 0.2278 ± 0.0116; on mean per-task accuracy the three are 55.33 / 55.53 / 55.59,
i.e. a 0.26 spread against sds of 0.8–2.0. The reported arm is lc 0.5.

**Three things to state in the paper.**

1. **β = 0.25 is best on all three MultiBench datasets**, on both selection rules, yet
   carries the reported flag on only one. Neither deviation is significant — UR-FUNNY
   0.25 vs 1.0 p = 0.114, AV-MNIST 0.25 vs 0.5 p = 0.37 — so a single β = 0.25 everywhere
   is the simplest defensible choice and would remove both stray flags.
2. **The UR-FUNNY lc 1.0 choice was never a selection.** Per the provenance note it was
   identified after the fact as "the only arm whose consensus gives the already-published
   λ* = (0, .5, .5)". It is the worst or second-worst arm on validation and test under both
   probe protocols.
3. **MOSEI lc 0 — the no-CLUB arm — is the best consensus cell on that dataset**
   (68.38 ± 0.17 vs 66.41 for lc 0.25), though only n = 3. If it holds at n = 5 the CLUB
   term is not earning its place on the headline dataset. Two probes would settle it.

## A3. Read-out ablation

Trifeature, enc decomp_R, λ_club 0.5, 5 seeds:

| read-out | PCG | best R | best U1 | best U2 |
|---|---|---|---|---|
| `dim` (reported) | 0.2198 ± 0.0077 | 0.9998 | 0.2916 | 0.3746 |
| `dim_rand` | **0.2532 ± 0.0136** | 1.0000 | 0.2772 | 0.4960 |
| `dim_pca` | 0.1207 ± 0.0104 | 0.5553 | 0.1708 | 0.2945 |
| `amp` (legacy √λ, 768-d) | 0.2015 ± 0.0672 | 0.8287 | 0.2281 | 0.4153 |

MOSEI, lc 0.25, 5 seeds (acc2): `dim` 65.83 ± 1.34, `dim_pca` 66.51 ± 0.77,
`dim_rand` **66.77 ± 0.13**. AV-MNIST lc 0.5 (top-1): `dim` 69.16 ± 0.53, `none` 69.75 ± 0.16.

**Read this honestly.** `dim_rand` uses the *same per-block budget* as `dim` but picks
random coordinates inside each block, and it matches or beats `dim` everywhere. So the
mechanism is the **allocation of the budget across R/U1/U2**, not any particular choice of
coordinates. `dim_pca` collapses because the PCA basis is fitted per-λ and destroys the
block structure. This is a claim *about* the method, not a weakness — but reporting `dim`
while `dim_rand` scores higher needs one sentence of justification (`dim` is deterministic
and needs no fitting), or switch the reported read-out.

## A4. Modality pair × augmentation  (Trifeature, enc lc 0.5, 5 seeds)

| pair | U1 factor | augmentation | PCG | best R | best U1 | best U2 |
|---|---|---|---|---|---|---|
| M1/M2 | deformation | simclr | 0.2198 ± 0.0077 | 0.9998 | 0.2916 ± 0.0266 | 0.3746 ± 0.0396 |
| M3/M2 | colour | simclr | 0.2123 ± 0.0073 | 0.9740 ± 0.0427 | 0.2641 ± 0.0319 | 0.4023 ± 0.0613 |
| M3/M2 | colour | **nocolor** | **0.2439 ± 0.0118** | 0.9889 ± 0.0143 | **0.4291 ± 0.0688** | 0.4072 ± 0.0486 |

Dropping `ColorJitter` + `RandomGrayscale` lifts the colour-unique axis by **+0.165
absolute** (0.264 → 0.429). Model-PID agrees: U1 0.782 → 1.280 bits, shape leak at the U1
vertex 2.333 → 1.003 bits. The same argument predicts `RandomResizedCrop` is suppressing
**deformation** in the M1/M2 pair — the symmetric control (geometry-preserving augmentation
for M1) has **not** been run.

## A5. Factor–label correlation  (Trifeature, enc decomp_R, PCG)

| corr | lc 0 | lc 1.0 |
|---|---|---|
| corr00 | 0.2382 ± 0.0080 (n=5) | 0.2278 ± 0.0116 (n=5) |
| corr25 | 0.2018 (n=1) | 0.2354 (n=1) |
| corr50 | 0.2307 ± 0.0217 (n=3) | 0.2583 ± 0.0058 (n=3) |

Only corr00 has 5 seeds at the reported λ_club. Either complete corr25/corr50 to 5 seeds at
lc 0.5, or present this as a qualitative robustness check.

## A6 / A7. Baseline width and the full-concat control  (MOSEI, valid fit, 5 seeds)

FactorCL's probe input is the official `get_embedding()` — **all 10 heads concatenated**,
i.e. the complete `[R, U_v, U_t]`, not the shared block.

| FactorCL | head width | readout dims | acc2 | non-neutral | AUC |
|---|---|---|---|---|---|
| official recipe | 7 | 70 | 61.57 ± 0.71 | 67.05 ± 0.42 | 65.58 ± 0.39 |
| official recipe | 40 | 400 | 61.94 ± 1.07 | 67.05 ± 1.35 | 65.92 ± 1.53 |
| our recipe | 7 | 70 | 62.41 ± 0.37 | 68.35 ± 1.18 | 67.15 ± 0.31 |
| our recipe | 40 | 400 | 64.18 (n=1) | 70.99 | 69.91 |
| full concat → PCA to 64 | 7 | **64** | 61.08 ± 0.72 | 66.54 ± 0.74 | 65.27 ± 0.66 |
| **PRISM z_λ\*** | — | **64** | **65.83 ± 1.34** | **70.92 ± 2.18** | **70.97 ± 1.53** |

Paired by seed at the identical 64-dim budget: **+4.75 ± 1.74 acc2** (t(4) = 6.10,
p = 0.0036), **+4.38 non-neutral** (p = 0.0137), **+5.70 AUC** (p = 0.0017), **5/5 seeds**.

Sub-representations (valid fit, 5 seeds): `head_u` alone (14 d) 61.25 ± 0.32,
FactorCL-S `[R]` (28 d) 61.20 ± 0.74, FactorCL-U (42 d) 61.47 ± 0.86, all 10 heads (70 d)
61.57 ± 0.71 — **5× the width buys 0.3 points**. CKA(z_R, z_U) = **0.939 ± 0.023**.

**Why the ceiling is structural.** `enc_dim = 40` per modality for both methods, and every
FactorCL head is an MLP of the same `(h_v, h_t) ∈ ℝ⁸⁰`. The concatenation is a deterministic
function of 80 numbers at *any* head width, so widening heads adds no information — only a
nonlinear lift for the linear probe. Encoders (40) and epochs (200) are matched between
PRISM and every FactorCL arm.

## A8. Loss-weighted baselines — "why not train 15 weighted baselines instead?"

Full writeup in `EXPERIMENT_loss_weighted_baselines.md`. Single-label MOSEI:

| method | chosen weights | acc2 | non-neutral | AUC |
|---|---|---|---|---|
| **PRISM** (consensus λ, 5 seeds) | — | **66.41** | **72.81** | 71.83 |
| GMC, best of 15 | 0.214 / 0.786 | 65.91 | 70.69 | 71.65 |
| CoMM, best of 15 | 0.071 / 0.929 | 65.30 | 69.25 | 70.76 |
| FactorCL, best of 15 | 0.25 / 0 / 0.75 | 62.44 | 70.19 | 65.44 |

On `mosei_multitask`, **zero** weightings are acceptable for all 5 tasks simultaneously for
any baseline — 15 separate trainings still do not give one model that serves every task.

## A9. Probe-fit protocol

MOSEI, PRISM lc 0.25, `dim`, 5 seeds: valid-fit **65.83 ± 1.34** → train-fit
**68.87 ± 0.18** (non-neutral 70.92 → 76.03, AUC 70.97 → 74.41). FactorCL pd7-official
moves 61.57 → 63.28 over the 4 seeds that have it. The **ordering is unchanged** and
train-fit is the standard linear-evaluation protocol, so it is a presentation choice, not a
result. Train-fit also stabilises consensus λ (5/5 acceptance, worst rank 3).

**Caveat found and fixed 2026-09-21:** `probe.py` hard-coded the FactorCL S/U ablation and
the PCA-64 width match to fit on *valid*, ignoring `--probe_fit`. Under `PROBE_FIT=train`
those rows were on a different protocol from the headline in the same file. Fixed with
`_variants_pf` (`probe.py:1542`); inert for valid-fit, so no reported number changed.

## A10. Model PID across the simplex

`RESULTS_model_pid_trifeature.md`. Decomposition of I(X1, X2; ŷ) by BROJA-2PID, shuffled-
target floor subtracted, 1-shot probe, out-of-fold ŷ.

| preference | R (bits) | U1 | U2 |
|---|---|---|---|
| (1, 0, 0) | **3.886 ± 0.012** | 0.029 ± 0.003 | 0.099 ± 0.012 |
| (0, 1, 0) | 1.448 ± 0.041 | **1.111 ± 0.067** | 0.002 ± 0.001 |
| (0, 0, 1) | 0.942 ± 0.087 | 0.000 ± 0.002 | **1.317 ± 0.078** |

Spearman(own λ, own component) = +0.968 / +0.968 / +0.952 across the 15 preferences.
Dataset-PID reference reproduces the generator (3.874 / 3.107 / 3.114 vs theory
3.907 / 3.322 / 3.322). Baselines: FactorCL-concat R 3.249 / U1 0.091 / U2 0.512 — the
U blocks are near-empty, which is the mechanism behind A7.

**MOSEI model-PID is retracted**: the shuffled-target floor was 0.954 bits against a ≤1-bit
binary budget. Needs the 7-class target or a better estimator.

## Reference — Trifeature main table (corr00, 5 seeds, matched provenance)

All rows from `pareto_ssl/results_corr_sweep/_parts/corr00_*_s42..46`.

| method | Shape (R) | Deformation (U1) | Texture (U2) |
|---|---|---|---|
| CLIP | 87.95 ± 13.78 | 18.56 ± 1.86 | 18.07 ± 2.63 |
| GMC | 74.60 ± 1.44 | 25.71 ± 1.04 | 16.73 ± 1.19 |
| CoMM | 72.15 ± 2.23 | 21.00 ± 1.16 | 22.64 ± 2.63 |
| FactorCL (single concat vector) | 91.42 ± 2.45 | 18.13 ± 1.36 | 23.92 ± 2.42 |
| **PRISM** | **99.98 ± 0.05** | **29.16 ± 2.66** | **37.46 ± 3.96** |
| *FactorCL-heads (task oracle, not a baseline)* | *100.00 ± 0.00* | *32.68 ± 3.59* | *38.90 ± 2.43* |

PRISM's cells are the per-seed best over 15 preferences; baselines get no such selection.
`factorcl_heads` picks the matching head per task and is `display_only` — it is an upper
bound, not a competitor, and must be labelled as such if shown.

---

# 3. Not yet run

| axis | what to vary | cost | why a reviewer might ask |
|---|---|---|---|
| A11 M preferences/minibatch | `--prefs_per_batch ∈ {1,3,5,15}` × 5 seeds, MOSEI lc025 | 20 runs × 6.5 h | "your 15-preference step is 15× the compute" |
| A12 annealing mode | `--anneal_mode linear` at M = 15, 5 seeds | 5 runs | isolates scheduler from M |
| A6 640-dim FactorCL | `--proj_dim 64` (±`--factorcl_official`) × 5 seeds + complete `pd40` | 14 runs × ~8 min | "you never gave FactorCL full width" |
| A13 LoRA rank / LR mult | rank ∈ {2,4,8,16}; LoRA LR mult ∈ {1,10} | Trifeature, cheap | dW/W is 0.8–1.2, i.e. not a small perturbation (§S3.3) |
| A14 encoder width | `--enc_dim 128` for FactorCL | 5 runs | the genuine FactorCL bottleneck; breaks width matching, label separately |
| A15 simplex resolution | side ∈ {3, 5, 7} | Trifeature, cheap | "why 15 preferences?" |
| A5 corr sweep completion | corr25 / corr50 at lc 0.5, 5 seeds | 10 runs | the robustness claim rests on n = 1–3 |
| A4 geometry-preserving aug | `nocolor`-style variant for M1 | 5 runs | symmetry with the colour result |
| — CH-SIMS | 40 trained runs have **no probes** | probes only | a fifth dataset, already trained |
| — colour-pair baselines | 4 methods × 5 seeds on M3/M2 | 20 runs × ~13 min | the M3/M2 configuration has no baselines |

---

# 4. Known provenance traps

- Trifeature baselines in older tables came from `results_15shapes_jeanzay` (1 seed, dataset
  instance `trifeatures_15shapes_corr00`) while PRISM came from `tri15_corr00`. **Only use
  `results_corr_sweep/_parts/corr00_*`** for the main table — that is the matched set.
- MultiBench λ curves live under the **checkpoint** dir in `readout_dim/`, not in the
  top-level `probe_validation.json` (which is the legacy `amp` read-out). Reading the wrong
  one previously produced a wrong λ_club provenance claim.
- `factorcl_filmnone_base` and `_pd32` checkpoints saved only 4 heads, so their probes used
  the legacy shared-pair read-out — they are **`[R]`-only**, not the full concat. Do not put
  them in the A7 table.
