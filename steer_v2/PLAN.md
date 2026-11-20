# STEER V2 — experimental plan

Status: **proposed, nothing launched.** Written after inspecting the repository;
every file and line reference below was read, not recalled.

---

## 0. What the inspection found, before proposing anything

Four facts change what the experiments should be. Three are documented in the V1
code itself and have not been acted on.

### 0.1 The three loss terms act on three DIFFERENT heads

`benchmark.py:1430-1441`:

    L_R  = infonce_cross(zr1, zr2)                                  # R heads
    L_U1 = nt_xent(zu1, zu1b) + lam_club * clamp(CLUB(zu1, zr1.detach()))
    L_U2 = nt_xent(zu2, zu2b) + lam_club * clamp(CLUB(zu2, zr2.detach()))
    loss = w_R*L_R + w_U1*L_U1 + w_U2*L_U2

At a vertex, two of the three heads receive **zero gradient** and stay at their
initialisation. This is exactly the confound named in the brief, and it dictates
Experiment 2's design (section 3): a naive fixed-λ run at (1,0,0) would be
evaluated on a representation two thirds of which is random.

### 0.2 L_U is nested inside L_R by construction, and the code says so

`benchmark.py:1259-1263`: *"every arm above uses L_U = NT-Xent on one modality,
which asks only for augmentation-invariance and contains no term referencing the
other modality. So L_R captures SHARED and L_U captures SHARED + UNIQUE --
nested, not competing."* The CLUB penalty was added to fix this. Whether it does
is testable and has not been isolated.

### 0.3 U1 is a deformation of R, so R/U1 separation has a ceiling

`datasets.py:33-38`: *"U1 is a DEFORMATION OF THE SHAPE, so it is entangled with
R by construction, and shape leaks into the M1-unique head (1.448 bits at that
vertex vs 0.942 for texture)."* An M3/M2 pair (colour as unique1) exists and is
separable from shape. The published results use M1/M2 exclusively.

### 0.4 The SimCLR augmentation may delete the factor it is then probed for

`datasets.py:92-98`: *"L_self is NT-Xent between two augmented views, so the
unique head is trained to be INVARIANT to whatever the augmentation changes.
ColorJitter(0.4) at p=0.8 plus RandomGrayscale(p=0.2) removes colour, so an M3
(colour-unique) head is explicitly optimised to discard the very factor it is
later probed for -- measured: U1 0.782 bits with this pipeline, and the shape
leak at the U1 vertex grows to 2.333."* A `_AUG_NOCOLOR` variant and an
`--augment M3:nocolor` flag exist. Whether **texture** (U2, the reported pair's
unique-2) survives ColorJitter + Grayscale has not been measured.

**Consequence for the plan.** 0.3 and 0.4 are candidate explanations for the
measured failure of λ_U1 and λ_U2 that are *independent of the conditioning
architecture and of the objective*, and both are far cheaper to test than either.
They go first, in Phase 0, because a positive finding there would make Phase 2's
result uninterpretable if run blind.

### 0.5 The reported configuration, pinned

From `ablations/reported_config.py` (itself read out of the checkpoints) and
`trifeature/jeanzay/run_trifeature_corr.slurm:134`:

    data/tri15_corr00, pair M1,M2, augment default (simclr both modalities)
    epochs 100  lr 3e-4  batch 128  latent_dim 512  proj_dim 256  probe_shots 1
    lam_club 0.5  simplex_side 5  prefs_per_batch 0 (= all 15 per step)
    preference_schedule annealed  anneal_mode power  lora_alpha 8  lora_rank 4
    lora_lr_mult 10  seeds 42-46

Measured cost: **27.8 min / 100 epochs** (16.8 s/epoch) on the Jean-Zay GPU that
trained seed 42. A local idle **H100 96 GB** is available, and a fixed-λ run runs
1 preference per step instead of 15.

---

## 1. Phase 0 — protocol audit (no training, local, read-only)

Output: `Output_local/steer_v2/phase0_<date>_audit/`

### 0-A. Matched-protocol matrix

For each of the eight arms, record from code and checkpoints: encoder class and
parameter count, inference mode, augmentation, normalisation, representation
dimension at probe time, probe-fit split, label budget, and selection rule.
Reuses `ablations/pipeline_audit.py` and `pipeline_diff.py`.

Known asymmetries to confirm and quantify, not assume:
- `gmc` and `comm` use **CoMM's MMFusion joint encoder** (`pareto_config.yaml`
  `inference_mode: mmfusion_joint`), while `simclr_both`, `clip` and STEER use
  `AlexNetEncoder` with `unimodal_split`. Capacity and inference are not matched.
- STEER is read out at a λ-dependent allocation; the baselines are not.
- STEER's published Trifeature number is a **best-over-15-λ** test selection; the
  baselines get one operating point.

### 0-B. Augmentation-invariance audit  ← the cheap decisive one

For each factor (R, U1, U2) and each modality, measure the information available
**before and after** the training augmentation, with no SSL training involved:
linear probe on a frozen random AlexNet encoder's features, clean `_EVAL` views
versus `_AUG` views, reported as H(Y) - CE in bits over matched draws.

Decision: if `_AUG` removes most of U2, then L_U2 asks for invariance to the
factor it is probed for, and no conditioning architecture or objective can steer
it on this pipeline. The fix is the augmentation, and every downstream experiment
must be run on the repaired pipeline.

### 0-C. Label-level factor entanglement

I(R; U1) and I(R; U2) from the metadata labels of `tri15_corr00` (2800 records),
plus the pixel-level counterpart from 0-B. Establishes the ceiling on R/U1
separation independently of any model, and quantifies 0.3.

### 0-D. One selection rule for everybody

Recompute the published Trifeature table with a single rule applied to all arms:
preference chosen on validation only, no best-over-λ for STEER. Reuses
`ablations/reported_landscape_stats.py`. Expected to account for a large part of
"why simple baselines perform so well"; the 1-shot inflation was already measured
at Deformation 14.66 -> 18.41 and Texture 25.52 -> 28.83 going from vertex to
best-of-15.

**Phase 0 is read-only and runs locally. I can start it immediately on request.**

---

## 2. Phase 1 — Experiment 1, why the simple baselines are strong

One encoder class (`AlexNetEncoder`, latent 512), one proj dim (256), one
augmentation, one probe, one selection rule, 5 seeds (42-46).

| # | arm | status |
|---|---|---|
| 1 | Random frozen encoder | **new** — untrained `AlexNetEncoder`, probe only, no training |
| 2 | SimCLR per modality | exists: `simclr_both` |
| 3 | CLIP | exists: `clip` |
| 4 | CLIP + SimCLR | **new arm**, loss already written: `losses.cross_self_loss` |
| 5 | CLIP + SimCLR + CLUB | **new** — arm 4 plus `clamp(CLUB(z_u, z_r.detach()))` |
| 6 | FactorCL | exists: `factorcl` / `factorcl_heads` + `ablations/factorcl_exact_protocol.py` |
| 7 | CoMM | exists: `comm`, **plus** a capacity-matched variant (CoMM loss on `AlexNetEncoder`) because stock `comm` uses MMFusion |
| 8 | STEER | exists; re-probed under the single rule from 0-D |

Arms 4, 5 and 7b are the ablation ladder that answers the question directly:
CLIP alone -> +SimCLR -> +CLUB -> STEER. If arm 5 matches STEER at a fixed
read-out, the preference machinery contributes nothing on top of its own loss
components, and that is the headline of Experiment 1.

Probing: 1-shot with 20 independent matched draws plus the paper's rng-42 draw,
and full supervision as the saturation reference, at a **fixed** representation
dimension for every arm (concat, no λ allocation).

Cost: 4 new arms x 5 seeds = 20 runs, single-objective, no preference loop.

---

## 3. Phase 2 — Experiment 2, objective isolated from conditional parameterization

No LoRA. No adaptive read-out. One independently trained model per fixed
preference λ in {(1,0,0), (0,1,0), (0,0,1), (1/3,1/3,1/3)}, 5 seeds.

### Why this is not already answered by the collapse proof

`PROOF_loss_weighting_collapses.md` and `benchmark.py:1308-1315` show that a
λ-blind encoder with plain heads and λ **swept inside a run** is identical to
training at the mean preference, because the gradient averages over the grid.
Fixed-λ independent models never average, so the proof does not apply and the
experiment is well posed. This needs saying in the paper, since it is the first
objection a reviewer will raise.

### Two designs, because of finding 0.1

**Design A — single shared representation (the headline).** One head per
modality, dimension D = 256 fixed and identical at every λ:

    L = λ_R · infonce_cross(z1, z2)
      + λ_U1 · nt_xent(z1a, z1b)
      + λ_U2 · nt_xent(z2a, z2b)

Every λ trains the *same* D-dimensional representation; no head can be
untrained; no post-processing. This is the direct test of "can this objective
steer one fixed representation".

Note: CLUB cannot be carried over unchanged — with z_u = z_r = z,
`CLUB(z, z.detach())` penalises z's dependence on itself, which is maximal and
constant. Design A therefore drops it, which is a real difference from V1 and is
why Design B exists.

**Design B — faithful objective, untrained-head confound removed (the control).**
Keep the four heads and the CLUB term exactly as V1 has them, but train at
λ' = (1 - 3ε)·λ + ε/3·(1,1,1) with ε = 0.05, so no head ever receives zero
gradient, and evaluate the fixed 768-d concat at every λ. Vertices are then not
pure, which is the price of keeping CLUB; ε is reported and a second value
(ε = 0.02) is run at one seed as a sensitivity check.

A answers the paper's claim. B isolates whether the multi-head + CLUB structure
is what carries any trade-off that appears.

### Measurements, per run — all existing code, nothing re-implemented

| quantity | source |
|---|---|
| complete 3x3 semantic correlation matrix | `ablations/encoder_information_analyze.py` |
| classifier MI lower bounds, H(Y) - CE in bits | `ablations/encoder_information_probe.py` |
| representation geometry: CKA, effective rank, PCA spectrum | `trifeature/cka_lambda.py`, `benchmark.py:_lin_cka_t`, `_eff_rank_t` |
| prediction-level BROJA PID | `multibench/pid_analysis/run_model_pid_steer.py` + `pid_cvx.py` |
| 1-shot probe, multiple matched draws | `benchmark.py:_probe`, `_kshot_subsample` |

Reported for every quantity: mean ± sd over the 5 seeds, the **range in bits**
next to every correlation, and undefined correlations marked `undef` rather than
0 (constant components, invariant controls).

### Decision rule, fixed in advance

- **Trade-offs emerge** — each factor maximised at its own λ vertex, positive
  diagonal with sd < |mean|, and ranges large against the 1-shot noise floor:
  the objective is sound and the **conditional parameterization** is the problem.
  V2 then designs a new conditioning mechanism.
- **Trade-offs do not emerge**: redesign the **objective** first. The concrete
  candidate, from finding 0.2, is that L_U must reference the other modality to
  compete with L_R rather than nest inside it — FactorCL's `_cond_nce` is the
  obvious starting point, and it is already implemented in `losses.py`.

Either way the result is reportable: it separates the objective from the
parameterization, which the V1 ablations never did.

### Cost

Design A: 4 λ x 5 seeds = 20 runs. Design B: 20 runs + 4 sensitivity runs.
One preference per step instead of 15; an H100 is available locally.
Wall-clock to be measured on one pilot run before the full grid is launched.

---

## 4. Order of execution, and what is asked of whom

1. **Phase 0** (read-only, local, no training) — I run it and report. 0-B and 0-D
   can each individually change the framing of the paper.
2. **One pilot run** of Design A at (1/3,1/3,1/3), seed 42, to measure wall-clock
   and confirm the training code is correct before committing to a grid.
3. **Phase 1 and Phase 2 grids** — training commands handed off for launch, not
   launched by me.

No model is retrained in Phase 0. No existing checkpoint, result or V1 source
file is modified at any point.
