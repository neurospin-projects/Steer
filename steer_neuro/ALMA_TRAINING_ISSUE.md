# ALMA training on SC-sylv left — full picture and open issue

Status: **unresolved**. This document collects everything tried so far on the SC-sylv
left region, all pointing at the same problem: ALMA's LoRA adapter trains far less
richly than Champollion's, at every configuration tested, and that gap shows up
directly in downstream task performance.

## 1. Setup

- Region: S.C.-sylv., **left** side. PRISM-neuro: frozen Champollion (sulci) + frozen
  ALMA (diffusion, WholeBrain) encoders, PaLoRA adapters, R/U_champo/U_alma heads
  (64-dim each), CLUB critics, 3 adapter scopes (bottleneck/last_stage/full).
- **Capacity asymmetry is flipped from the right side.** Right side: ALMA is the
  *narrower* encoder (128-d vs Champollion's 256-d). Left side: ALMA is the *wider*
  encoder (512-d vs Champollion's 256-d) — different architecture too
  (`block_depth=3` vs right's 2, `initial_kernel_size=7` vs 9). Confirmed directly
  against the real left checkpoints (2026-09-08).
- 18 checkpoints trained so far: `bottleneck`/`last_stage`/`full` scope ×
  `alpha_alma` ∈ {0.15, 0.25, 0.5, 1.0, 2.0} (not a full cross, see table), plus a
  `rank_ratio_alma=0.3` test and two 20-epoch extensions.

## 2. A real bug that was found and fixed mid-investigation

`dim_readout()` (the function that turns the 3 PID blocks into one reported
embedding for probing) was being called with `total_dim = 3 * proj_dim` (192)
everywhere, when `PAPER_prism_method.tex` (sec:readout) defines the "dim" readout's
width as `D` = **one block's own width** (64), not `3*D`. `3*D` is the definition of
the *different* "None" readout (full-width concatenation, the capacity-control
ablation) — the code had been feeding that width into the "dim" readout's
allocation algorithm.

- **Training itself was never affected** — `dim_readout` is never called in the
  training loss/backward path (confirmed via grep + the paper text: "at training
  time there is no read-out"). No checkpoint needed retraining.
- Fixed in `model.py`, `extract_embeddings.py`, `diagnostics.py`,
  `eval_prism_neuro.py`, `select_lambda.py` (2026-09-08).
- Everything extracted/evaluated *before* the fix (all UKB grids, the first isomap
  probe run) was wrong and was deleted + re-extracted. `cka.csv`'s live-logged
  numbers from *before* the fix are also suspect (same wrong readout, logged
  during training as a diagnostic side-channel, not recomputable without a
  fresh post-hoc pass).
- `rho_breakdown.csv`/`effrank.csv` (this session's own diagnostic scripts) are
  **unaffected** — computed directly from raw LoRA weight matrices, no
  `dim_readout` dependency. Everything erank/rho-based in this document is
  trustworthy regardless of the bug.

## 3. Full hyperparameter sweep — rho, erank, loss, Champollion vs ALMA

### rho (branch magnitude; healthy range ~0.3–1.0, from the right-side benchmark)

| scope | alpha_alma | rho_R champo/alma | rho_U champo/alma |
|---|---|---|---|
| bottleneck | 0.15 | 0.98 / **0.41** | 1.05 / **0.88** |
| bottleneck | 0.25 | 0.88 / 0.55 | 1.09 / 1.04 |
| bottleneck | 0.5 | 0.90 / 0.79 | 1.12 / 1.31 |
| bottleneck | 1.0 | 0.97 / 1.29 | 1.09 / 2.89 |
| bottleneck | 2.0 | 0.97 / 1.80 | 1.11 / 2.41 |
| full | 0.15 | 0.30 / **0.74** | 0.32 / **1.02** |
| full | 0.25 | 0.32 / 0.88 | 0.31 / 1.16 |
| full | 0.5 | 0.31 / 1.02 | 0.30 / 1.55 |
| full | 1.0 | 0.30 / 1.32 | 0.31 / 1.95 |
| full | 2.0 | 0.30 / 1.89 | 0.32 / 2.27 |
| last_stage | 0.15 | 0.42 / **0.59** | 0.49 / **0.88** |
| last_stage | 0.25 | 0.42 / 0.88 | 0.49 / 1.25 |
| last_stage | 0.5 | 0.46 / 1.10 | 0.48 / 1.81 |
| last_stage | 1.0 | 0.40 / 1.38 | 0.47 / 2.21 |
| last_stage | 2.0 | 0.44 / 1.97 | 0.49 / 2.62 |

Champollion's rho is essentially flat regardless of `alpha_alma` (sanity check —
alpha_alma only scales ALMA's branch, as designed). `alpha_alma=0.15` gives ALMA
the healthiest magnitude at every scope.

### erank_U_alma (out of nominal LoRA rank 77) — the richness signal

| scope | alpha_alma | erank_U champo | erank_U alma |
|---|---|---|---|
| bottleneck | 0.15 | 10.9 | **1.00** |
| bottleneck | 0.25 | 11.3 | **1.00** |
| bottleneck | 0.5 | 11.7 | **1.00** |
| bottleneck | 1.0 | 11.0 | **1.00** |
| bottleneck | 2.0 | 11.2 | 1.02 |
| full | 0.15 | 9.8 | **1.00** |
| full | 0.25 | 10.4 | 1.01 |
| full | 0.25, **20 epochs** | 13.3 | **1.25** |
| full | 0.5 | 10.0 | 1.77 |
| full | 1.0 | 10.4 | 1.97 |
| full | 2.0 | 10.2 | 2.21 |
| last_stage | 0.15 | 9.2 | **1.00** |
| last_stage | 0.25 | 10.0 | 1.89 |
| last_stage | 0.25, **20 epochs** | 13.1 | **2.33** |
| last_stage | 0.25, **rank_ratio_alma=0.3** | 10.3 | **1.02** |
| last_stage | 0.5 | 9.8 | 1.82 |
| last_stage | 1.0 | 10.0 | 1.79 |
| last_stage | 2.0 | 10.1 | 2.62 |

**Champollion's erank sits at 9–13 in every single configuration.** ALMA's ranges
1.0–2.6 and is only ever non-degenerate (erank > 1) at `last_stage`/`full` scope —
never at `bottleneck`, regardless of `alpha_alma`.

### Loss drop (ΔL_Uc = champo's uniqueness loss, ΔL_Ua = ALMA's)

| scope | alpha_alma | ΔL_Uc (champo) | ΔL_Ua (alma) |
|---|---|---|---|
| bottleneck | 0.15/0.25/0.5/2.0 | −1.04 to −1.07 | **≈ 0 (flat)** |
| bottleneck | 1.0 | −1.10 | −0.23 |
| full | 0.15–2.0 | −0.97 to −1.35 | −0.97 to −3.16 (grows with alpha_alma) |
| full | 0.25, 20 epochs | −1.06 (further) | **−0.96 cumulative** |
| last_stage | 0.15 | −1.32 | ≈ 0 (flat) |
| last_stage | 0.25–2.0 | −1.22 to −1.35 | −0.83 to −1.45 |
| last_stage | 0.25, 20 epochs | −1.27 | **−1.50 cumulative** |

Same story as erank: Champollion's loss drops reliably everywhere. ALMA's loss is
**flat at bottleneck** (not learning anything), and only drops meaningfully at
`last_stage`/`full`.

## 4. Interventions tried, and outcomes

| lever | tried | outcome |
|---|---|---|
| `alpha_alma` (0.15→2.0) | yes, all 3 scopes | controls **magnitude** cleanly (0.15 healthiest); does **not** fix richness — erank stuck at 1.0 at bottleneck regardless |
| training `scope` | bottleneck/last_stage/full | the only lever with a real **qualitative** effect — erank breaks free from 1.0 only at last_stage/full |
| `rank_ratio_alma` (more capacity) | 0.3 vs baseline 0.15, at last_stage/0.25 | **negative result** — erank_U_alma went back down to 1.02. Refutes "capacity is the bottleneck." |
| more epochs (10→20) | last_stage and full, at alpha_alma=0.25 | **mild positive** — erank 1.89→2.33 (last_stage), 1.01→1.25 (full); loss kept dropping, not obviously plateaued |

## 5. Downstream validation (external tasks: isomap=HCP/sulci, prematurity=ABCD,
   cognition=HCP/diffusion — see `probe_external_tasks.py`)

**Isomap** (8 of 18 checkpoints probed so far, all pre-`full`-scope): pure U_champo
wins outright in **8/8** configs (r=0.65–0.69), pure U_alma is dead last in **8/8**
(r=0.00–0.04). Cleanest, most reproducible result of the whole investigation.

**Prematurity** (same 8 checkpoints): pure U_alma is worst or near-worst in **6/8**
configs (AUC 0.55–0.63); pure R and pure U_champo are never the worst; the actual
best λ-point is usually an R+U_champo *mix*, not pure R as the "redundant task"
hypothesis would naively predict. Read with a grain of salt: this may just reflect
that ALMA's branch wasn't mature enough on these specific (older, pre-full-scope,
10-epoch) checkpoints to carry its share of R — not necessarily evidence against
the redundancy hypothesis itself.

**Cognition**: was blocked (permission on `/home/cm283129/`) until 2026-09-09,
when `MMP_HCP_componentscores.csv`, `MMP_HCP_60_splits.mat`, and
`MMP_HCP_753_subs.txt` all turned up readable under `/neurospin/dico/babdelghani/`
and were copied into `prism_neuro/data/`. Found and fixed a real bug in the
process (`RidgeCV` with a single target column returns a 1-D prediction array,
crashed every fold). Confirmed working end-to-end on one config
(`bottleneck/alpha_alma0.5`, pure U_champo point): r=−0.086 (n=730) — a sanity
check, not a real result yet. **Full run across all 18 checkpoints × 3 tasks not
done yet.**

**Not yet run**: the raw-encoder reference control (`--reference` flag, added
2026-09-09) — comparing Champollion-alone and ALMA-alone frozen embeddings (no
PRISM/LoRA at all) against the trained checkpoints. This directly tests the open
question below.

## 6. The open question this all points at

Four real interventions were tried on ALMA specifically (alpha_alma, scope,
rank_ratio_alma, epochs). One had a real but partial effect (scope), one was a
clean negative result (rank_ratio_alma), one was mildly positive but slow
(epochs), and none reached anywhere near Champollion's richness (best case:
erank 2.33 vs Champollion's 9–13, everywhere).

Two live hypotheses, not yet distinguished:

1. **It's a training/hyperparameter problem** — untried levers: per-encoder
   learning rate and per-encoder weight_decay (both would need code changes,
   `train_prism_neuro.py` currently only exposes shared `--lr`/`--weight_decay`
   across both encoders). Possibly also the loss formulation itself (NT-Xent
   temperature/negative sampling) isn't well-suited to ALMA's narrower feature
   distribution.
2. **It's not fixable by training harder** — for this specific region, ALMA's
   diffusion representation may genuinely not carry much information that's
   separable from what Champollion's sulcal shape already captures. The way to
   test this: does Champollion **alone** do just as well as the combined model on
   every task we can probe? (This is exactly what the `--reference` control run,
   not yet executed, would answer.)

## 7. Immediate next steps (not yet done)

- Run `probe_external_tasks.py --reference --side left --task all` (Champollion-
  alone / ALMA-alone control).
- Run the full `--task all --n_permutations 1000 --n_seeds 60` sweep across all
  18 checkpoints (cognition now unblocked).
- Decide whether to pursue per-encoder LR/weight_decay as a code change, pending
  what the reference control shows.
