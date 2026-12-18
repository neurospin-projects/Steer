# EXPERIMENT 34 — Are the STEER objectives genuinely specialised on real data? (protocol, 2026-12-18)

**Datasets:**
- **MOSEI multitask** (primary): tasks sentiment, happy, sad, anger, disgust; label = score > 0 (`mosei_multitask.py`); M1 = vision (facial features, 35-d), M2 = text (GloVe 300-d).
- **AV-MNIST** (secondary): 10-class digit; M1 = image (LeNet), M2 = audio spectrogram (LeNet).
- **Out of scope:** UR-FUNNY and single-label MOSEI are not used.
- **Task labelling:** no task is labelled "shared" or "unique" a priori; Phase C measures it.

**STEER V2.0 unchanged:** architectures, dimensions, heads, LoRA (placement, rank, scale), CLUB (form and λ_club = 0.25), augmentations, learning rates, optimiser, annealing, epochs (MOSEI-mt 200, AV-MNIST 100), splits.

**Implementation changes, infrastructure or controls only:**
- `train_mb_v2.py --fixed-lam a,b,c` (plain / fixedC modes; default = centroid = the Exp31 runs, names unchanged);
- `--ckpt-root` (Exp34 writes to its own tree);
- the exact row-chunked CLUB critic step (Exp33 migration; identical gradients).

Runs on **Jean-Zay** (H100, `env_steer` torch 2.6.0; user decision 2026-12-18), one training per GPU. A TGCC launcher (`steer_v2/tgcc/submit_exp34_tgcc.sh`) exists as a fallback.

## Phase A — existing checkpoints (inventory, all load-checked)

| control | MOSEI multitask | AV-MNIST | reused as |
|---|---|---|---|
| STEER V2 exclusive, 3 seeds (Exp31) | yes | yes | B3 conditional |
| STEER V2 unrestricted, 3 seeds (Exp31) | yes | yes | B3 conditional |
| matched capacity at the centroid (`fixedC`, Exp31) | yes | yes | **B2 centroid** |
| plain encoder at the centroid (`plain`, Exp31) | yes | yes | **B1 centroid** = preference-independent STEER |
| STEER V1 (`ablfull_m5` / `lc025_m5`, 5 seeds; 42–44 used) | yes | yes | reference |
| V1 λ-blind (`ablneither_m5`) | yes | no weights | not used |
| CLIP, CLIP + unimodal SimCLR (`cross_self`), CoMM, GMC, FactorCL (approach 2) | **no** (Jean-Zay only, never copied) | yes, 5 seeds | not used in Exp34 (different probe path); the B1 vertex specialists ARE the CLIP-like (R) and unimodal-SimCLR (U1, U2) controls under our exact objective definitions |
| fixed-vertex specialists | **no** | **no** | **trained here** |

Exp31 checkpoints were trained on Jean-Zay with the unchunked critic step (mathematically identical) and the same code and budgets, so they are comparable.

## Training manifest (missing conditions only): 48 runs

| family | preference | modes | CLUB | seeds | per dataset |
|---|---|---|---|---|---|
| B1 plain specialists | R (1,0,0), U1 (0,1,0), U2 (0,0,1) | `--mode plain --routing none` | 0.25 | 42–44 | 9 |
| B1 pure-objective controls | U1, U2 | same | **0** | 42–44 | 6 |
| B2 matched-capacity specialists | R, U1, U2 | `--mode fixedC --routing exclusive` | 0.25 | 42–44 | 9 |

- **Centroid conditions:** Exp31 `plain` and `fixedC`.
- **Preference schedule:** none. The specialist sees ONE preference in every step (no sampling, no annealing), and is evaluated at that preference.
- **Runtime estimate (V100):** about 1 h per run (Exp31 single-preference runs: 21–25 min on H100), 2 runs per job.
- **Supervised references (Phase C):** 2 datasets × {M1, M2, both} × 3 seeds = 18 short runs.

### What receives gradients at a fixed vertex

The loss is λ_R·L_R + λ_U1·L_U1 + λ_U2·L_U2, with L_Ui = SimCLR(u_i) + λ_club·CLUB(u_i, r_i.detach()).

| specialist | M1 encoder | M2 encoder | r1 head | r2 head | u1 head | u2 head | R adapters (B2) | U adapters (B2) |
|---|---|---|---|---|---|---|---|---|
| R (1,0,0) | yes | yes | yes | yes | **never trained** | **never trained** | yes | coefficient 0 → none |
| U1 (0,1,0) | yes | **never trained (random init)** | used only detached inside CLUB → none | none | yes | none | M1: coefficient 0 → none | M1: yes |
| U2 (0,0,1) | **never trained** | yes | none | detached in CLUB → none | none | yes | M2: coefficient 0 → none | M2: yes |

- **CLUB at the U vertices** pushes u_i away from r_i(h_i), where r_i is an UNTRAINED (randomly initialised) projection of the same encoder output. The pure-objective `lc0` controls remove this.
- **The CLUB critic** is updated at every step regardless (on detached outputs); it reaches no encoder or head parameter outside the λ-weighted terms.
- **Untrained parts are random features.** Their probe scores are reported but must not be read as "the specialist's" representation of that modality.
- **Cross-objective numbers:** in the objective matrix, an objective that depends on a never-trained head (e.g. L_U1 of the R specialist) measures random-head behaviour, so cross-objective comparisons are flagged.

## Phases B–G and section 11 (all on frozen models, no adaptive read-out)

| phase | script | content |
|---|---|---|
| C | `supervised34.py` | same encoder architecture trained end-to-end with labels from M1 / M2 / both (MOSEI-mt: 5 tasks jointly; early stopping on validation); per-task test accuracy, balanced accuracy, CE, I_lb = H(Y) − CE (bits) |
| C, D, F | `diagnostics34.py` | h1, h2, h1+h2, r1, r2, R, u1, u2, fused: linear (C on valid) and MLP probes with I_lb; class-distance ratio; erank; r1↔r2 retrieval; leakage (ridge R², CKA); feature dump for cross-model CKA |
| D | `exp33_real_world_audit/downstream.py` (`--blocks landscape,components,lowlabel`) | full-supervision linear probes per component, train-fit with C on valid; label budgets 1 / 5 / 10 / 25 (+ 50 / 100), matched draws, fixed C = 1 |
| E | `exp33_real_world_audit/encoder_diag.py` | raw unweighted L_R, L_U1, L_U2, CLUB on identical cached validation views (specialists at their own preference; conditional on the dense grid) |
| 11 | `gradients34.py` | layer-wise term gradients, cosines, routing effect, alignment with the centroid and with the B2 specialists |
| G, decision | `analyze34.py` | prespecified criteria and Cases A–E (in the file header, written before any training) |

- **Probe protocol:** identical for every model: fit on train, regularisation on valid, test read once, same labelled indices for every model.
- **MOSEI-mt:** binary tasks, so k per class is well defined. **AV-MNIST:** 10 classes, k per class.
- **Excluded:** regression and multilabel variants are not used.

## Launch (Jean-Zay)

1. **On neurospin:** push the code and the V1 checkpoints.
   ```
   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/push_exp08.sh && bash steer_v2/jeanzay/push_exp33_v1ckpts.sh
   ```
2. **On Jean-Zay:** run the smoke job; its log must end with `SMOKE OK`.
   ```
   cd $SCRATCH/icml_v2 && sbatch --time=02:00:00 --export=ALL,MODE=smoke,EXP34_DATE=20261219 steer_v2/jeanzay/exp34.slurm
   ```
3. **Submit:**
   ```
   cd $SCRATCH/icml_v2 && EXP34_DATE=20261219 bash steer_v2/jeanzay/submit_exp34.sh
   ```
   48 trainings and 18 supervised runs start now. The evaluations wait for all trainings (`afterany`: a missing checkpoint is skipped).
4. **Pull:**
   ```
   bash steer_v2/jeanzay/pull_exp34.sh
   ```
   Results and logs only, no specialist checkpoints.

**Stop condition:** report, then wait for the decision. No V2.1, no new loss, FiLM, adapter, read-out or sweep.
