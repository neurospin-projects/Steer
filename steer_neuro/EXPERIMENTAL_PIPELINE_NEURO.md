# PRISM-neuro: experimental pipeline (Champollion x ALMA, S.C.-sylv. left)

Status as of 2026-09-24. Everything below was checked against code, `args.json` files or probe CSVs
during the project; items marked **[unverified]** were not re-checked.

## 1. Goal

Apply PRISM (preference-conditioned multimodal SSL with a redundant block R and two unique blocks
U_champo, U_alma) on top of two **frozen** pretrained 3D-CNN encoders, and test whether a
task-dependent operating point on the preference simplex beats fixed-representation baselines on three
downstream neuroimaging tasks.

## 2. Frozen encoders

| | Champollion (sulcal shape) | ALMA (diffusion tractography) |
|---|---|---|
| Region / side | S.C.-sylv., left | S.C.-sylv., left, WholeBrain |
| Input shape | (1, 38, 36, 49) | (1, 80, 72, 104) |
| Embedding width | 256 | 512 |
| Checkpoint | `Champollion_V1_after_ablation_latent_256/SC-sylv_left/name09-39-51_74/logs/best_model_weights.pt` | `Output_train_ALMA_V0/S.C.-sylv._left_ConvNet_WholeBrain_full/ConvNet_final.ckpt` |
| Original pretraining | SimCLR, 81 epochs, 42,434 UKB subjects (from its own `.hydra`/log) | n/a |

Note the left-side asymmetry: ALMA is the *wider* encoder (512 vs 256), the opposite of the right side.
Side and cohort are selected by env vars read at import time: `PRISM_NEURO_SIDE=left`,
`PRISM_NEURO_COHORT={ukb,hcp,abcd}`.

## 3. Training data

- Training cohort: UK Biobank, **36,937 paired subjects** (Champollion crops intersect ALMA crops;
  Champollion alone has 42,433). Subject list cached in `data/paired_subjects_cache/{cohort}_{side}.txt`
  (computed once, then reused; delete by hand if the crop directory changes).
- 16 subjects held out as a fixed CKA probe batch (`--probe_limit`), the rest train.
- Two augmented views per subject per modality for training; inference is deterministic (MinMax only).

## 4. PRISM model

- **Preference** lambda = (lambda_R, lambda_Uc, lambda_Ua) on a 15-point simplex grid (spacing 1/4).
  Champollion's encoder sees (lambda_R, lambda_Uc); ALMA's sees (lambda_R, lambda_Ua).
- **Adapters:** PaLoRA dual-branch (R/U) LoRA on both encoders, scope `last_stage` (last conv stage + final
  Linear), `rank_ratio=0.15`, `alpha_champo=4`, `alpha_alma=0.25`. Base weights frozen.
- **Heads:** `r_champo, r_alma, u_champo, u_alma`, each MLP [encoder_dim, head_hidden=128, proj_dim=64].
- **Losses (per preference):**
  - `L_R = InfoNCE(r_champo(h_c^a), r_alma(h_a^a))`
  - `L_U = NT-Xent(u(view a), u(view b)) + beta_club * clamp(CLUB(u, stopgrad(r)), min=0)` per encoder
  - two CLUB critics fit with their own optimizer on detached activations.
- **Per step:** sample **M** preferences from the 15-point grid (M=4 default; `--num_prefs`), average the loss.
  Preferences are annealed from the centroid to the nominal grid over training (`tau`).
  Note: M has been 4 in every run unless stated; earlier docs saying "15 per batch" were wrong.
- **Optimization:** AdamW, lr 1e-3, critic lr 1e-3, weight decay 0.01, batch 16, `drop_last`, no LR schedule,
  no gradient clipping. `beta_club=1.0` (best of 0.1/0.5/1.0 at ep10). 20 epochs (10 also run).
- **Readout ("dim"):** one `proj_dim`-wide vector per preference. The `proj_dim` coordinates are split across
  blocks in proportion to lambda by largest remainder (bug fixed 2026-09-08: it had been 3*proj_dim).
  Optional `dim_pca` variant keeps top-PCA components for mixed points (pure vertices are identical).
- **Embedding extraction:** `extract_embeddings.py --grid` gives all 15 preferences per checkpoint and cohort.

## 5. Downstream tasks

All probes are linear, fit on frozen embeddings, on cohorts **different from the training cohort**.

| Task | Cohort / n | Target | Protocol | Metric |
|---|---|---|---|---|
| Prematurity | ABCD, n=4,236 (33 positives), class "28-32" vs ">=37" | binary | OLS-residualize age/sex/site/income per fold; 5-fold CV; StandardScaler + LogisticRegression (balanced), C tuned over 1e-3..1e3; label-permutation test | out-of-fold AUC, permutation p |
| Cognition | HCP, n=730, canonical 753-subject MMP-HCP population | `varimax_cog` | age/sex removed from target; RidgeCV (GCV, alphas logspace(-3,3,23)); official 60 seeds x 10-fold splits | mean Pearson r over folds then seeds; opt-in permutation p |
| Isomap | HCP, n=651 (union of the official split files) | 6 `Isomap_central_left_dim*` | repeated 10-fold CV x n_seeds, RidgeCV (GCV) | mean Pearson r over the 6 dims |

**Full rigor** = 1000 permutations (prematurity), 60 seeds (cognition, isomap), 200-1000 permutations for
the cognition test. Reduced rigor (200 permutations, 10 seeds) was used in early sweeps.
Isomap protocol changed on 2026-09-10 (fixed split -> repeated K-fold CV, the old "test" file contained the
"train" file); **isomap numbers from before that date are not comparable**.

## 6. Preference selection and reporting

- **Consensus preference** per task, `simplex.consensus_lambda`: epsilon = mean over grid points of the
  across-seed std; a seed accepts a preference if its regret <= epsilon; pick max acceptance, break ties by
  worst rank then mean rank across seeds.
- **Reported number:** mean +/- std (population std, ddof=0) across seeds of the score **at the consensus
  preference**. Naive per-seed argmax was abandoned: it is winner's-curse inflated (about 0.02-0.03 AUC
  on prematurity).
- **Limitation:** the consensus preference is chosen on the same cross-validated scores that are then reported
  (no separate held-out split). `select_lambda_val_test.py` implements a val/test version (val picks the
  preference, test scored once). It works for cognition and isomap but **cannot work for prematurity** (a 10%
  test split leaves 3 positives, below the classifier's minimum). On isomap the single held-out split gave
  0.591 vs about 0.71 cross-validated, so cross-validated isomap numbers are optimistic.

## 7. Baselines (same encoders, same adapters, different objective)

GMC, CoMM, CLIP, FactorCL (`model_baselines.py`, `train_baselines_neuro.py`). Design goals:
- same frozen encoders and the same `LoRAConditionedEncoder` (scope `last_stage`, `rank_ratio=0.15`, same
  alphas), called with a fixed neutral 0.5/0.5 blend since baselines have no preference axis;
- readout width matched to PRISM's 64: GMC/CoMM 64-d joint encoder, CLIP 2x32; FactorCL uses its native
  10 heads x 7 = 70-d (no PCA, no extra fusion loss);
- same data, 20 epochs, batch 16, lr 1e-3; probed with `probe_baselines.py` using the same task functions.

**Known asymmetries between PRISM and the baselines** (not yet controlled):
- weight decay: PRISM 0.01, baselines 0.0;
- gradient clipping: baselines clip at 1.0, PRISM does not;
- PRISM averages the loss over M preferences per step, baselines do one loss per step;
- FactorCL has 10 heads and two extra critics; its loss log showed most terms near zero (possible partial
  collapse), so its numbers may under-represent the method **[unverified]**.

## 8. Seeds and runs

| Set | Seeds | Rigor |
|---|---|---|
| PRISM ep20, M=4 | 42-46 (47-51 launched) | full |
| PRISM ep10, M=4 | 42-46 | full |
| PRISM M=3, 5, 15 (ep20) | 42-46 | full |
| PRISM cosine LR, batch 64, rank_ratio_alma 0.3, proj_dim 128, dim_pca | 42-44 | reduced |
| PRISM proj_dim 256, lr_champo 2e-3 | 42-44 trained, **not yet probed** | - |
| Baselines gmc/comm/clip/factorcl | 42-46 (47-51 launched); factorcl probe incomplete | full |

Raw frozen-encoder references (`extract_reference_embeddings.py`): Champollion prematurity 0.731, cognition
-0.024, isomap 0.753; ALMA 0.582 / 0.148 / 0.264. The ALMA cognition reference collapses to -0.12 on the
held-out split, so it is not a reliable target.

## 9. Results snapshot (5-seed means, ep20, full rigor)

| Method | Prematurity (AUC) | Cognition (r) | Isomap (r) |
|---|---|---|---|
| PRISM (M=4), consensus preference | 0.679 +/- 0.050 @ (.5,.25,.25) | 0.093 +/- 0.015 @ (0,0,1), p=0.001 | 0.710 +/- 0.003 @ (0,1,0) |
| GMC | 0.698 +/- 0.030 | 0.054 +/- 0.005 | 0.719 +/- 0.004 |
| CoMM | 0.686 +/- 0.013 | 0.057 +/- 0.003 | 0.713 +/- 0.006 |
| CLIP | 0.614 +/- 0.012 | 0.034 +/- 0.003 | 0.445 +/- 0.020 |
| FactorCL (partial seeds) | about 0.66 | about -0.01 | about 0.68 |

Reading: PRISM clearly wins cognition; it is tied with GMC/CoMM on prematurity and isomap within seed noise
(GMC leads both by a small margin). M=3/4/5 are equivalent; M=15 is not better and costs about 3.75x per step.
Prematurity's preference is weakly determined (it changes across variants and epoch counts); cognition always
picks (0,0,1) and isomap (0,1,0).

## 10. Compute and file layout

- Jean Zay H100, `launch_jeanzay.slurm` (PRISM) and `launch_baselines_jeanzay.slurm` (baselines): 1 GPU, 24 CPUs,
  20 h walltime. Positional arguments cover scope, weight decay, grid spacing, rank ratios, beta_club, alpha_alma,
  epochs, proj_dim, head_hidden, lr schedule, batch size, seed, per-encoder LR, M. `SAVE_DIR_OVERRIDE` sends
  outputs to `prism_debug/<name>`. A last_stage/ep20 M=4 run takes about 3.5 h.
- Code goes up with `jeanzay/sync_to_jeanzay.sh`, results come back with `jeanzay/pull_outputs.sh` (SSH alias
  `jeanzay`). Always sync before launching: jobs launched on stale code silently fell back to old defaults once.
- Probing (local): `probe_external_tasks.py` (PRISM grid), `probe_baselines.py`, `select_lambda_val_test.py`.
  Results land in `results/external_probe_*.csv`. Local environment on this host: `general_env`; on `carafon`:
  `carafon_general_env`.

## 11. Lessons learned (pitfalls that changed results)

1. Single-seed comparisons are unreliable: seed-to-seed std is 0.015-0.05 on cognition/prematurity, larger than
   most tuning effects. Always compare at >=5 seeds.
2. Cross-validated scores can be optimistic (isomap, ALMA cognition reference); prefer held-out evaluation where
   the class balance allows it.
3. Training diagnostics (CKA, CLUB value, gradient norms, rho) did **not** predict downstream cognition
   (max |r| = 0.42 over 13 configs).
4. Only head width (proj_dim 128) moved a task (isomap, about +0.014); cosine LR, batch 64 and
   rank_ratio_alma gave no gain.
