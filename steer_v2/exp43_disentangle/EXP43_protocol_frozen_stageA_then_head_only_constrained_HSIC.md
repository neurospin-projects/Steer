# EXP43 protocol: shared/unique disentanglement before steering (Trifeature V2, seed 42 pilot)

**Status.**
- Written 2026-12-22, before any Exp43 training.
- The direction comes from the user (via ChatGPT).
- Code: `steer_v2/exp43_disentangle/`. `verify43.py` passes 27/27 locally.
- Nothing has been launched.
- The criteria in §6 are frozen as of this document.

## 1. Checkpoint reuse: not possible

The Exp29 fixed-centroid model (`exp29_fixed_unifullexcl_C`) matches Stage A in every respect but one: it was trained with **CLUB β = 0.5**. Stage A requires CLUB off.

| | Exp29 fixed C | Exp43 Stage A |
|---|---|---|
| encoders, LoRA (all layers), heads | same | same |
| U1 objective | mined unified (Exp26/27), full mining | same |
| U2 objective | SimCLR | same |
| exclusive routing | yes | yes |
| fixed preference (1/3, 1/3, 1/3) | yes | yes |
| data | 9,600 pairs, 2,400 per epoch, 200 epochs | same |
| **CLUB** | **β 0.5** | **off** |

Stage A is therefore trained anew with the same command plus `--lam-club 0`. Run name: `exp29_fixed_exp43A_C_s42`.

**Prior risk.** The Exp29 fixed-centroid routed model collapsed texture: u2 → texture 10.0 %, which is chance, and h2 → texture 15 %. Exp29 attributed this to the R adapter family suppressing U in a routed fixed model. Whether CLUB contributed is unknown, and Stage A will show it. The gate in §6.1 makes Stage B interpretable only for a unique head that carries its factor.

## 2. Stage A

**Configuration.**
- `train.py --exp exp29 --arm fixed --lam C --routing exclusive --lam-club 0`, with the Exp27 D recipe for everything else.
- The loss is (L_R + L_U1 + L_U2) / 3.
- Routing:
  - L_R goes to both bases, both R-adapter groups, r1 and r2;
  - L_U1 goes to base 1, the U1 adapters and u1;
  - L_U2 goes to base 2, the U2 adapters and u2.

**Budget and checkpoint.** The budget is fixed at 200 epochs (3,600 updates: 18 per epoch, drop_last), the Exp29 recipe. The primary checkpoint is the **final** weights.

**Stability.** Reported, not used for selection. Over the last 20 epochs:
- relative change of validation L_R, L_U1 and L_U2 < 2 %;
- change of validation cross-modal top-1 retrieval < 2 pp.

If this fails, Stage A is reported as not stabilised.

**Monitoring.** `--tb`, a read-only hook. Verified to leave the weights bit-identical. It logs:
- losses (train and validation);
- per-objective gradient norms on their intended groups;
- cos(∇L_R, ∇L_U1) on base 1 and cos(∇L_R, ∇L_U2) on base 2;
- every 200 steps, an inline routing check: applied .grad minus the intended routed sum, plus the norm of the discarded cross-gradients;
- parameter-update norms per family;
- health of every head, dependence and retrieval on the 200 validation pairs, and mining coverage;
- compute.

## 3. Stage B (two matched arms from the Stage A final weights)

**Freezing.**
- Frozen: both encoders (base and every LoRA adapter), r1, r2, every buffer. There is no BatchNorm or dropout in this model.
- Trainable: u1 and u2 only. This is asserted.
- Every 20 steps the following are checked: frozen-parameter change, shared-reference drift on 16 fixed validation images, and any gradient on frozen parameters. The run **aborts** if any is non-zero.

**Objectives.**
- L_U1: the unchanged Exp26/27 unified mined objective (`train.unified_u1`, α 1), using the Stage A mining file.
- L_U2: NT-Xent.

**Dependence.**
- D1 = nHSIC(u1, sg r2) and D2 = nHSIC(u2, sg r1), with Gaussian kernels.
- Estimator: nHSIC = tr(KHLH) / √(tr(KHKH) tr(LHLH)), normalised HSIC (kernel CKA, biased V-statistic). Raw HSIC_b is logged next to it.
- Safeguard: nHSIC cannot be lowered by shrinking the embedding norms, nor by globally flattening or sharpening a kernel. u_k is L2-normalised anyway.
- Kernel statistics are logged: mean and sd of the off-diagonal entries, and the fraction above 0.99 or below 0.01.

**Bandwidths.**
- Median heuristic on 20 calibration training batches (2,560 rows) at the Stage A weights, separately for u1, u2, r1 and r2.
- Fixed for the whole of Stage B.

**Thresholds.**
- ε_k = the 95th percentile of D_k over shuffled-pair controls: r rows permuted within the batch, 5 permutations × 20 batches.
- These are label-free and calibrated on training data.
- At batch size 128 the biased estimator's null is above 0 (about 0.05). ε is the level a batch statistically indistinguishable from independence reaches.

**Lagrangian and multipliers.**
- L_B = L_U1 + β1 (D1 − ε1) + L_U2 + β2 (D2 − ε2).
- β_k starts at 0.
- Projected dual ascent after every optimiser step: β_k ← max(0, β_k + η_β (D_k − ε_k)), with η_β = 0.5 and D_k taken from the step's batch.

**Optimiser and budget.**
- AdamW, lr 3e-4, weight decay 1e-4, cosine over 60 epochs: 1,080 updates, 2,400 pairs per epoch, batch 128.
- Both arms use the same seed, data order, augmentations, mining and update count. Identical batches are verified.

**Control arm.** Identical, except that β is fixed at 0. D_k and ε_k are logged.

**Checkpoints.** 0 %, 10 %, 30 %, 50 % and 100 % (epochs 0, 6, 18, 30, 60).

**Not done** (as directed):
- no contrastive-loss preservation threshold;
- the contrastive loss is not read as an estimator of unique information;
- no labels anywhere in training, calibration, multipliers or hyperparameters.

## 4. Evaluation (factor labels on held-out data only)

**Probes.**
- `evalfast --full`, at the centroid.
- Linear probes (held-out 3,000 and test 200) and the 2-layer MLP probe.
- Representations: h1, h2, r1, r2, u1, u2, crossed with shape (R), deformation (U1) and texture (U2).

**Independent dependence.**
- `mon42`: a fresh InfoNCE critic's held-out AUC for u1·r2, u2·r1, u1·r1 and u2·r2.
- evalfast separation: CKA, cross-predictability R², HSIC against its null.
- Held-out nHSIC with the median bandwidth of the data, plus the shuffled control.

**Trajectory.** Probes at the 0/10/30/50/100 % checkpoints (`eval_snap`).

**Comparisons.**
- Stage B hsic against Stage A (ep000) and against Stage B control at the same update count.
- Stage A against STEER V2.0 and NoCLUB at the centroid, for reference only.

## 5. Questions answered in the report

These are the nine questions of the direction.

## 6. Prespecified criteria (held-out 3,000, linear probe at C, unless stated)

**6.1 Stage A gate (interpretability of Stage B per head).**
- Head k is *informative* if its own unique factor (u1 → deformation, u2 → texture) ≥ 30 % (chance 10 %) and shape ← u_k ≥ 30 %.
- A non-informative head is reported as such, and its Stage B result is not interpreted.

**6.2 Stage B, for each informative head k (hsic arm).**

| code | criterion |
|---|---|
| S1 REMOVES_SHAPE | shape ← u_k is ≥ 10 pp lower than **both** Stage A and Stage B control |
| S2 KEEPS_UNIQUE | own unique factor ← u_k is ≥ (Stage A − 3 pp) **and** ≥ (control − 3 pp) |
| S3 NO_COLLAPSE | not [own unique loss > 3 pp vs control **and** (erank(u_k) < 50 % of control's **or** mean pairwise cos > 0.9 **or** dead fraction > 0.5)]. A lower rank alone is not collapse. |
| S4 INDEPENDENT_DEP | mon42 fresh-critic AUC (u_k · r_other) is lower than control's **and** held-out median-bandwidth nHSIC(u_k, r_other) is below control's by ≥ 20 % of (control − shuffled floor) |
| S5 FROZEN | every frozen-drift check is exactly 0 (hard; the run aborts otherwise) |
| CONSTRAINT_MET | the fraction of steps with D_k ≤ ε_k over the last 10 % of updates is ≥ 0.5 |
| BETA_RUNAWAY | β_k at the end > 2 × β_k at 75 % **and** CONSTRAINT_MET fails |

**Classification.**
- **SUCCESS_k:** S1 ∧ S2 ∧ S3 ∧ S4.
- **NEGATIVE_k:** D_k reduced but S2 or S3 fails.
- **INEFFECTIVE_k:** S1 fails without S2 failing.
- **PARTIAL:** exactly one head is a success; the asymmetry is explained.

**Shared-head selectivity** (Q8, reported):
- deformation ← r1 and texture ← r2, against chance.
- If either is > 20 pp above chance, the shared heads are **not** selective, and complete disentanglement is **not** claimed even if both unique heads succeed.

**Extension.** Seeds 43 and 44 are run only if the pilot is SUCCESS or PARTIAL. Steering, encoder-level disentanglement and real data are out of scope.

## 7. Monitoring (TensorBoard)

**Directories** (Jean Zay, `$SCRATCH/icml_v2/icml_outputs/exp43_disentangle/<DATE>/tb/`):
- `stageA_s42`
- `stageB_control_s42`
- `stageB_hsic_s42`

**Tag groups:**
- `losses/*`, `val/*`, `train_eval/*`;
- `constraints/*`, with the custom chart "HSIC vs ε";
- `grads/*`, `updates/*`, `routing/*`;
- `health_<head>/*`, `health_train_u*/*`;
- `dependence/*`, `dependence_trainkernel/*`, `kernel_*`, `retrieval/*`;
- `mining/*` (label precision appears only under `mining_label_diagnostic_only/*`, never used);
- `opt/*`, `compute/*`.

Every scalar is logged against the optimiser step. Epoch-level validation copies are under `by_epoch/*`, indexed by epoch.

**Diagnostic intervals:**
- Stage A: scalars every 10 steps, routing and update checks every 200 steps, validation every epoch.
- Stage B: scalars every 5 steps, gradients and frozen checks every 20 steps.
