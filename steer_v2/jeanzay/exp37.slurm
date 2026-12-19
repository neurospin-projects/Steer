#!/bin/bash
# STEER V2 Experiment 37: unique-objective redesign -- STEER V2-Residual and STEER V2-Cov (CLUB removed) on Trifeature, MOSEI multitask, AV-MNIST.
# One command per array index from steer_v2/jeanzay/exp37_tasks/<MODE>.txt. Submitted by submit_exp37.sh.
#   MODE=smoke  : routing tests, small residual-target / calibration runs, one short training per new code path on both trainers,
#                 the per-model evaluation on a smoke model, the analysis; ends with "SMOKE OK"
#   MODE=verify : full routing verification (both trainers)
#   MODE=prep | calib | train_trif | train_real | eval_trif | eval_real
#SBATCH --job-name=v2_exp37
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs" V1_CKPT_ROOT="$SCRATCH/icml_v2/v1_ckpts/multibench"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
export MB_DATA_CATALOG="$SCRATCH/icml_v2/mb_catalog_jz_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.json"
bash "$SCRATCH/icml_v2/steer_v2/jeanzay/mb_catalog_jz.sh" > "$MB_DATA_CATALOG"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; TRN="$S/exp31_real_world/train_mb_v2.py"; E08="$S/exp08_steer_preference"; E33="$S/exp33_real_world_audit"
E34="$S/exp34_real_specialists"; E35="$S/exp35_club_strength"; E37="$S/exp37_unique_objectives"
O="$STEER_V2_OUT/exp37_unique_objectives/${EXP37_DATE:?set EXP37_DATE}"; CK37="$STEER_V2_OUT/exp37_unique_objectives/checkpoints"; CK="$STEER_V2_OUT/checkpoints"
XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
TB=(--exp exp37 --placement all --epochs 200 --cwes --extra-train "$XD" --samples-per-epoch 2400 --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified --lam-club 0 --routing exclusive)
export TRN E08 E33 E34 E35 E37 O CK37 CK S
gate() {   # residual / shuffled-residual arms run only if the prespecified residual-target gate of prep37 passed
  python -c "import json,sys; g=json.load(open('$O/prep/gate_$1.json')); print('gate $1:', g); sys.exit(0 if g['residual_arms_train'] else 3)" \
    || { echo "GATE FAILED for $1: residual arm not trained (documented halt)"; exit 0; }
}
case "$MODE" in
  smoke)
    X="$O/smoke"; mkdir -p "$X"
    python "$E37/verify37.py" --part real --dataset avmnist
    python "$E37/verify37.py" --part trifeature
    for ds in avmnist mosei_multitask trifeature; do python "$E37/prep37.py" --dataset $ds --out "$X/prep" --small; done
    python "$E37/calib37.py" --dataset avmnist --seeds 42 --n-batches 1 --out "$X/calib"
    python "$E37/calib37.py" --dataset trifeature --seeds 42 --n-batches 1 --out "$X/calib"
    python - <<PY
import numpy as np, json
r = np.random.default_rng(0); u = lambda n, d: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(r.normal(size=(n, d))).astype(np.float32)
np.savez("$X/dummy_avmnist.npz", train_v=u(55000, 64), train_t=u(55000, 64), valid_v=u(5000, 64), valid_t=u(5000, 64))
np.savez("$X/dummy_trif.npz", train_v=u(9600, 256), train_t=u(9600, 256), valid_v=u(200, 256), valid_t=u(200, 256))
PY
    mkdir -p "$X/prep_dummy"; cp "$X/dummy_trif.npz" "$X/prep_dummy/targets_trifeature_true.npz"
    R34="$STEER_V2_OUT/exp34_specialists/checkpoints/avmnist/steerv2_fixedC_fl1-0-0_lc0.25_seed42"
    python "$TRN" --dataset avmnist --seed 42 --mode cond --routing exclusive --lam-club 0 --ckpt-root "$X/ckpt" --epochs 1 --max-batches 5 --no-resume --u-objective residual --res-targets "$X/dummy_avmnist.npz" --tag _res
    python "$TRN" --dataset avmnist --seed 42 --mode cond --routing exclusive --lam-club 0 --ckpt-root "$X/ckpt" --epochs 1 --max-batches 5 --no-resume --cov-gamma-from "$X/calib/calib_avmnist.json" --cov-level moderate --cov-mode sym --tag _covsym
    python "$TRN" --dataset avmnist --seed 42 --mode fixedC --fixed-lam 0,1,0 --routing exclusive --lam-club 0 --ckpt-root "$X/ckpt" --epochs 1 --max-batches 5 --no-resume --cov-gamma-from "$X/calib/calib_avmnist.json" --cov-level moderate --cov-ref "$R34" --tag _covrefmoderate
    python "$TRN" --dataset mosei_multitask --seed 42 --mode cond --routing exclusive --lam-club 0 --ckpt-root "$X/ckpt" --epochs 1 --max-batches 5 --no-resume --cov-gamma 0.5 --tag _cov
    TBS=(--exp exp37 --dry-run --placement all --epochs 1 --cwes --extra-train "$XD" --samples-per-epoch 256 --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified --lam-club 0 --routing exclusive --seed 42)
    python "$E08/train.py" "${TBS[@]}" --arm cond --schedule palora --variant smoke_res --u-objective residual --res-targets "$X/dummy_trif.npz"
    python "$E08/train.py" "${TBS[@]}" --arm fixed --lam U1 --variant smoke_covref --cov-gamma-from "$X/calib/calib_trifeature.json" --cov-level moderate --cov-ref "$CK/exp29_fixed_unifullexcl_R_s42"
    python "$S/exp28_steer_v2_reference/simplex_diagnostics.py" --ckpt "$CK/exp37_cond_smoke_res_s42" --which cwes --n-jobs 14 --only "(0.333,0.333,0.333)" "(0.000,1.000,0.000)" --n-train 300 --out "$X/simplex"
    python "$E35/synth35.py" --run exp37_cond_smoke_res_s42 --no-grad --small --out "$X/dep"
    python "$E37/eval37.py" --dataset trifeature --run exp37_cond_smoke_res_s42 --targets "$X/prep_dummy" --out "$X/eval"
    python "$E37/eval37.py" --dataset trifeature --run exp27_cond_d9600unifullexcl_s42 --targets "$X/prep_dummy" --out "$X/eval"
    python "$E37/eval37.py" --dataset avmnist --model V2_exclusive_lc0 --seed 42 --targets "$X/prep" --out "$X/eval" --val-batches 2
    python "$E37/eval37.py" --dataset avmnist --model B2_matched_U1 --seed 42 --targets "$X/prep" --out "$X/eval" --val-batches 2
    python "$E37/analyze37.py" --root "$X"
    rm -rf "$CK"/exp37_cond_smoke_res_s42 "$CK"/exp37_fixed_smoke_covref_U1_s42
    echo "SMOKE OK" ;;
  verify) python "$E37/verify37.py" --part real --dataset avmnist; python "$E37/verify37.py" --part real --dataset mosei_multitask; python "$E37/verify37.py" --part trifeature ;;
  prep|calib|train_trif|train_real|eval_trif|eval_real)
    cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$S/jeanzay/exp37_tasks/$MODE.txt"); [ -n "$cmd" ] || { echo "no task $SLURM_ARRAY_TASK_ID"; exit 0; }
    echo "$cmd"; set +e; eval "$cmd"; rc=$?; set -e; [ "$MODE" = eval_trif ] || [ "$MODE" = eval_real ] || exit $rc ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
rm -f "$MB_DATA_CATALOG"
