#!/bin/bash
# STEER V2 Experiment 36: critic optimisation and annealing consistency (MOSEI multitask, AV-MNIST; Trifeature D as reference).
# One command per array index from steer_v2/jeanzay/exp36_tasks/<MODE>.txt.
#   MODE=smoke      : every Exp36 script at small size + timing of K = 1 vs K = 10 critic steps + the analysis; ends with "SMOKE OK"
#   MODE=schedules | verify                     (single jobs)
#   MODE=critic | anneal                        (diagnostics on existing checkpoints: submit_exp36_diag.sh)
#   MODE=train | critic_new | grad_new | dep_new | ds_new | enc_new    (controlled training: submit_exp36_train.sh, ONLY after approval)
#SBATCH --job-name=v2_exp36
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
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
export MB_DATA_CATALOG="$SCRATCH/icml_v2/mb_catalog_jz_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.json"
bash "$SCRATCH/icml_v2/steer_v2/jeanzay/mb_catalog_jz.sh" > "$MB_DATA_CATALOG"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; TRN="$S/exp31_real_world/train_mb_v2.py"; E33="$S/exp33_real_world_audit"; E35="$S/exp35_club_strength"; E36="$S/exp36_critic_annealing"
O="$STEER_V2_OUT/exp36_critic_annealing/${EXP36_DATE:?set EXP36_DATE}"; CK36="$STEER_V2_OUT/exp36_critic_annealing/checkpoints"
export TRN E33 E35 E36 O CK36
case "$MODE" in
  smoke)
    X="$O/smoke"
    python "$E36/verify36.py" --dataset avmnist
    for K in 1 10; do
      /usr/bin/time -f "TIMING critic-steps $K: %e s" python "$TRN" --dataset avmnist --seed 42 --mode cond --routing exclusive --lam-club 0.25 --critic-steps $K --ckpt-root "$X/ckpt" --tag _smoke_cs$K --epochs 2 --max-batches 20 --snapshot-epochs 1 --epoch-diag --no-resume
    done
    python "$TRN" --dataset mosei_multitask --seed 42 --mode cond --routing exclusive --lam-club 0.25 --anneal-schedule palora --ckpt-root "$X/ckpt" --tag _smoke_pal --epochs 2 --max-batches 4 --epoch-diag --no-resume
    python "$TRN" --dataset avmnist --seed 42 --mode cond --routing exclusive --lam-club 0.25 --anneal-schedule none --ckpt-root "$X/ckpt" --tag _smoke_none --epochs 2 --max-batches 4 --no-resume
    ls "$X/ckpt/avmnist/steerv2_exclusive_pref_lc0.25_smoke_cs1_seed42"/club_v.pth "$X/ckpt/avmnist/steerv2_exclusive_pref_lc0.25_smoke_cs1_seed42/snap_e001"/opt_c.pth
    python "$E36/anneal36.py" --schedules-only --out "$X/schedules"
    python "$E36/critic36.py" --source real --dataset avmnist --model V2_exclusive --seed 42 --out "$X/critic" --small
    python "$E36/critic36.py" --source real --dataset mosei_multitask --model V2_exclusive --seed 42 --out "$X/critic" --small
    python "$E36/critic36.py" --source trifeature --run exp27_cond_d9600unifullexcl_s42 --out "$X/critic" --small
    python "$E36/anneal36.py" --dataset avmnist --model V2_exclusive --frac 1.0 --seed 42 --out "$X/anneal" --n-batches 1
    python "$E36/anneal36.py" --dataset mosei_multitask --model "V2_exclusive_lc0.5@e020" --frac 0.1 --seed 42 --out "$X/anneal" --n-batches 1
    python "$E36/analyze36_diag.py" --root "$X"
    echo "SMOKE OK" ;;
  schedules) python "$E36/anneal36.py" --schedules-only --out "$O/schedules" ;;
  verify) python "$E36/verify36.py" --dataset avmnist; python "$E36/verify36.py" --dataset mosei_multitask ;;
  critic|anneal|train|critic_new|grad_new|dep_new|ds_new|enc_new)
    cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$S/jeanzay/exp36_tasks/$MODE.txt"); [ -n "$cmd" ] || { echo "no task $SLURM_ARRAY_TASK_ID"; exit 0; }
    echo "$cmd"; eval "$cmd" ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
rm -f "$MB_DATA_CATALOG"
