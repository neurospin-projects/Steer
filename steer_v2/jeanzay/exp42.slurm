#!/bin/bash
# STEER V2 Experiment 42 (FactorCL mechanism), Trifeature only. Stages B1 (critic42) and C (semgrad42) on EXISTING checkpoints: no training.
#   MODE=smoke : verify42 + eq42 is local; here: critic42 / semgrad42 --small on one checkpoint; prints "SMOKE OK"
#   MODE=critic | semgrad : array over exp42_tasks/<MODE>.txt
#SBATCH --job-name=v2_exp42
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; E42="$S/exp42_factorcl"; E40="$S/exp40_fast_club"; E08="$S/exp08_steer_preference"; O="$STEER_V2_OUT/exp42_factorcl/${EXP42_DATE:?set EXP42_DATE}"
XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"; CK="$STEER_V2_OUT/checkpoints"
export E42 E40 E08 O XD CK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "$MODE" in
  smoke)
    python "$E42/critic42.py" --run exp27_cond_d9600unifullexcl_s42 --which final --small --out "$O/smoke"
    python "$E42/semgrad42.py" --run exp27_cond_d9600unifullexcl_s42 --which final --small --out "$O/smoke"
    echo "SMOKE OK" ;;
  fcl_smoke)    # STEER-FactorCL-C1: pre-launch checks + 2-epoch dry run + monitoring / evaluation on it; prints "SMOKE OK"
    X="$O/fcl_smoke"; mkdir -p "$X"
    (cd "$E42" && python verify_fcl42.py)
    python "$E08/train.py" --exp exp42 --dry-run --placement all --epochs 2 --cwes --extra-train "$XD" --samples-per-epoch 512 --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified --routing exclusive --arm cond --schedule palora --lam-club 0.5 --fcl-c1 --group-backward --pref-chunk 5 --val-every 5 --variant fclsmoke --seed 42
    python "$E42/mon42.py" --run exp42_cond_fclsmoke_s42 --which final --small --out "$X"
    python "$E40/evalfast.py" --run exp42_cond_fclsmoke_s42 --which final --small --no-extra --out "$X"
    rm -rf "$CK/exp42_cond_fclsmoke_s42"
    echo "SMOKE OK" ;;
  fcl_byrun)
    cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$S/jeanzay/exp42_tasks/fcl_byrun/${TF:?set TF}"); [ -n "$cmd" ] || exit 0
    echo "$cmd"; eval "$cmd" ;;
  critic|semgrad|critic_rerun|fcl_train|fcl_ref)
    cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$S/jeanzay/exp42_tasks/$MODE.txt"); [ -n "$cmd" ] || { echo "no task $SLURM_ARRAY_TASK_ID"; exit 0; }
    echo "$cmd"; eval "$cmd" ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
