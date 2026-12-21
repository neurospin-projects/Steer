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
S="$SCRATCH/icml_v2/steer_v2"; E42="$S/exp42_factorcl"; O="$STEER_V2_OUT/exp42_factorcl/${EXP42_DATE:?set EXP42_DATE}"
export E42 O
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "$MODE" in
  smoke)
    python "$E42/critic42.py" --run exp27_cond_d9600unifullexcl_s42 --which final --small --out "$O/smoke"
    python "$E42/semgrad42.py" --run exp27_cond_d9600unifullexcl_s42 --which final --small --out "$O/smoke"
    echo "SMOKE OK" ;;
  critic|semgrad|critic_rerun)
    cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$S/jeanzay/exp42_tasks/$MODE.txt"); [ -n "$cmd" ] || { echo "no task $SLURM_ARRAY_TASK_ID"; exit 0; }
    echo "$cmd"; eval "$cmd" ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
