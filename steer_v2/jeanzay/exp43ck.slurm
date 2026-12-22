#!/bin/bash
# Exp43 follow-up (recover an informative checkpoint): Exp43 evaluation protocol (evalfast centroid probes, linear + MLP,
# held-out + test; mon42 shared-head leakage / fresh critic / erank) on the 57 Exp27 / Exp29 checkpoints that have no evaluation yet.
# One checkpoint per array task (list: steer_v2/exp43_disentangle/ckscan_runs.txt). Evaluation only; no training.
#SBATCH --job-name=v2_exp43ck
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; E40="$S/exp40_fast_club"; E42="$S/exp42_factorcl"
O="$STEER_V2_OUT/exp43_disentangle/ckscan"; mkdir -p "$O/eval" "$O/mon42"
R=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$S/exp43_disentangle/ckscan_runs.txt")
test -n "$R"; test -f "$STEER_V2_OUT/checkpoints/$R/enc_m1.pth" || { echo "MISSING WEIGHTS $R"; exit 3; }
echo "task $SLURM_ARRAY_TASK_ID -> $R"; nvidia-smi --query-gpu=name --format=csv,noheader
[ -f "$O/eval/${R}__final.json" ] || python "$E40/evalfast.py" --run "$R" --which final --out "$O/eval"
[ -f "$O/mon42/mon42_${R}__final.json" ] || python "$E42/mon42.py" --run "$R" --which final --out "$O/mon42"
echo "DONE $R"
