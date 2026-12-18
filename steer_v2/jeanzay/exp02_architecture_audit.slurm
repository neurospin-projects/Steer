#!/bin/bash
# STEER V2 exp02: architecture audit, random frozen encoders, k=1 (10 matched draws) + full supervision, 5 seeds.
# One array task per architecture. Each task runs preflight_exp01.sh first (same V1 objects) and aborts on failure.
#SBATCH --job-name=v2_exp02
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
ARCHS=(alexnet smallcnn resnet18 mlp)
ARCH=${ARCHS[$SLURM_ARRAY_TASK_ID]}
export STEER_V1_ROOT="$SCRATCH/pareto_ssl_multibench"
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH/icml_v2"
PF="$STEER_V2_OUT/logs/preflight_${SLURM_ARRAY_JOB_ID}_${ARCH}.txt"
bash steer_v2/jeanzay/preflight_exp01.sh | tee "$PF"
grep -q "PREFLIGHT PASSED" "$PF" || { echo "preflight failed -- experiment NOT run"; exit 1; }
python steer_v2/exp02_architecture_audit/run.py --arch "$ARCH" --data-dir CoMM/data/tri15_corr00 --device cuda
