#!/bin/bash
# Exp86 part 1: diagnostic on the AV-MNIST checkpoints, one model per array index. MODELS = comma-separated root:model
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --time=00:20:00
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" PYTHONPATH="$W/exp62_libs" OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore AVMNIST="$SCRATCH/data/multibench/avmnist"
IFS=, read -ra A <<< "$MODELS"; IFS=: read -r r m <<< "${A[$SLURM_ARRAY_TASK_ID]}"; cd "$W/steer_v2/exp86_avmnist_fix" && python ${SCRIPT:-diag86.py} --model "$m" --root "$r" --out "$STEER_V2_OUT/exp86/diag" && echo "FINISHED $r $m" || echo "FAILED $r $m"
