#!/bin/bash
# Exp91: gradients of the covariance overlap on frozen TriFeature checkpoints. No training, no optimiser. Array index = seed, TEST=1: --fast
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 AVMNIST="$SCRATCH/data/multibench/avmnist" COMM_CODE="$W/exp62_/official/CoMM"
cd "$W/steer_v2/exp91_covariance_separation" && python grad91.py --seed "$SLURM_ARRAY_TASK_ID" --models P A1 54E ${TEST:+--fast}; R=$?; echo "FINISHED exp91 $SLURM_ARRAY_TASK_ID failures=$R $(date)"; exit $R
