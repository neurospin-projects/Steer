#!/bin/bash
# Exp67 evaluation. MODELS = comma-separated names of eval67.py, one per array index
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
source "$SCRATCH/env_steer/bin/activate" || exit 1; export PYTHONPATH="$W/exp67_libs:$W/exp62_libs" OFFICIAL_CODE="$W/exp62_/official"; cd "$W/steer_v2/exp67_mmimdb" || exit 1
IFS=, read -ra A <<< "$MODELS"; m="${A[$SLURM_ARRAY_TASK_ID]}"; python eval67.py --model "$m" $EXTRA; R=$?; echo "FINISHED eval $m failures=$R $(date)"; exit $R
