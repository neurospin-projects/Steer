#!/bin/bash
# Exp96: released probe on the frozen models of MOSI, UR-FUNNY, MUsTARD, one dataset per array index
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; D="$SCRATCH/data/multibench"; export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTHONPATH="$W/exp62_libs" COMM_CODE="$W/exp62_/official/CoMM" INFM_CODE="$W/exp94_official/InfMasking" MB_DATA_CATALOG="$JOBSCRATCH/catalog.json"
echo "{\"humor\":{\"path\":\"$D/humor/humor.pkl\"},\"mosi\":{\"path\":\"$D/mosi/mosi_data.pkl\"},\"sarcasm\":{\"path\":\"$D/sarcasm/sarcasm.pkl\"}}" > "$MB_DATA_CATALOG"; A=(mosi humor sarcasm); cd "$W/steer_v2/exp96_benchmark"; python ../exp94_external_baselines/patch94.py affect96.py --dataset "${A[$SLURM_ARRAY_TASK_ID]}"; r=$?; echo "FINISHED failures=$r"; exit $r
