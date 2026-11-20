#!/bin/bash
#SBATCH --job-name=XX_JOBNAME
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=XX_TIME
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/XX_JOBNAME_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/XX_JOBNAME_%j.err
# PID of one fixed-representation baseline on Trifeature: one point per task, to sit
# against PRISM's 15 preference points measured the same way.
set -e
set -x
module purge
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
source "$JZ_SCRATCH/env_jeanzay/bin/activate"
cd "$JZ_SCRATCH/pareto_ssl_multibench"
mkdir -p "$(dirname XX_OUT)" "$JZ_SCRATCH/Output/logs"
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24

python pareto_ssl/multibench/pid_analysis/run_model_pid_trifeature_baseline.py \
    --enc-dir  XX_ENC_DIR \
    --method   XX_METHOD \
    --data-dir XX_DATA_DIR \
    --out      XX_OUT \
    --k-shot   XX_K_SHOT \
    --k-shot-repeats XX_K_REPEATS \
    --per-record XX_PER_RECORD \
    --null-perms XX_NULL_PERMS \
    --num-workers 8 \
    --skip-validate
