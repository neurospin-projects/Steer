#!/bin/bash
#SBATCH --job-name=XX_JOBNAME
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=XX_TIME
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/XX_JOBNAME_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/XX_JOBNAME_%j.err
# One fixed-representation baseline -> one PID point. Runs as a job because the login
# nodes cap memory: flattening MOSEI's padded sequences is ~2000 x 15000 floats plus the
# estimator's discriminators, and three of four dumps were Killed when run interactively.
set -e
set -x
module purge
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
source "$JZ_SCRATCH/env_jeanzay/bin/activate"
cd "$JZ_SCRATCH/pareto_ssl_multibench"
mkdir -p "$(dirname XX_OUT)" "$JZ_SCRATCH/Output/logs"

python pareto_ssl/multibench/pid_analysis/run_model_pid_baseline.py \
    --z        XX_Z \
    --dataset  XX_DATASET \
    --method   XX_METHOD \
    --out      XX_OUT \
    --max-n    XX_MAX_N \
    --discrim-epochs XX_DISCRIM_EPOCHS \
    --null-perms XX_NULL_PERMS
