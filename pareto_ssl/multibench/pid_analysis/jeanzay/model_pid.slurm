#!/bin/bash
#SBATCH --job-name=XX_JOBNAME
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=XX_TIME
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/XX_JOBNAME_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/XX_JOBNAME_%j.err
# Model PID of PRISM across the preference simplex, one checkpoint per job.
set -e
set -x
module purge
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
CODE_ROOT="$JZ_SCRATCH/pareto_ssl_multibench"
source "$JZ_SCRATCH/env_jeanzay/bin/activate"
cd "$CODE_ROOT"
mkdir -p "$(dirname XX_OUT)" "$JZ_SCRATCH/Output/logs"

python pareto_ssl/multibench/pid_analysis/run_model_pid_multibench.py \
    --enc-dir   XX_ENC_DIR \
    --dataset   XX_DATASET \
    --out       XX_OUT \
    --probe-fit XX_PROBE_FIT \
    --max-n     XX_MAX_N \
    --discrim-epochs XX_DISCRIM_EPOCHS \
    --null-perms XX_NULL_PERMS \
    XX_TASK_ARG
