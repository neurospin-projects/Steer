#!/bin/bash
#SBATCH --job-name=XX_JOBNAME
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=XX_CPUS
#SBATCH --hint=nomultithread
#SBATCH --time=XX_TIME
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/XX_JOBNAME_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/XX_JOBNAME_%j.err
# Model PID of PRISM across the preference simplex, Trifeature.
#
# On h100 because the project holds only GPU allocations (miu@a100/h100/v100, no
# miu@cpu) -- cpu_p1 is refused with "Invalid account or account/partition combination".
# The GPU is idle after a few minutes of AlexNet encoding: the convex solver dominates
# and is largely single-threaded, so cores mainly help the encoder and BLAS. The real
# wall-clock lever is CHUNKS in the launcher, which splits the 15 preferences over jobs.
# 24 cores is the per-GPU share of a 96-core, 4-GPU h100 node.
set -e
set -x
module purge
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
CODE_ROOT="$JZ_SCRATCH/pareto_ssl_multibench"
source "$JZ_SCRATCH/env_jeanzay/bin/activate"
cd "$CODE_ROOT"
mkdir -p "$(dirname XX_OUT)" "$JZ_SCRATCH/Output/logs"

export OMP_NUM_THREADS=XX_CPUS
export MKL_NUM_THREADS=XX_CPUS
export OPENBLAS_NUM_THREADS=XX_CPUS

python pareto_ssl/multibench/pid_analysis/run_model_pid_prism.py \
    --enc-dir       XX_ENC_DIR \
    --data-dir      XX_DATA_DIR \
    --out           XX_OUT \
    --readout       dim \
    --k-shot        XX_K_SHOT \
    --k-shot-repeats XX_K_REPEATS \
    --per-record    XX_PER_RECORD \
    --null-perms    XX_NULL_PERMS \
    --lambdas       XX_LAMBDAS \
    --num-workers   XX_WORKERS \
    XX_PAIR_ARG
