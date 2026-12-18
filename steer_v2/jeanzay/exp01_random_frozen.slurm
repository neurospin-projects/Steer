#!/bin/bash
# STEER V2 exp01: two random frozen AlexNets, 1-shot probe, 5 seeds x 10 matched draws.
# The job runs preflight_exp01.sh first and aborts if any check fails.
#   V2 code + ALL outputs : $SCRATCH/icml_v2/  (results, checkpoints, logs in icml_outputs/)
#   V1 code + data        : $SCRATCH/pareto_ssl_multibench, read only
#SBATCH --job-name=v2_exp01
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/pareto_ssl_multibench"
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH/icml_v2"
bash steer_v2/jeanzay/preflight_exp01.sh | tee "$STEER_V2_OUT/logs/preflight_$SLURM_JOB_ID.txt"
grep -q "PREFLIGHT PASSED" "$STEER_V2_OUT/logs/preflight_$SLURM_JOB_ID.txt" || { echo "preflight failed -- experiment NOT run"; exit 1; }
python steer_v2/exp01_random_frozen/run.py --data-dir CoMM/data/tri15_corr00 --device cuda
