#!/bin/bash
#SBATCH --job-name=pid_mb_repr
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/pid_mb_repr_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/pid_mb_repr_%j.err

set -e
set -x

module purge

JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
CODE_ROOT="$JZ_SCRATCH/pareto_ssl_multibench"
MB_OUT="$CODE_ROOT/pareto_ssl/multibench/results/Output/multibench"

# Final checkpoint to analyse (override via ENC_DIR env var for other models)
ENC_DIR="${ENC_DIR:-$MB_OUT/mosi/approach2/simclr_single_per_batch_filmproj_base_seed42}"
RESULTS_DIR="${RESULTS_DIR:-$JZ_SCRATCH/Output/pid_representations}"
SPLIT="${SPLIT:-test}"

# FAST preset: 5 λ, 1 seed, 25 discrim epochs
if [ "${FAST:-0}" = "1" ]; then
    LAMBDAS="${LAMBDAS:-0.0,0.25,0.5,0.75,1.0}"
    SEEDS="${SEEDS:-42}"
    DISCRIM_EPOCHS="${DISCRIM_EPOCHS:-25}"
else
    LAMBDAS="${LAMBDAS:-}"          # empty → probe default grid 0.0..1.0 step 0.1
    SEEDS="${SEEDS:-42,43}"
    DISCRIM_EPOCHS="${DISCRIM_EPOCHS:-40}"
fi

mkdir -p "$RESULTS_DIR" "$JZ_SCRATCH/Output/logs"

source "$JZ_SCRATCH/env_jeanzay/bin/activate"

cd "$CODE_ROOT"

EXTRA=""
[ -n "$LAMBDAS" ] && EXTRA="--lambdas $LAMBDAS"

python pareto_ssl/multibench/pid_analysis/run_pid_on_multibench_representations.py \
    --enc-dir        "$ENC_DIR" \
    --results-dir    "$RESULTS_DIR" \
    --split          "$SPLIT" \
    --seeds          "$SEEDS" \
    --discrim-epochs "$DISCRIM_EPOCHS" \
    $EXTRA
