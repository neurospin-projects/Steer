#!/bin/bash
#SBATCH --job-name=pid_repr
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/pid_repr_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/pid_repr_%j.err

set -e
set -x

module purge

JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
CODE_ROOT="$JZ_SCRATCH/pareto_ssl_multibench"

# ── Overridable via env vars (set by launch_pid_representations.sh) ──
METHOD="${METHOD:-simclr_lora_curve}"
SPLIT="${SPLIT:-test}"
# ENC_DIR: which trained checkpoint to analyse (defaults to the 15-shapes _parts folder)
ENC_DIR="${ENC_DIR:-$CODE_ROOT/pareto_ssl/results_15shapes_jeanzay/_parts/${METHOD}/${METHOD}}"
# DATA_DIR: which dataset the representations are extracted on
DATA_DIR="${DATA_DIR:-$CODE_ROOT/CoMM/data/trifeatures_15shapes_corr00}"
RESULTS_DIR="${RESULTS_DIR:-$JZ_SCRATCH/Output/pid_representations}"

# ── FAST preset: 5 λ, 1 seed, 25 discrim epochs (~4x faster, slightly noisier) ──
if [ "${FAST:-0}" = "1" ]; then
    LAMBDAS="${LAMBDAS:-0.0,0.25,0.5,0.75,1.0}"
    SEEDS="${SEEDS:-42}"
    DISCRIM_EPOCHS="${DISCRIM_EPOCHS:-25}"
else
    LAMBDAS="${LAMBDAS:-0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0}"
    SEEDS="${SEEDS:-42,43}"
    DISCRIM_EPOCHS="${DISCRIM_EPOCHS:-40}"
fi

mkdir -p "$RESULTS_DIR" "$JZ_SCRATCH/Output/logs"

source "$JZ_SCRATCH/env_jeanzay/bin/activate"

cd "$CODE_ROOT"

python pareto_ssl/multibench/pid_analysis/run_pid_on_representations.py \
    --enc-dir     "$ENC_DIR" \
    --data-dir    "$DATA_DIR" \
    --results-dir "$RESULTS_DIR" \
    --split       "$SPLIT" \
    --lambdas     "$LAMBDAS" \
    --seeds       "$SEEDS" \
    --discrim-epochs "$DISCRIM_EPOCHS"
