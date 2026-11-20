#!/bin/bash
#SBATCH --job-name=pid_analysis
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/pid_analysis_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/pid_analysis_%j.err

set -e
set -x

module purge

JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
CODE_ROOT="$JZ_SCRATCH/pareto_ssl_multibench"
DATA_ROOT="$JZ_SCRATCH/data/multibench"
SHAPES_DIR="$JZ_SCRATCH/data/trifeatures_15shapes_corr00"
RESULTS_DIR="$JZ_SCRATCH/Output/pid_analysis"

# X2 modality: vision (default) or audio — set via SLURM env var or default
X2="${X2_MODALITY:-vision}"

mkdir -p "$RESULTS_DIR"
mkdir -p "$JZ_SCRATCH/Output/logs"

source "$JZ_SCRATCH/env_jeanzay/bin/activate"

cd "$CODE_ROOT"

python pareto_ssl/multibench/pid_analysis/run_pid_all.py \
    --data-root    "$DATA_ROOT" \
    --shapes-dir   "$SHAPES_DIR" \
    --results-dir  "$RESULTS_DIR" \
    --x2           "$X2" \
    $SKIP_SHAPES
