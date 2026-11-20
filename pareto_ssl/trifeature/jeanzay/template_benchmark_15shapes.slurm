#!/bin/bash
#SBATCH --job-name=tf15_XX_METHOD_sXX_SEED
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=XX_TIME
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_XX_METHOD_sXX_SEED_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_XX_METHOD_sXX_SEED_%j.err

set -e
set -x

module purge

SEED=XX_SEED
METHOD="XX_METHOD"

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
# One method per job, writing to its own private folder — never shared with
# another concurrently-running job, so no results.json race condition.
# NOTE: results go under results_15shapes_JEANZAY/, a SEPARATE folder from the
# rosette reference (pareto_ssl/results_15shapes/) — Jean-Zay runs never merge
# into or overwrite the rosette numbers. merge_results.py combines all
# _parts/*/results.json into pareto_ssl/results_15shapes_jeanzay/results.json.
OUT_DIR="pareto_ssl/results_15shapes_jeanzay/_parts/${METHOD}"

mkdir -p "$SCRATCH/Output/logs"

source "$SCRATCH/env_jeanzay/bin/activate"

cd "$SCRATCH_ROOT"
mkdir -p "$OUT_DIR"

# Same flags as the rosette invocation that produced pareto_ssl/results_15shapes/
# (see pareto_ssl/results_15shapes/runs/run_20260622_170817/run_log.txt) — just
# one method and a private out_dir instead of the full list in one process.
python pareto_ssl/benchmark.py \
    --data_dir CoMM/data/trifeatures_15shapes_corr00 \
    --out_dir "$OUT_DIR" \
    --epochs 100 \
    --lr 0.0003 \
    --batch_size 128 \
    --latent_dim 512 \
    --proj_dim 256 \
    --probe_shots 1 \
    --device cuda \
    --methods $METHOD \
    --encoder_param encoder \
    --dirichlet_alpha 0.3 \
    --pareto_solver ls \
    --seed $SEED
