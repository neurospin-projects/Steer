#!/bin/bash
#SBATCH --job-name=pareto_mmimdb_XX_METHOD_stageXX_STAGE_seedXX_SEED
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=XX_TIME
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/pareto_mmimdb_XX_METHOD_stageXX_STAGE_seedXX_SEED_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/pareto_mmimdb_XX_METHOD_stageXX_STAGE_seedXX_SEED_%j.err

set -e
set -x

module purge

METHOD="XX_METHOD"
STAGE=XX_STAGE
SEED=XX_SEED

SCRATCH_ROOT="$SCRATCH/pareto_ssl_mmimdb"
OUT_DIR="$SCRATCH/Output/pareto_ssl_mmimdb/stage${STAGE}/${METHOD}_seed${SEED}"

mkdir -p "$SCRATCH/Output/logs"
mkdir -p "$OUT_DIR"

export HF_HOME="$SCRATCH/hf_cache"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

source "$SCRATCH/env_jeanzay/bin/activate"

cd "$SCRATCH_ROOT"

python pareto_ssl/mmimdb/mmimdb_benchmark.py --stage $STAGE --methods $METHOD --out_dir "$OUT_DIR" --seed $SEED
