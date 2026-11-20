#!/bin/bash
#SBATCH --job-name=probe_mmimdb_XX_METHOD_stageXX_STAGE_XX_MODE_seedXX_SEED
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=XX_TIME
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/probe_mmimdb_XX_METHOD_stageXX_STAGE_XX_MODE_seedXX_SEED_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/probe_mmimdb_XX_METHOD_stageXX_STAGE_XX_MODE_seedXX_SEED_%j.err

set -e
set -x

module purge

METHOD="XX_METHOD"
STAGE=XX_STAGE
SEED=XX_SEED
MODE="XX_MODE"

SCRATCH_ROOT="$SCRATCH/pareto_ssl_mmimdb"
TRAIN_OUT_DIR="$SCRATCH/Output/pareto_ssl_mmimdb/stage${STAGE}/${METHOD}_seed${SEED}"
PROBE_OUT_DIR="$SCRATCH/Output/pareto_ssl_mmimdb/probe/stage${STAGE}/${METHOD}_seed${SEED}"

mkdir -p "$SCRATCH/Output/logs"
mkdir -p "$PROBE_OUT_DIR"

export HF_HOME="$SCRATCH/hf_cache"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

source "$SCRATCH/env_jeanzay/bin/activate"

cd "$SCRATCH_ROOT"

python pareto_ssl/mmimdb/probe.py --enc_dir "$TRAIN_OUT_DIR" --method "$METHOD" --stage $STAGE --mode "$MODE" --out_dir "$PROBE_OUT_DIR"
