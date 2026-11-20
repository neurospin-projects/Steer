#!/bin/bash
# FactorCL's own protocol on our own FactorCL checkpoints -- the replication check.
#
# See pareto_ssl/ablations/factorcl_exact_protocol.py for the protocol, read off
# github.com/pliang279/FactorCL (Multibench/multibench_example.ipynb, "Humor" cell).
# One GPU, no training: it extracts the 400-d official embedding from each existing
# checkpoint and runs their two lines of sklearn on it.
#
# Submit with:
#   DATASET=humor sbatch pareto_ssl/ablations/jeanzay/factorcl_exact.slurm
#   ENC_GLOB='...' DATASET=mosei sbatch ...
#SBATCH --job-name=fcl_exact
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err
set -e
set -x
module purge

DATASET=${DATASET:-humor}
STAMP=${STAMP:-$(date +%Y-%m-%d)}
# The 400-d official-width family: proj_dim 40 -> 10 heads x 40, head_no_norm, which is
# FactorCL's exact UR-FUNNY configuration. The _pd7_official family (70-d) is the
# width-matched variant our own table reports; pass ENC_GLOB to probe that instead.
ENC_GLOB=${ENC_GLOB:-"$SCRATCH/Output/multibench/$DATASET/approach2/factorcl_filmnone_official_base_seed4?"}
OUT=${OUT:-"$SCRATCH/Output/reprobe_${STAMP}_factorcl_exact/$DATASET"}

mkdir -p "$SCRATCH/Output/logs" "$OUT"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH/pareto_ssl_multibench"

python pareto_ssl/ablations/factorcl_exact_protocol.py \
    --enc_dirs "$ENC_GLOB" \
    --dataset "$DATASET" \
    --out "$OUT"

echo "FACTORCL EXACT PROTOCOL DONE -> $OUT"
