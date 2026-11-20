#!/bin/bash
# Post-hoc CLUB dependence on frozen representations, one arm per submission.
#
# Answers the question the accuracy ablation cannot: does the CLUB penalty actually
# keep redundant information OUT of the unique branch? beta=0 and beta=0.25 tie on
# MOSEI test Acc-2, which is expected -- leakage costs disentanglement, not accuracy.
#
# Submit one job per arm:
#   TAG=beta0   ENC_GLOB='...*_lc0_m5_base_seed4*'   sbatch club_dependence.slurm
#   TAG=beta025 ENC_GLOB='...*_lc025_m5_base_seed4*' sbatch club_dependence.slurm
#
# Results go to $SCRATCH/Output/$OUT/, never into the checkpoint tree.
#SBATCH --job-name=club_dep
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err

set -e
set -x
module purge

JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
CODE_ROOT="$JZ_SCRATCH/pareto_ssl_multibench"

TAG=${TAG:?set TAG, e.g. beta0}
ENC_GLOB=${ENC_GLOB:?set ENC_GLOB to the checkpoint pattern}
DATASET=${DATASET:-mosei}
APPROACH=${APPROACH:-5}
FILM=${FILM:-simplex_enc_decomp_R}
PROJ_DIM=${PROJ_DIM:-64}
ENC_DIM=${ENC_DIM:-40}
# The consensus preference. Both beta arms picked (0, 0.25, 0.75) at 5 seeds, so the
# comparison is matched without having to choose between them.
LAM=${LAM:-0.0,0.25,0.75}
FIT_SPLIT=${FIT_SPLIT:-valid}
EVAL_SPLIT=${EVAL_SPLIT:-test}
CRITIC_EPOCHS=${CRITIC_EPOCHS:-150}
OUT=${OUT:-reprobe_$(date +%Y%m%d)_club_dependence}

source "$JZ_SCRATCH/env_jeanzay/bin/activate"
cd "$CODE_ROOT"
mkdir -p "$JZ_SCRATCH/Output/logs" "$JZ_SCRATCH/Output/$OUT"

python pareto_ssl/multibench/club_dependence.py \
    --enc_glob "$ENC_GLOB" \
    --tag "$TAG" \
    --dataset "$DATASET" \
    --approach "$APPROACH" \
    --film "$FILM" \
    --proj_dim "$PROJ_DIM" \
    --enc_dim "$ENC_DIM" \
    --lam "$LAM" \
    --fit_split "$FIT_SPLIT" \
    --eval_split "$EVAL_SPLIT" \
    --critic_epochs "$CRITIC_EPOCHS" \
    --device cuda \
    --out "$JZ_SCRATCH/Output/$OUT"

echo "CLUB DEPENDENCE DONE ($TAG) -> $JZ_SCRATCH/Output/$OUT"
