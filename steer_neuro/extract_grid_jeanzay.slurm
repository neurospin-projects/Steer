#!/bin/bash
#SBATCH --job-name=prism_neuro_extract
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A miu@h100

# ── Usage ──────────────────────────────────────────────────────────────────
#   sbatch extract_grid_jeanzay.slurm <path relative to Output_prism_neuro/>
#   sbatch extract_grid_jeanzay.slurm bottleneck/club0.25/2026-09-08_job12345
# One checkpoint per job -- submit as many of these as you have already-
# trained checkpoints needing --grid extraction, they'll run in parallel
# (one GPU each) instead of the slow local sequential batch.
# Standalone follow-up for launch_jeanzay.slurm, which now runs this same
# extraction automatically at the end of every NEW training job -- this
# script is only for checkpoints that already finished before that was added.

module purge
module load arch/h100
module load pytorch-gpu/py3/2.8.0

CODE_ROOT=/lustre/fsn1/projects/rech/miu/ulq59dy
DATA_ROOT=/lustre/fswork/projects/rech/miu/ulq59dy/prism_neuro
CHAMPO_SRC=/lustre/fswork/projects/rech/miu/commun/Input/UkBioBank40/crops/2mm/S.C.-sylv./mask

export PRISM_NEURO_CHAMPO_CKPT="$DATA_ROOT/champollion_ckpt/best_model_weights.pt"
export PRISM_NEURO_CHAMPO_SUBJECT_CSV="$CHAMPO_SRC/Rskeleton_subject.csv"
export PRISM_NEURO_ALMA_CKPT="$DATA_ROOT/alma_ckpt/ConvNet_final.ckpt"
export PRISM_NEURO_ALMA_CROP_DIR="$DATA_ROOT/alma_crops/WholeBrain"

cd "$CODE_ROOT/prism_neuro"

RUN_SUBDIR="${1:?usage: sbatch extract_grid_jeanzay.slurm <scope>/<date>/<time>, e.g. bottleneck/2026-09-05/11-09-44}"
CKPT_DIR="$CODE_ROOT/Output_prism_neuro/$RUN_SUBDIR"

set -x
python3 extract_embeddings.py \
  --ckpt "$CKPT_DIR/prism_neuro_final.pt" \
  --out_dir "$CKPT_DIR/embeddings_ukb_grid" \
  --grid \
  --num_workers "$SLURM_CPUS_PER_TASK" \
  --device cuda
