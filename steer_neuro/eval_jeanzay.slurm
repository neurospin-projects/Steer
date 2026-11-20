#!/bin/bash
#SBATCH --job-name=prism_neuro_eval
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=08:00:00
# ^^^ 225 sources (15 checkpoints x 15 grid points + references) at an observed
# ~60-150s/source (full p-value + 25-fold CV each) could run 4-6h+; padded for
# margin. If it still times out, just resubmit the exact same command -- the
# job is resumable (--out_csv already-computed sources are skipped).
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A miu@h100
# ^^^ no CPU-only account exists on this project (confirmed via `sacctmgr
# show associations` -- only miu/tgu @{a100,h100,v100}, all GPU), so back on
# GPU like everything else. This script is really just a fallback now --
# dispatch_pipeline_jeanzay.py + eval_one_config_jeanzay.slurm (parallel,
# small jobs, dev QOS) is the primary path; this one runs everything
# sequentially in ONE job and can't use the dev QOS (its walltime cap is
# short, this needs up to 8h), so it stays on the standard queue.

module purge
module load arch/h100
module load pytorch-gpu/py3/2.8.0

export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16

CODE_ROOT=/lustre/fsn1/projects/rech/miu/ulq59dy
DATA_ROOT=/lustre/fswork/projects/rech/miu/ulq59dy/prism_neuro
CHAMPO_SRC=/lustre/fswork/projects/rech/miu/commun/Input/UkBioBank40/crops/2mm/S.C.-sylv./mask

export PRISM_NEURO_CHAMPO_CKPT="$DATA_ROOT/champollion_ckpt/best_model_weights.pt"
export PRISM_NEURO_CHAMPO_SUBJECT_CSV="$CHAMPO_SRC/Rskeleton_subject.csv"
export PRISM_NEURO_ALMA_CKPT="$DATA_ROOT/alma_ckpt/ConvNet_final.ckpt"
export PRISM_NEURO_ALMA_CROP_DIR="$DATA_ROOT/alma_crops/WholeBrain"
# ^^^ same block as extract_grid_jeanzay.slurm/launch_jeanzay.slurm --
# eval_downstream.py's --label interruption path calls paired_dataset.py's
# champo_subjects(), which needs PRISM_NEURO_CHAMPO_SUBJECT_CSV or it falls
# back to a neurospin-only default path that doesn't exist on Jean Zay.

export PRISM_NEURO_HAND_FILE="$CODE_ROOT/prism_neuro/data/labels/handedness.csv"
export PRISM_NEURO_INTERRUPTED_SC_FILE="$CODE_ROOT/prism_neuro/data/labels/subjects_interrupted.csv"
export PRISM_NEURO_ALMA_RES_CSV="$CODE_ROOT/prism_neuro/data/alma_baseline.csv"
# ^^^ eval_downstream.py's own label/ALMA-baseline defaults are ALSO
# neurospin-only paths -- these need copies rsynced to Jean Zay first (see
# jeanzay/sync_to_jeanzay.sh's usage notes), same reasoning as above.

export PYTHONUSERBASE="$CODE_ROOT/python_user_base"
# ^^^ statsmodels isn't in the pytorch-gpu module and $HOME's pip --user
# quota is too small -- installed here instead, so it needs exporting here
# too for Python to find it at import time.
cd "$CODE_ROOT/prism_neuro"

# ── Usage ──────────────────────────────────────────────────────────────────
#   sbatch eval_jeanzay.slurm <handedness|interruption|both>
# Runs run_full_eval.py, which auto-discovers every checkpoint with a
# complete embeddings_ukb_grid/ under results/Output_prism_neuro/ (labeling
# each from its own args.json) and evaluates all of them + the Champollion/
# ALMA references in one go -- no manual --prism_dir list to maintain here.
# "both" runs handedness then interruption, one after another, in this same
# job/walltime.
LABEL="${1:?usage: sbatch eval_jeanzay.slurm <handedness|interruption|both>}"

set -x
python3 run_full_eval.py --label "$LABEL" --output_root "$CODE_ROOT/Output_prism_neuro"
# ^^^ Output_prism_neuro is a SIBLING of prism_neuro/ here (unlike the local
# layout, which nests it under prism_neuro/results/) -- run_full_eval.py's
# default --output_root assumes the local layout, so it must be overridden.
# --reference_dir/--out_dir keep their defaults (prism_neuro/results/...),
# which do match here since that's where they were rsynced/written to.
