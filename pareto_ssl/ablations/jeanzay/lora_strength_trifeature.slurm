#!/bin/bash
# LoRA RANK ABLATION (Trifeature) -- "were the adapters simply too small?"
#
# ONE manipulated parameter: the adapter rank r. Everything else, including the
# EFFECTIVE forward scale, is held fixed.
#
# The mechanism ablation found full == neither at every read-out and every budget.
# Three defences for that null are possible: capacity (dead -- E3 swept B=8..256),
# labels (dead on MOSEI -- flat over n=250..16265), and STRENGTH: the conditioned
# encoder may be too quiet for lambda to matter. This script varies ONLY strength.
#
# lambda enters the encoder as  W(lambda) = W0 + (alpha/r) * sum_b lambda_b A_b B_b,
# where A_b is (out x r) and B_b is (r x in). Raising r adds directions the
# preference can move the weights along -- more ability to adapt, which is the
# thing being tested.
#
# WHY ALPHA MOVES WITH RANK, and why this is still a one-factor sweep: the forward
# scale is alpha/r, so holding alpha fixed while raising r would QUARTER the
# amplification between r=4 and r=32 -- adding capacity and removing strength in
# the same step, uninterpretable either way. ALPHA_ENC is therefore derived as
# 2*r, pinning alpha/r at 2.0 -- exactly the reported arm's value -- at every
# rank. The manipulated variable is the adapter's capacity; the controlled
# variable is the scale it is applied at.
#
#   r= 4  alpha= 8   scale 2.0   <- the reported Trifeature arm, in-sweep reference
#   r= 8  alpha=16   scale 2.0
#   r=16  alpha=32   scale 2.0
#   r=32  alpha=64   scale 2.0
#
# lora_lr_mult stays at the reported 10 and is NOT part of the grid.
#
# `neither` is NOT re-run. With --ablation neither the encoder is a plain
# AlexNetEncoder and the heads are plain ProjectionHeads, so no A_r/B_r parameter
# exists and both knobs are provably no-ops. The baseline is the existing
# pareto_ssl/results_ablation_mech/_parts/{neither,full}_s*, which this script is
# flag-for-flag identical to apart from the two strength knobs.
#
# EVERYTHING ELSE IS HELD FIXED and copied from run_ablation.slurm: tri15_corr00,
# 100 epochs, lr 3e-4, batch 128, latent 512, proj 256, 1-shot probe, side-5 grid,
# M=5, annealed power schedule, lam_club 0.5, M1/M2, dim read-out.
#
# Submit via: bash pareto_ssl/ablations/jeanzay/launch_lora_strength_trifeature.sh
#SBATCH --job-name=tf_lstr
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err

set -e
set -x
module purge
# Same venv handling as run_ablation.slurm: the python/3.9.12 module is broken on
# Jean-Zay and the repaired venv does not need it. PYMODULE=<name> to load one.
PYMODULE=${PYMODULE-}
if [ -n "$PYMODULE" ]; then module load "$PYMODULE" || echo "WARNING: module load $PYMODULE failed, continuing"; fi

# --- the manipulated parameter, set by the launcher --------------------------
RANK=${RANK:-4}
# alpha/r pinned at 2.0: the reported arm's scale, independent of rank.
ALPHA_ENC=${ALPHA_ENC:-$((2 * RANK))}
# the reported value; held fixed, not swept
LR_MULT=${LR_MULT:-10}
# --- everything below matches run_ablation.slurm ------------------------------
ABLATION=${ABLATION:-full}
SEED=${SEED:-42}
METHOD=${METHOD:-simclr_simplex_enc_decomp_R}
LAM_CLUB=${LAM_CLUB:-0.5}
SIDE=${SIDE:-5}
PREFS_PER_BATCH=${PREFS_PER_BATCH:-5}
EPOCHS=${EPOCHS:-100}
READOUT=${READOUT:-dim}
PAIR=${PAIR:-M1,M2}
# val for the regime sweep, test only for the winner -- selecting among regimes on
# test would hand the noisiest regime the largest number.
EVAL_SPLIT=${EVAL_SPLIT:-val}
TAG=${TAG:-r${RANK}}
STAGE=${STAGE:-sweep}

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
DATA_DIR="CoMM/data/tri15_corr00"
# Its own results tree, a sibling of results_ablation_mech -- a new study must not
# land inside the mechanism ablation's _parts, which ablation_aggregate.py globs.
OUT_DIR="pareto_ssl/results_ablation_lora_strength/${STAGE}/_parts/${TAG}_${ABLATION}_s${SEED}"

echo "=== LoRA RANK: r=$RANK alpha_enc=$ALPHA_ENC (scale $((ALPHA_ENC / RANK)).0) lr_mult=$LR_MULT arm=$ABLATION seed=$SEED eval=$EVAL_SPLIT -> $OUT_DIR ==="
mkdir -p "$SCRATCH/Output/logs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH_ROOT"

[ -f "$DATA_DIR/metadata.json" ] \
  || { echo "MISSING DATA: $DATA_DIR/metadata.json -- run sync_tri15_to_jeanzay.sh first"; exit 1; }

mkdir -p "$OUT_DIR"
python pareto_ssl/benchmark.py \
    --data_dir "$DATA_DIR" \
    --out_dir  "$OUT_DIR" \
    --epochs $EPOCHS \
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
    --seed $SEED \
    --preference_schedule annealed \
    --annealing_temperature 1.0 \
    --lora_rank $RANK \
    --lora_alpha_enc $ALPHA_ENC \
    --lora_lr_mult $LR_MULT \
    --simplex_side $SIDE \
    --prefs_per_batch $PREFS_PER_BATCH \
    --anneal_mode power \
    --modality_pair "$PAIR" \
    --readout $READOUT \
    --eval_split $EVAL_SPLIT \
    --lam_club $LAM_CLUB \
    --ablation $ABLATION

echo "LORA RANK DONE (r=$RANK) -> $OUT_DIR"
