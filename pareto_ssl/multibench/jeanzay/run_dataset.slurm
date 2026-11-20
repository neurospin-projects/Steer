#!/bin/bash
# Full production run for one dataset/seed: train (approach 4, lora_linear + SimCLR,
# film_mode=proj) then probe. Parametrised via env vars (set by launch_newdatasets.sh):
#   DATASET  avmnist | mosei | enrico | mosi | humor | mustard
#   SEED     integer (default 42)
#   EPOCHS   integer (default 100)
# Job name / logs are set on the sbatch command line by the launcher.
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH -A miu@h100

set -e
set -x
module purge

: "${DATASET:?set DATASET}"
: "${SEED:=42}"
: "${EPOCHS:=100}"

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
OUT_DIR="$SCRATCH/Output/multibench/${DATASET}/approach4/simclr_single_per_batch_filmproj_loralinear_base_seed${SEED}"

mkdir -p "$SCRATCH/Output/logs"
mkdir -p "$OUT_DIR"

source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH_ROOT"

# ── Train ─────────────────────────────────────────────────────────────────────
python pareto_ssl/multibench/benchmark_multibench.py \
    --approach       4 \
    --method         simclr_single_per_batch \
    --dataset        "$DATASET" \
    --lam_dist       uniform \
    --film_mode      proj \
    --head_lr_mult   1.0 \
    --lora_branches  2 \
    --lora_lr_mult_t 1.0 \
    --var_reg_weight 0.0 \
    --curve_reg_weight 0.0 \
    --orth_reg_weight 0.0 \
    --lora_layers    3 \
    --lora_rank      4 \
    --warmup_epochs  0 \
    --lr             3e-4 \
    --weight_decay   1e-4 \
    --arch           factorcl_based \
    --out_dir        "$OUT_DIR" \
    --epochs         "$EPOCHS" \
    --batch_size     128 \
    --seed           "$SEED" \
    --device         cuda

# ── Probe ─────────────────────────────────────────────────────────────────────
python pareto_ssl/multibench/probe.py \
    --enc_dir   "$OUT_DIR" \
    --dataset   "$DATASET" \
    --approach  4 \
    --film_mode proj \
    --mode      validation_cv \
    --modality  both \
    --out_dir   "$OUT_DIR" \
    --device    cuda

echo "DONE $DATASET seed=$SEED epochs=$EPOCHS -> $OUT_DIR"
