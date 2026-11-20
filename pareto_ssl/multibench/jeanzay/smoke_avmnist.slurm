#!/bin/bash
# AV-MNIST end-to-end smoke test: train 2 epochs (approach 4, lora_linear + SimCLR,
# film_mode=proj) then run the linear probe. Purpose is to validate wiring
# (data -> CNN encoders -> heads -> SimCLR loss -> save -> probe), NOT to get a
# meaningful number. Submit with:  sbatch smoke_avmnist.slurm
#SBATCH --job-name=mb_avmnist_smoke
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/mb_avmnist_smoke_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/mb_avmnist_smoke_%j.err

set -e
set -x

module purge

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
OUT_DIR="$SCRATCH/Output/multibench/avmnist/approach4/simclr_smoke_seed42"

mkdir -p "$SCRATCH/Output/logs"
mkdir -p "$OUT_DIR"

source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH_ROOT"

# ── 1. Train (2 epochs) ───────────────────────────────────────────────────────
python pareto_ssl/multibench/benchmark_multibench.py \
    --approach       4 \
    --method         simclr_single_per_batch \
    --dataset        avmnist \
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
    --epochs         2 \
    --batch_size     128 \
    --seed           42 \
    --device         cuda

# ── 2. Probe (linear eval on frozen encoders) ─────────────────────────────────
python pareto_ssl/multibench/probe.py \
    --enc_dir   "$OUT_DIR" \
    --dataset   avmnist \
    --approach  4 \
    --film_mode proj \
    --mode      validation_cv \
    --modality  both \
    --out_dir   "$OUT_DIR" \
    --device    cuda

echo "SMOKE DONE — check $OUT_DIR for enc_v.pth, enc_t.pth, proj_*.pth and probe_results.json"
