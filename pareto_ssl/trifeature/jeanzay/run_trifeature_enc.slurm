#!/bin/bash
# Trifeature (15-shapes) — ENCODER-LoRA variants of the multi-preference methods:
#   1) simclr_lora_enc_linear + Fix 8   → key simclr_lora_enc_linear_fix8
#   2) simclr_lora_enc_simplex          → key simclr_lora_enc_simplex
#
# Motivation: on multibench, approach 2 (separate static heads) reached CKA 0.10-0.63
# ("genuinely different") while approach 4 (LoRA on a shared head only) sat at
# 0.83-0.97 ("not differentiating"). Putting LoRA in the ENCODER classifier as well
# gives the R/U split more capacity to actually separate.
#
# The AlexNet conv trunk is λ-blind, so features are computed once per batch and
# only the LoRA classifier + projection heads are rerun per preference:
# M (or 15) forwards, ONE backward, ONE optimizer step.
#
# Submit:   sbatch run_trifeature_enc.slurm
# Override: M=5 SIDE=5 Q=1.0 ALPHA=8 SEED=42 sbatch run_trifeature_enc.slurm
#SBATCH --job-name=tf15_enc
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=16:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_enc_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_enc_%j.err

set -e
set -x
module purge

SEED=${SEED:-42}
M=${M:-5}          # fix8: number of preferences
SIDE=${SIDE:-5}    # simplex: points per edge (5 → 15 preferences)
Q=${Q:-1.0}        # annealing temperature
ALPHA=${ALPHA:-8}  # PaLoRA α (scale = α/r = 8/4 = 2), applied to encoder AND head

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
PARTS="pareto_ssl/results_15shapes_jeanzay/_parts"

mkdir -p "$SCRATCH/Output/logs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH_ROOT"

COMMON="--data_dir CoMM/data/trifeatures_15shapes_corr00 --epochs 100 --lr 0.0003 \
--batch_size 128 --latent_dim 512 --proj_dim 256 --probe_shots 1 --device cuda \
--encoder_param encoder --dirichlet_alpha 0.3 --pareto_solver ls --seed $SEED \
--preference_schedule annealed --annealing_temperature $Q --lora_alpha $ALPHA"

# ── 1. Encoder-LoRA + Fix 8 (1-D λ, M preferences) ───────────────────────────
OUT1="$PARTS/simclr_lora_enc_linear_fix8"
mkdir -p "$OUT1"
python pareto_ssl/benchmark.py $COMMON \
    --out_dir "$OUT1" \
    --methods simclr_lora_enc_linear \
    --num_preferences $M
echo "ENC-FIX8 DONE -> $OUT1"

# ── 2. Encoder-LoRA + Simplex (2-simplex, side-5 grid = 15 preferences) ──────
OUT2="$PARTS/simclr_lora_enc_simplex"
mkdir -p "$OUT2"
python pareto_ssl/benchmark.py $COMMON \
    --out_dir "$OUT2" \
    --methods simclr_lora_enc_simplex \
    --simplex_side $SIDE
echo "ENC-SIMPLEX DONE -> $OUT2"

# Merge into the combined results.json + Pareto plot (single job → no race).
python pareto_ssl/trifeature/merge_results.py --out_dir pareto_ssl/results_15shapes_jeanzay
echo "MERGED -> pareto_ssl/results_15shapes_jeanzay/results.json"
