#!/bin/bash
# Trifeature (15-shapes) — LoRA-Simplex: PaLoRA-style multi-preference training over
# THREE objectives (R, U1, U2) on the 2-simplex. Linear only (no curve variant).
#
#   θ_m1(λ) = W1 + (α/r)[λ_R·A_R B_R + λ_U1·A_U1 B_U1]
#   θ_m2(λ) = W2 + (α/r)[λ_R·A_R B_R + λ_U2·A_U2 B_U2]
#   loss    = λ_R·L_R + λ_U1·L_U1 + λ_U2·L_U2     (Σλ = 1)
#
# Preferences: deterministic side-5 triangular grid = 15 points, annealed
# center-to-edge (τ=0 → centroid (1/3,1/3,1/3), τ=1 → the grid vertices/edges).
# 15 head forwards per batch, ONE backward, ONE optimizer step.
#
# Submit:  sbatch run_trifeature_simplex.slurm
# Override: SIDE=5 Q=1.0 ALPHA=8 SEED=42 sbatch run_trifeature_simplex.slurm
#SBATCH --job-name=tf15_simplex
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=12:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_simplex_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_simplex_%j.err

set -e
set -x
module purge

SEED=${SEED:-42}
SIDE=${SIDE:-5}    # points per edge → side 5 = 15 preferences
Q=${Q:-1.0}        # annealing temperature
ALPHA=${ALPHA:-8}  # PaLoRA α (scale = α/r = 8/4 = 2)

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
PARTS="pareto_ssl/results_15shapes_jeanzay/_parts"
# METHOD is overridable so the same script can run the output-mixing variants
# (simclr_simplex4h / _norm / simclr_simplex6h) as well as the shared-base LoRA
# simplex. It was previously hardcoded below, so `METHOD=... sbatch` silently
# re-ran simclr_lora_simplex.
METHOD=${METHOD:-simclr_lora_simplex}
OUT_DIR="$PARTS/$METHOD"
[ "$SEED" != "42" ] && OUT_DIR="$PARTS/${METHOD}_s${SEED}"

mkdir -p "$SCRATCH/Output/logs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH_ROOT"
mkdir -p "$OUT_DIR"

# benchmark.py trains AND probes in the same run; the probe sweeps the same
# 15-point simplex grid (read back from train_meta.json), not the 1-D λ line.
python pareto_ssl/benchmark.py \
    --data_dir CoMM/data/trifeatures_15shapes_corr00 \
    --out_dir "$OUT_DIR" \
    --epochs 100 \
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
    --annealing_temperature $Q \
    --lora_alpha $ALPHA \
    --simplex_side $SIDE

echo "SIMPLEX DONE -> $OUT_DIR"

# Merge into the combined results.json + Pareto plot (single job → no race).
python pareto_ssl/trifeature/merge_results.py --out_dir pareto_ssl/results_15shapes_jeanzay
echo "MERGED -> pareto_ssl/results_15shapes_jeanzay/results.json"
