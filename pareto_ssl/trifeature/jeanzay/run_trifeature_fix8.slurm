#!/bin/bash
# Trifeature (15-shapes) — Fix 8 PaLoRA multi-preference annealed training for the
# two λ-blind LoRA methods (linear + curve). Results go to a SEPARATE _parts_fix8
# folder so they never collide with the base LoRA runs. Submit with:
#   sbatch run_trifeature_fix8.slurm
# Override defaults:  SEED=42 M=8 Q=1.0 ALPHA=16 sbatch run_trifeature_fix8.slurm
#SBATCH --job-name=tf15_fix8
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=10:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_fix8_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_fix8_%j.err

set -e
set -x
module purge

SEED=${SEED:-42}
M=${M:-5}          # num_preferences
Q=${Q:-1.0}        # annealing_temperature
ALPHA=${ALPHA:-8}  # PaLoRA α (scale = α/r = 8/4 = 2)

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
PARTS="pareto_ssl/results_15shapes_jeanzay/_parts"

mkdir -p "$SCRATCH/Output/logs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH_ROOT"

# One method per _parts/<method>_fix8 folder so merge_results.py (folder name ==
# result key) picks each up as its own method next to the base LoRA runs. The
# "_fix8" suffix on the result key is added automatically by benchmark.py when
# --preference_schedule annealed. simclr_lora_linear = PaLoRA-faithful (2-branch);
# simclr_lora_curve = 3-branch extension.
for METHOD in simclr_lora_linear simclr_lora_curve; do
    OUT_DIR="$PARTS/${METHOD}_fix8"
    mkdir -p "$OUT_DIR"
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
        --num_preferences $M \
        --annealing_temperature $Q \
        --lora_alpha $ALPHA
    echo "FIX8 DONE -> $OUT_DIR (key ${METHOD}_fix8)"
done

# ── Merge into the combined results.json + Pareto plot ───────────────────────
# Safe here because this is ONE job doing both methods sequentially. Do NOT add
# this to a launcher that submits several trifeature jobs in parallel — they
# would race on the shared results.json (that is why _parts/ exists).
python pareto_ssl/trifeature/merge_results.py --out_dir pareto_ssl/results_15shapes_jeanzay

echo "MERGED -> pareto_ssl/results_15shapes_jeanzay/results.json"
