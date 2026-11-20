#!/bin/bash
# Trifeature (15-shapes) — multi-seed run for the per-task λ claim.
#
# Trains + probes ONE method at ONE seed into its own _parts folder. Seeds MUST be
# separated: benchmark.py keys results by method name alone, so a shared out_dir
# would silently overwrite. We therefore use
#     out_dir     = _parts/<method>_s<seed>
#     result_key  = <method>_s<seed>
# which keeps merge_results.py happy (it requires folder name == result key) and
# lets task_lambda_analysis.py group seeds back together via the _s<seed> suffix.
#
# Submit (one job per method/seed):
#   METHOD=simclr_lora_simplex SEED=43 sbatch run_trifeature_seeds.slurm
#
# Or use the wrapper: bash launch_trifeature_seeds.sh
#SBATCH --job-name=tf15_seed
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=12:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_seed_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_seed_%j.err

set -e
set -x
module purge

: "${METHOD:?set METHOD (e.g. simclr_lora_simplex)}"
SEED=${SEED:-42}
SIDE=${SIDE:-5}     # simplex grid side (5 -> 15 preferences)
Q=${Q:-1.0}
ALPHA=${ALPHA:-8}

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
KEY="${METHOD}_s${SEED}"
OUT_DIR="pareto_ssl/results_15shapes_jeanzay/_parts/${KEY}"

mkdir -p "$SCRATCH/Output/logs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH_ROOT"
mkdir -p "$OUT_DIR"

# Simplex/PaLoRA flags only apply to the multi-preference methods.
EXTRA=""
case "$METHOD" in
  *simplex*) EXTRA="--preference_schedule annealed --annealing_temperature $Q --lora_alpha $ALPHA --simplex_side $SIDE" ;;
esac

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
    --methods "$METHOD" \
    --result_key "$KEY" \
    --encoder_param encoder \
    --dirichlet_alpha 0.3 \
    --pareto_solver ls \
    --seed "$SEED" \
    $EXTRA

echo "DONE $KEY -> $OUT_DIR"
