#!/bin/bash
# MOSEI encoder-lambda x read-out-lambda matrix (15 x 15 = 225 cells per run).
#
# Runs ON JEAN-ZAY because that is where mosei_multitask_data.pkl lives (~1.3 GB,
# built by build_mosei_multitask.slurm). The checkpoints are there too, so nothing
# has to be transferred either way; only the small JSONs come back.
#
# Output goes to $SCRATCH/Output/<OUT>/ so pull_outputs.sh fetches it, and so the
# probe results never land inside the code checkout.
#
# Submit:
#   sbatch mosei_crosslambda.slurm                      # all 4 arms x 5 seeds
#   PATTERN='...ablneither_base_seed42' TIME=00:30:00 sbatch mosei_crosslambda.slurm
#
# The script writes one JSON per (checkpoint, task) and SKIPS any that already
# exist, so a re-submission resumes rather than recomputing.
#SBATCH --job-name=mosei_crosslambda
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=10:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err

set -e
set -x
module purge

JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
CODE_ROOT="$JZ_SCRATCH/pareto_ssl_multibench"

# The four mechanism-ablation arms live under approach5/ablation/ so they cannot
# collide with the reported checkpoints in approach5/.
ENC_ROOT=${ENC_ROOT:-$JZ_SCRATCH/Output/multibench/mosei_multitask/approach5/ablation}
PATTERN=${PATTERN:-'simclr_single_per_batch_filmsimplex_enc_decomp_R_loralinear_lc025_abl*_base_seed*'}
TASKS=${TASKS:-sentiment}
READOUT=${READOUT:-dim}
PROBE_FIT=${PROBE_FIT:-valid}
# acc = top-1 (default, what the first sweep stored). The per-task preference table
# in the paper is AUC, so sign comparisons against it need METRIC=auc.
METRIC=${METRIC:-acc}
OUT=${OUT:-reprobe_$(date +%Y%m%d)_mosei_crosslambda}

source "$JZ_SCRATCH/env_jeanzay/bin/activate"
cd "$CODE_ROOT"
mkdir -p "$JZ_SCRATCH/Output/logs" "$JZ_SCRATCH/Output/$OUT"

python pareto_ssl/multibench/mosei_crosslambda.py \
    --enc_root "$ENC_ROOT" \
    --pattern "$PATTERN" \
    --tasks $TASKS \
    --readout "$READOUT" \
    --probe_fit "$PROBE_FIT" \
    --metric "$METRIC" \
    --device cuda \
    --out "$JZ_SCRATCH/Output/$OUT"

echo "CROSSLAMBDA DONE -> $JZ_SCRATCH/Output/$OUT"
