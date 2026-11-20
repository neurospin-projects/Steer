#!/bin/bash
# FIXED-READOUT probe (Trifeature): encoder conditioning with the read-out channel
# switched off.  z_fixed = normalize([R;U1;U2]), lambda acts ONLY via W(lambda).
#
# This is a PROBE, not training: it loads the existing mechanism-ablation
# checkpoints and fits a fresh probe at each of the 15 preferences. Nothing is
# retrained and no checkpoint is written.
#
# Cost: 4 arms x 5 seeds x 15 preferences, one encoder pass per preference.
# Far cheaper than a cross-lambda matrix, which would have 15 identical columns
# under this read-out.
#
# Submit: sbatch pareto_ssl/ablations/jeanzay/fixed_readout_trifeature.slurm
#SBATCH --job-name=tf_fixedro
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err

set -e
set -x
module purge

ARMS="${ARMS:-neither loss_only lora_only full}"
SEEDS="${SEEDS:-42 43 44 45 46}"
EVAL_SPLIT="${EVAL_SPLIT:-test}"
# The REPORTED-configuration ablation (M = all 15 preferences per step). The older
# results_ablation_mech tree is the _m5 sibling of the paper's arm, not the arm
# itself -- see launch_ablation_reported_trifeature.sh.
PARTS="${PARTS:-pareto_ssl/results_ablation_mech_m15/_parts}"
DATA_DIR="${DATA_DIR:-CoMM/data/tri15_corr00}"
# Dated reprobe directory, never a checkpoint tree.
OUT="${OUT:-$SCRATCH/Output/reprobe_$(date +%Y%m%d)_fixed_readout_trifeature}"

mkdir -p "$SCRATCH/Output/logs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH/pareto_ssl_multibench"

[ -f "$DATA_DIR/metadata.json" ] \
  || { echo "MISSING DATA: $DATA_DIR/metadata.json"; exit 1; }

# GATE: refuse to probe checkpoints that are not the reported configuration.
python3 pareto_ssl/ablations/reported_config.py --check trifeature "$PARTS/*_s4?" || exit 1

python pareto_ssl/ablations/fixed_readout_probe.py \
    --parts      "$PARTS" \
    --data_dir   "$DATA_DIR" \
    --arms       $ARMS \
    --seeds      $SEEDS \
    --eval_split "$EVAL_SPLIT" \
    --device     cuda \
    --out        "$OUT"

echo "FIXED-READOUT DONE -> $OUT"
