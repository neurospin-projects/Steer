#!/bin/bash
# Submit curve_proof job for one dataset.
# Paths are resolved here at submission time — no templates, no discovery.
#
# Usage: bash launch_curve_proof.sh <dataset> [seed]
#
# Examples:
#   bash launch_curve_proof.sh mosi
#   bash launch_curve_proof.sh humor 42

set -e

DS="${1:-mosi}"
SEED="${2:-42}"

AP4="$SCRATCH/Output/multibench/${DS}/approach4"
METHOD="simclr_single_per_batch_filmproj"

CURVE_DIR="${AP4}/${METHOD}_loracurve_fix3_base_seed${SEED}"

# linear: new naming or old (no loralinear tag)
if [ -d "${AP4}/${METHOD}_loralinear_base_seed${SEED}" ]; then
    LINEAR_DIR="${AP4}/${METHOD}_loralinear_base_seed${SEED}"
else
    LINEAR_DIR="${AP4}/${METHOD}_base_seed${SEED}"
fi

echo "Dataset   : $DS"
echo "Curve dir : $CURVE_DIR"
echo "Linear dir: $LINEAR_DIR"

[ -d "$CURVE_DIR"  ] || { echo "ERROR: curve dir not found: $CURVE_DIR";  exit 1; }
[ -d "$LINEAR_DIR" ] || { echo "ERROR: linear dir not found: $LINEAR_DIR"; exit 1; }

OUT_DIR="$SCRATCH/Output/probe/multibench/${DS}/approach4/curve_proof_seed${SEED}"
mkdir -p "$SCRATCH/Output/logs" "$OUT_DIR"

sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=curve_proof_${DS}_s${SEED}
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH -A miu@h100
#SBATCH --output=$SCRATCH/Output/logs/curve_proof_${DS}_s${SEED}_%j.out
#SBATCH --error=$SCRATCH/Output/logs/curve_proof_${DS}_s${SEED}_%j.err

set -e
set -x
module purge
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH/pareto_ssl_multibench"

python pareto_ssl/multibench/probe.py \
    --enc_dir    "$CURVE_DIR" \
    --linear_dir "$LINEAR_DIR" \
    --dataset    $DS \
    --approach   4 \
    --film_mode  proj \
    --mode       curve_proof \
    --out_dir    "$OUT_DIR" \
    --device     cuda
EOF

echo "Submitted. Results will appear in: $OUT_DIR/probe_curve_proof.json"
echo "Summary: python pareto_ssl/multibench/summarize_curve_proof.py --results_dir \$SCRATCH/Output --dataset $DS"
