#!/bin/bash
# Vision & Touch R / U_V / U_F gate. Login nodes have no GPU, so this runs through SLURM
# like every other probe here.
#
# Submit:  sbatch vt_diagnostic.slurm
#          N_PER_TRAJ=200 sbatch vt_diagnostic.slurm
#SBATCH --job-name=vt_diag
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err

set -e
set -x
module purge

DATA_DIR="${DATA_DIR:-$SCRATCH/data/multibench/visionandtouch/triangle_real_data}"
N_PER_TRAJ="${N_PER_TRAJ:-100}"
TEST_FRAC="${TEST_FRAC:-0.25}"
OUT="${OUT:-$SCRATCH/Output/vt_diagnostic.json}"

mkdir -p "$SCRATCH/Output/logs" "$(dirname "$OUT")"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH/pareto_ssl_multibench"

# Fail loudly rather than after the ResNet is already loaded.
n=$(find "$DATA_DIR" -name '*.h5' | wc -l)
echo "found ${n} .h5 trajectories under $DATA_DIR"
[ "$n" -eq 0 ] && { echo "ERROR: no .h5 files — is the dataset downloaded?"; exit 1; }

python pareto_ssl/multibench/vt_diagnostic.py \
    --data_dir    "$DATA_DIR" \
    --n_per_traj  "$N_PER_TRAJ" \
    --test_frac   "$TEST_FRAC" \
    --device      cuda \
    --out         "$OUT"

echo "--- done; report at $OUT"
