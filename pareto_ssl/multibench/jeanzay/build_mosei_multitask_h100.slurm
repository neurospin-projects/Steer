#!/bin/bash
# Build the mosei_multitask pickle (7 labels) on a COMPUTE node.
#
# The join loads ~1.3 GB of features and materialises the matched subset, which
# the login node's per-process memory cap kills. No GPU needed — this is pure CPU
# array work — so it runs on the CPU partition.
#
# The join key is (video, start, end): the pickle's `id` field holds exactly the
# time interval that mosei_labels7.hdf5 records for each segment, and those
# intervals are unique within a video (0/23248 collisions), so the match is exact.
#
# Submit:  sbatch build_mosei_multitask.slurm
# Dry run: DRY=1 sbatch build_mosei_multitask.slurm
#SBATCH --job-name=mosei_mt_build
#SBATCH -C h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/mosei_mt_build_h100_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/mosei_mt_build_h100_%j.err

set -e
set -x
module purge

SRC_PKL="$SCRATCH/data/multibench/mosei/mosei_senti_data.pkl"
HDF5="$SCRATCH/data/multibench/mosei_multitask/mosei_labels7.hdf5"
OUT="$SCRATCH/data/multibench/mosei_multitask/mosei_multitask_data.pkl"

mkdir -p "$SCRATCH/Output/logs" "$(dirname "$OUT")"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH/pareto_ssl_multibench"

if [ -n "$DRY" ]; then
    python pareto_ssl/multibench/build_mosei_multitask.py --pkl "$SRC_PKL" --hdf5 "$HDF5" --dry_run
else
    python pareto_ssl/multibench/build_mosei_multitask.py --pkl "$SRC_PKL" --hdf5 "$HDF5" --out "$OUT"
    echo "--- summary of the built dataset ---"
    python pareto_ssl/multibench/mosei_multitask.py "$OUT"
fi
