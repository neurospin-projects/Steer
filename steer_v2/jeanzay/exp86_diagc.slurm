#!/bin/bash
# Exp86 part 1c on snapshots: all runs one after the other. RUNS = comma-separated fix:folder below icml_outputs
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --time=00:15:00
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A.err
module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" PYTHONPATH="$W/exp62_libs" OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore AVMNIST="$SCRATCH/data/multibench/avmnist"
IFS=, read -ra A <<< "$RUNS"; cd "$W/steer_v2/exp86_avmnist_fix"; for z in "${A[@]}"; do IFS=: read -r x r <<< "$z"; echo "== $z"; FIX=$x python "${SCRIPT:-diag86c.py}" --run "$STEER_V2_OUT/$r" --epochs "${EPOCHS:-30,50,70}" --out "$STEER_V2_OUT/exp86/diag/${TAG:-c}_$(echo "$r" | tr '/' '_').json" & done; wait; echo FINISHED
