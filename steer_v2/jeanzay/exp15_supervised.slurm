#!/bin/bash
# STEER V2 Exp15 (candidate C follow-up): supervised references (exp06 supervised.py; NOT SSL / STEER).
#   array 0..10, each job = seeds 42-44, 60 epochs; every job evaluates the 200 test split under every augmentation
#   component and the 3000 held-out under clean / STEER pipeline / colour-safe 0.5 / colour-safe 0.8.
#    0- 5  candC U1   alexnet|resnet18 x simclr|colorsafe|colorsafe08
#    6- 7  candC R    alexnet simclr|colorsafe08            (shape stays learnable?)
#    8-10  deform U1  alexnet simclr, resnet18 simclr, alexnet colorsafe08   (headroom baseline, same protocol)
#SBATCH --job-name=v2_exp15_sup
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot"
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
C="$STEER_V2_OUT/exp15_color_u1/datasets/candC"
D="$STEER_V2_OUT/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C"
JOBS=("$C candC alexnet simclr U1" "$C candC alexnet colorsafe U1" "$C candC alexnet colorsafe08 U1"
      "$C candC resnet18 simclr U1" "$C candC resnet18 colorsafe U1" "$C candC resnet18 colorsafe08 U1"
      "$C candC alexnet simclr R" "$C candC alexnet colorsafe08 R"
      "$D deform alexnet simclr U1" "$D deform resnet18 simclr U1" "$D deform alexnet colorsafe08 U1")
read -r DATA TAG ARCH AUG TGT <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
echo "supervised $TAG $ARCH $AUG $TGT on $(hostname)"
python steer_v2/exp06_m1_deformation/supervised.py --data "$DATA" --tag "$TAG" --arch "$ARCH" --train-aug "$AUG" --target "$TGT" --mod M1 --phase exp15
