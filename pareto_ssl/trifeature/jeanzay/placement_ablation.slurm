#!/bin/bash
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err
set -e
set -x
module purge
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
source "$JZ_SCRATCH/env_jeanzay/bin/activate"
cd "$JZ_SCRATCH/pareto_ssl_multibench"
mkdir -p "$ABL_OUT" "$JZ_SCRATCH/Output/logs"

EXTRA=""
[ -n "${ABL_ALPHA_ENC:-}"  ] && EXTRA="$EXTRA --lora_alpha_enc $ABL_ALPHA_ENC"
[ -n "${ABL_ALPHA_HEAD:-}" ] && EXTRA="$EXTRA --lora_alpha_head $ABL_ALPHA_HEAD"

python pareto_ssl/benchmark.py \
    --methods "$ABL_METHOD" \
    --data_dir "$ABL_DATA" \
    --out_dir "$ABL_OUT" \
    --epochs 100 --lr 0.0003 --batch_size 128 \
    --latent_dim 512 --proj_dim 256 --probe_shots 1 \
    --seed "$ABL_SEED" --lam_club "$ABL_LAM_CLUB" \
    --simplex_side 5 --readout dim --device cuda \
    --preference_schedule annealed --eval_split "$ABL_EVAL" \
    $EXTRA
