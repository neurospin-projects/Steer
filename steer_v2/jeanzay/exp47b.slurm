#!/bin/bash
# Exp47 Step B: one configuration per task, training then its own evaluation. Task = 4 * sigma index + lambda index.
# MODE=cond (Step C, NOT to be launched before the review): tasks 0-2 = chosen SIGMA, sigma 0, chosen SIGMA with uniform loss weights.
#SBATCH --job-name=v2_exp47b
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:15:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2/exp47b_bottleneck"; O="$STEER_V2_OUT/exp47b_bottleneck/eval"; SEED="${SEED:-42}"; i=$SLURM_ARRAY_TASK_ID; mkdir -p "$O"
if [ "${MODE:-off}" = "off" ]; then
  SG=(0 0.25 0.35); LA=(R U1 U2 C); s=${SG[$((i / 4))]}; l=${LA[$((i % 4))]}
  ARGS="--arm off --lam $l --sigma $s"; N="exp47b_off_sig$(printf %03d $(python -c "print(round(100*$s))"))_${l}_s$SEED"
else
  SG=("$SIGMA" 0 "$SIGMA"); W=(pref pref uniform); s=${SG[$i]}; w=${W[$i]}
  ARGS="--arm cond --loss-weight $w --sigma $s"; N="exp47b_cond_sig$(printf %03d $(python -c "print(round(100*$s))"))_${w}_s$SEED"
fi
echo "task $i -> $N"
python "$S/train47b.py" $ARGS --seed "$SEED"
if [ ! -f "$O/$N.json" ]; then python "$S/eval47b.py" --run "$N" --out "$O"; fi
echo "FINISHED $N"
