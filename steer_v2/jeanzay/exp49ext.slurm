#!/bin/bash
# Exp49 extension, from Exp48 F (or Exp49 B at update 165). Three independent tasks, one GPU each; every run is evaluated by its own task.
#   0  frozen encoders, mining OFF: with CLUB (D) and without (C)      1  trained encoders: with CLUB, one gate per direction, and without      2  Exp49 B continued from update 165 to 300
# Measured in Exp49: 16 min for 165 updates with CLUB, 6 min per control. Estimated 40-55 min (tasks 0, 1), 20-25 min (task 2).
#SBATCH --job-name=v2_exp49ext
#SBATCH --array=0-2
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
S="$SCRATCH/icml_v2/steer_v2"; X="$STEER_V2_OUT/exp49_club"; SEED=42; mkdir -p "$X/eval"; W=11
ev() { if [ ! -f "$X/eval/$1.json" ]; then python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$X/eval" --sigmas 0 --n-jobs "$W"; fi; }
run() { L="$1"; shift; python "$S/exp49_club/train49.py" --label "$L" --seed "$SEED" --workers "$W" --snap 50,100,165 "$@" || return 1
        for d in "$STEER_V2_OUT/checkpoints/exp49e_${L}_s$SEED" "$STEER_V2_OUT/checkpoints/exp49e_${L}_s$SEED"_at*; do if [ -f "$d/config.json" ]; then ev "$(basename "$d")" || return 1; fi; done
        python "$S/exp49_club/analyze49ext.py" --dir "$X" --ck "$STEER_V2_OUT/checkpoints" --before "$STEER_V2_OUT/exp48_conditional/eval/exp48_red128_condmine_s42.json" --tb-run "exp49e_${L}_s$SEED"; }
F=0
case "$SLURM_ARRAY_TASK_ID" in
  0) run nomine_club --config B --no-mining --split & P1=$!; run nomine_ctrl --config A --no-mining & P2=$!; wait $P1 || F=1; wait $P2 || F=1 ;;
  1) run enc_club --config D --split & P1=$!; run enc_ctrl --config C & P2=$!; wait $P1 || F=1; wait $P2 || F=1 ;;
  2) W=22; run b_cont --config B --split --start "exp49c_B_s$SEED" --resume 165 || F=1 ;;
esac
echo "FINISHED exp49ext task $SLURM_ARRAY_TASK_ID failures=$F"; exit $F
