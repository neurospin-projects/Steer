#!/bin/bash
# Exp49: cross-modal CLUB from Exp48 F. One GPU: B and D (CLUB) in parallel, then A and C (controls, also saved at the step where their CLUB run stopped); each followed by its evaluation.
# Estimated 65-90 min (critic fitting dominates: 3.6 ms per critic update measured locally, up to 300 refreshes if the block stays at 1); recoveries add time.
#SBATCH --job-name=v2_exp49
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:15:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
S="$SCRATCH/icml_v2/steer_v2"; O="$STEER_V2_OUT/exp49_club/eval"; SEED=42; mkdir -p "$O"
ev() { if [ ! -f "$O/$1.json" ]; then python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$O" --sigmas 0 --n-jobs 11; fi; }
run() { python "$S/exp49_club/train49.py" --config "$1" --seed "$SEED" --workers 11 ${2:+--match "$2"} || return 1; for d in "$STEER_V2_OUT/checkpoints/exp49c_$1_s$SEED" "$STEER_V2_OUT/checkpoints/exp49c_$1_s$SEED"_at*; do [ -f "$d/config.json" ] && { ev "$(basename "$d")" || return 1; }; done; return 0; }
F=0
run B & P1=$!; run D & P2=$!; wait $P1 || F=1; wait $P2 || F=1
[ $F = 0 ] || { echo "CLUB run failed: controls not started"; exit 1; }
run A "exp49c_B_s$SEED" & P1=$!; run C "exp49c_D_s$SEED" & P2=$!; wait $P1 || F=1; wait $P2 || F=1
python "$S/exp49_club/analyze49.py" --dir "$STEER_V2_OUT/exp49_club" --ck "$STEER_V2_OUT/checkpoints" --before "$STEER_V2_OUT/exp48_conditional/eval/exp48_red128_condmine_s42.json" --tb > /dev/null || F=1
echo "FINISHED exp49 failures=$F"; exit $F
