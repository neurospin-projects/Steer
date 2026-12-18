#!/bin/bash
# STEER V2 Exp09: training-time capacity. Submitted by submit_exp09.sh, never by hand.
#   SIZES="64x32" (pilot, default) -- a list such as "64x32 32x16 128x64" adds comparison sizes.
#   Per size: cond x3, off x3, fixed R/U1/U2/C x3 = 18 runs (same loss, optimiser, schedule, budget as Exp08).
#   MODE=train   array 0..18*nsizes-1
#   MODE=probe   array 0..2*(18*nsizes+18)-1 : task i probes PROBE_RUNS[i/2] at best (even) / final (odd);
#                the last 18 probe runs are the Exp08 512/256 checkpoints re-probed with the Exp09 protocol
#   MODE=summary single : analyze_capacity.py -> exp09_training_capacity/<date>_summary
#   Follow-up (submit_exp09_off128.sh): ARMS="off" REFS="none" restricts the runs to the preference-independent
#   arm without re-probing Exp08; MODE=summary_off -> analyze_off_sizes.py (512/256 and 64/32 from REF_PROBES).
#SBATCH --job-name=v2_exp09
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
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
E=steer_v2/exp08_steer_preference
SIZES="${SIZES:-64x32}"
ARMS=" ${ARMS:-cond off fixed} "
RUNS=()                       # "size arm lam seed"
for z in $SIZES; do
  [[ "$ARMS" == *" cond "* ]] && for s in 42 43 44; do RUNS+=("$z cond - $s"); done
  [[ "$ARMS" == *" off "* ]] && for s in 42 43 44; do RUNS+=("$z off - $s"); done
  [[ "$ARMS" == *" fixed "* ]] && for l in R U1 U2 C; do for s in 42 43 44; do RUNS+=("$z fixed $l $s"); done; done
done
REF=()                        # Exp08 512/256 reference checkpoints (already trained)
if [ "${REFS:-all}" != none ]; then
  for s in 42 43 44; do REF+=("exp08_cond_s$s" "exp08_off_s$s"); done
  for l in R U1 U2 C; do for s in 42 43 44; do REF+=("exp08_fixed_${l}_s$s"); done; done
fi
ckname() { local t=""; [ "$2" = fixed ] && t="_$3"; echo "exp09_d${1}_$2${t}_s$4"; }
case "$MODE" in
  train)
    read -r Z ARM LAM SEED <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    LAT=${Z%%x*}; REST=${Z#*x}; PRJ=${REST%%h*}           # size = <latent>x<proj>[h<head hidden>]
    HH=(); [[ "$REST" == *h* ]] && HH=(--head-hidden "${REST#*h}")
    echo "train $Z $ARM $LAM $SEED on $(hostname)"
    if [ "$ARM" = fixed ]; then python $E/train.py --exp exp09 --latent "$LAT" --proj "$PRJ" "${HH[@]}" --arm fixed --lam "$LAM" --seed "$SEED"
    else python $E/train.py --exp exp09 --latent "$LAT" --proj "$PRJ" "${HH[@]}" --arm "$ARM" --seed "$SEED"; fi ;;
  probe)
    i=$((SLURM_ARRAY_TASK_ID / 2))
    W=$([ $((SLURM_ARRAY_TASK_ID % 2)) = 0 ] && echo best || echo final)
    if [ "$i" -lt "${#RUNS[@]}" ]; then read -r Z ARM LAM SEED <<< "${RUNS[$i]}"; N=$(ckname $Z $ARM $LAM $SEED)
    else N=${REF[$((i - ${#RUNS[@]}))]}; fi
    CK="$STEER_V2_OUT/checkpoints/$N"
    [ -f "$CK/config.json" ] || { echo "SKIP: $CK has no config.json"; exit 0; }
    python $E/probe.py --exp exp09 --ckpt "$CK" --which "$W" --date "$EXP09_DATE" ;;
  summary)
    X="$STEER_V2_OUT/exp09_training_capacity"
    python steer_v2/exp09_training_capacity/analyze_capacity.py --probes "$X/${EXP09_DATE}_probes" --ckpts "$STEER_V2_OUT/checkpoints" --out "$X/${EXP09_DATE}_summary" ;;
  summary_off)
    X="$STEER_V2_OUT/exp09_training_capacity"
    python steer_v2/exp09_training_capacity/analyze_off_sizes.py --probes "$X/${REF_PROBES}_probes" "$X/${EXP09_DATE}_probes" --out "$X/${EXP09_DATE}_summary" --candidate "$SIZES" ;;
  *) echo "MODE must be train|probe|summary|summary_off"; exit 1 ;;
esac
