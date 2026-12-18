#!/bin/bash
# STEER V2 Exp08: does STEER steer its encoder? Submitted by submit_exp08.sh, never by hand.
#   MODE=train   array 0-26 : one training run per task (RUNS below)
#   MODE=probe   array 0-53 : task i probes RUNS[i/2] at checkpoint best (even) / final (odd)
#   MODE=summary single     : tables + figures (analyze.py -> <date>_summary_v2probes, analyze_budget.py -> <date>_summary_budget)
# Probes use protocol v2 (label-budget curves) and write <date>_probes_v2; v1 outputs are never overwritten.
#SBATCH --job-name=v2_exp08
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
export PYTHONNOUSERSITE=1   # never let ~/.local site-packages leak into the venv
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
E=steer_v2/exp08_steer_preference
# cond first (longest), then preference-off, then the 7 fixed preferences
RUNS=()
for s in 42 43 44; do RUNS+=("cond - $s"); done
for s in 42 43 44; do RUNS+=("off - $s"); done
for l in R U1 U2 C RU1 RU2 U1U2; do for s in 42 43 44; do RUNS+=("fixed $l $s"); done; done
ckname() { [ "$1" = fixed ] && echo "exp08_fixed_$2_s$3" || echo "exp08_$1_s$3"; }
case "$MODE" in
  train)
    read -r ARM LAM SEED <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train $ARM $LAM $SEED on $(hostname)"
    if [ "$ARM" = fixed ]; then python $E/train.py --arm fixed --lam "$LAM" --seed "$SEED"
    else python $E/train.py --arm "$ARM" --seed "$SEED"; fi ;;
  probe)
    read -r ARM LAM SEED <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 2))]}"
    W=$([ $((SLURM_ARRAY_TASK_ID % 2)) = 0 ] && echo best || echo final)
    CK="$STEER_V2_OUT/checkpoints/$(ckname $ARM $LAM $SEED)"
    [ -f "$CK/config.json" ] || { echo "SKIP: $CK has no config.json (training failed or incomplete)"; exit 0; }
    python $E/probe.py --ckpt "$CK" --which "$W" --date "$EXP08_DATE" --protocol v2 ;;
  summary)
    X="$STEER_V2_OUT/exp08_steer_preference_diagnosis"
    python $E/analyze.py --probes "$X/${EXP08_DATE}_probes_v2" --out "$X/${EXP08_DATE}_summary_v2probes" || echo "analyze.py failed"
    python $E/analyze_budget.py --probes "$X/${EXP08_DATE}_probes_v2" --out "$X/${EXP08_DATE}_summary_budget" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
