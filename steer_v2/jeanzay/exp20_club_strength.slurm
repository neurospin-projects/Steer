#!/bin/bash
# STEER V2 Exp20: weight of the U1 CLUB uniqueness penalty, X in {0, 1, 1.5} (X = 0.5 = existing references). Submitted by submit_exp20.sh.
#   MODE=train    array 0..17 : fixed U1 | fixed C  x  X = 0 | 1 | 1.5  x  seeds 42-44 (Exp08 settings, 100 epochs)
#                 array 18..26: conditional B_all, Exp14 9,600-pair recipe (PaLoRA, 200 epochs, cwes), X = 0 | 1 | 1.5 x seeds
#   MODE=probe    array 0..35 : the 27 new runs + re-probes of the X = 0.5 references (exp08 fixed U1 / C best, exp14 d9600 cwes),
#                               probe.py --exp exp20 (adds the u1-head-only read-out)
#   MODE=summary  single      : analyze_club.py
#SBATCH --job-name=v2_exp20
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
E=steer_v2/exp08_steer_preference
XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp20_club_strength"
RUNS=()                                   # "arm lam X seed"
for l in U1 C; do for x in 0 1 1.5; do for s in 42 43 44; do RUNS+=("fixed $l $x $s"); done; done; done
for x in 0 1 1.5; do for s in 42 43 44; do RUNS+=("cond - $x $s"); done; done
PROBES=()                                 # "checkpoint which"
for r in "${RUNS[@]}"; do read -r A L X S <<< "$r"
  if [ "$A" = fixed ]; then PROBES+=("exp20_fixed_club${X}_${L}_s$S best"); else PROBES+=("exp20_cond_d9600club${X}_s$S cwes"); fi; done
for s in 42 43 44; do PROBES+=("exp08_fixed_U1_s$s best" "exp08_fixed_C_s$s best" "exp14_cond_d9600_s$s cwes"); done
case "$MODE" in
  train)
    read -r A L X S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp20 $A $L club_u1=$X s$S on $(hostname)"
    if [ "$A" = fixed ]; then python $E/train.py --exp exp20 --arm fixed --lam "$L" --club-u1 "$X" --seed "$S"
    else python $E/train.py --exp exp20 --arm cond --schedule palora --placement all --epochs 200 --cwes --variant "d9600club$X" \
           --extra-train "$XD" --samples-per-epoch 2400 --club-u1 "$X" --seed "$S"; fi ;;
  probe)
    read -r N W <<< "${PROBES[$SLURM_ARRAY_TASK_ID]}"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python $E/probe.py --exp exp20 --ckpt "$CK/$N" --which "$W" --date "$EXP20_DATE" ;;
  summary)
    python steer_v2/exp20_club_strength/analyze_club.py --probes "$O/${EXP20_DATE}_probes" --ckpts "$CK" --out "$O/${EXP20_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
