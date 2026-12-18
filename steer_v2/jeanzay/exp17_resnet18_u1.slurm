#!/bin/bash
# STEER V2 Exp17 test 2: the Exp12 U1-objective diagnostic with ResNet-18. Submitted by submit_exp17.sh.
#   MODE=train    array 0..5  : fixed U1 preference (current U1 NT-Xent + CLUB, no LoRA), encoder resnet18 | alexnet x seeds 42-44
#   MODE=probe    array 0..11 : task i probes run i/2 at best (even) / final (odd), probe.py --exp exp17 (Exp09 protocol)
#   MODE=summary  single      : diagnose_u1.py (random AlexNet + ResNet-18, Exp08 fixed U1, both Exp17 arms) then analyze_resnet.py
#SBATCH --job-name=v2_exp17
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
RUNS=()
for enc in resnet18 alexnet; do for s in 42 43 44; do RUNS+=("$enc $s"); done; done
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp17_resnet18_u1"
case "$MODE" in
  train)
    read -r ENC S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp17 fixed U1 $ENC s$S on $(hostname)"
    python $E/train.py --exp exp17 --arm fixed --lam U1 --encoder "$ENC" --seed "$S" ;;
  probe)
    read -r ENC S <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 2))]}"
    W=$([ $((SLURM_ARRAY_TASK_ID % 2)) = 0 ] && echo best || echo final)
    N="exp17_fixed_${ENC}_U1_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python $E/probe.py --exp exp17 --ckpt "$CK/$N" --which "$W" --date "$EXP17_DATE" ;;
  summary)
    python steer_v2/exp12_u1_objective/diagnose_u1.py --exp exp17 --date "$EXP17_DATE" --ckpts "$CK" --arms random fixed_U1 \
      --random-arch alexnet resnet18 --extra alexnet=exp17_fixed_alexnet_U1 resnet18=exp17_fixed_resnet18_U1
    python steer_v2/exp17_resnet18_u1/analyze_resnet.py --probes "$O/${EXP17_DATE}_probes" \
      --ref-probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" --diag "$O/${EXP17_DATE}_diagnosis" \
      --random "$O/20261212_random_probes" --out "$O/${EXP17_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
