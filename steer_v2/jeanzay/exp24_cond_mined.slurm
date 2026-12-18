#!/bin/bash
# STEER V2 Exp24: conditional B_all with full-set mined U1 positives, Exp14 9,600-pair B recipe. Submitted by submit_exp24.sh.
#   MODE=train    array 0..2  : seeds 42-44 (exp24_cond_d9600full_s*)
#   MODE=probe    array 0..11 : run i/4 at best | cwes | final | cwes with probes on 9,600 labels (probe.py --exp exp24 = Exp14 protocol + u1 head)
#   MODE=summary  single      : pair_identity.py (memorisation check) then analyze_datascale.py --decisions exp24 (vs Exp14 B)
#SBATCH --job-name=v2_exp24
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=05:00:00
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
X=steer_v2/exp14_datascale
XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp24_cond_mined_positives"
SEEDS=(42 43 44); W4=(best cwes final cwesX)
case "$MODE" in
  train)
    S=${SEEDS[$SLURM_ARRAY_TASK_ID]}
    echo "train exp24 cond d9600full s$S on $(hostname)"
    python $E/train.py --exp exp24 --arm cond --schedule palora --placement all --epochs 200 --cwes --variant d9600full \
      --extra-train "$XD" --samples-per-epoch 2400 --u1-loss mined --mine-mode full --nn-weight 1.0 --seed "$S" ;;
  probe)
    S=${SEEDS[$((SLURM_ARRAY_TASK_ID / 4))]}; W=${W4[$((SLURM_ARRAY_TASK_ID % 4))]}
    N="exp24_cond_d9600full_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    if [ "$W" = cwesX ]; then python $E/probe.py --exp exp24 --ckpt "$CK/$N" --which cwes --probe-train expanded --date "$EXP24_DATE"
    else python $E/probe.py --exp exp24 --ckpt "$CK/$N" --which "$W" --date "$EXP24_DATE"; fi ;;
  summary)
    python $X/pair_identity.py --ckpts $(for s in 42 43 44; do echo "$CK/exp24_cond_d9600full_s$s"; done) --which best cwes final \
      --out "$O/${EXP24_DATE}_pair_identity.json"
    python $X/analyze_datascale.py --decisions exp24 --root "$STEER_V2_OUT" \
      --probes "$STEER_V2_OUT/exp14_datascale/${EXP14_DATE}_probes" "$O/${EXP24_DATE}_probes" \
      --pairs "$STEER_V2_OUT/exp14_datascale/${EXP14_DATE}_pair_identity.json" "$O/${EXP24_DATE}_pair_identity.json" --out "$O/${EXP24_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
