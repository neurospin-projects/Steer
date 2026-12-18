#!/bin/bash
# STEER V2 Exp14b: the 9,600-pair arm at 2x / 4x optimiser updates (same 200-epoch schedule). Submitted by submit_exp14b.sh.
#   MODE=train    array 0..5  : d9600u2 (4,800 pairs / epoch) x seeds 42-44 | d9600u4 (9,600 pairs / epoch) x seeds 42-44;
#                               everything else exactly as Exp14 B: B_all, PaLoRA, 200 epochs, --cwes --diag, milestones 25/50/100/150
#   MODE=probe    array 0..47 : run i/8 at best | cwes | final | ep025 | ep050 | ep100 | ep150 | cwes with probes on 9,600 labels
#   MODE=summary  single      : pair_identity.py on the new runs, then analyze_datascale.py --decisions exp14b
#                               (with the Exp14 A / B probes and pair identities as references)
#SBATCH --job-name=v2_exp14b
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
RUNS=()
for v in d9600u2 d9600u4; do for s in 42 43 44; do RUNS+=("$v $s"); done; done
declare -A SPE=([d9600u2]=4800 [d9600u4]=9600)
W8=(best cwes final ep025 ep050 ep100 ep150 cwesX)
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp14_datascale"
case "$MODE" in
  train)
    read -r V S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp14b $V (${SPE[$V]} pairs / epoch) s$S on $(hostname)"
    python $E/train.py --exp exp14 --arm cond --schedule palora --placement all --epochs 200 --cwes --diag \
      --save-epochs 25 50 100 150 --variant "$V" --seed "$S" --extra-train "$XD" --samples-per-epoch "${SPE[$V]}" ;;
  probe)
    read -r V S <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 8))]}"
    W=${W8[$((SLURM_ARRAY_TASK_ID % 8))]}
    N="exp14_cond_${V}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    if [ "$W" = cwesX ]; then python $E/probe.py --exp exp14 --ckpt "$CK/$N" --which cwes --probe-train expanded --date "$EXP14B_DATE"
    else python $E/probe.py --exp exp14 --ckpt "$CK/$N" --which "$W" --date "$EXP14B_DATE"; fi ;;
  summary)
    python $X/pair_identity.py --ckpts $(for v in d9600u2 d9600u4; do for s in 42 43 44; do echo "$CK/exp14_cond_${v}_s$s"; done; done) \
      --which ep050 best cwes final --out "$O/${EXP14B_DATE}_pair_identity_exp14b.json"
    python $X/analyze_datascale.py --decisions exp14b --root "$STEER_V2_OUT" --probes "$O/${EXP14_DATE}_probes" "$O/${EXP14B_DATE}_probes" \
      --pairs "$O/${EXP14_DATE}_pair_identity.json" "$O/${EXP14B_DATE}_pair_identity_exp14b.json" --out "$O/${EXP14B_DATE}_summary_exp14b" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
