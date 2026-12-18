#!/bin/bash
# STEER V2 Exp22: label-free residual-profile U1 positives (fixed-preference models, Exp18/19 recipe). Submitted by submit_exp22.sh.
#   MODE=train    array 0..29 : mine-mode batch | full | mutual | fullsub | oracle  x  fixed U1 | fixed C  x  seeds 42-44
#                               (oracle = LABEL control at the per-seed precision of the batch miner: s42 0.62, s43 0.35, s44 0.59)
#   MODE=probe    array 0..29 : best checkpoint, probe.py --exp exp22 (encoder, fused heads, u1 head alone; both test sets)
#   MODE=summary  single      : diagnose_u1.py, analyze_hardneg.py --exp22, info_analysis.py (information lower bounds etc.)
#SBATCH --job-name=v2_exp22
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
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp22_mined_positives"
declare -A OP=([42]=0.62 [43]=0.35 [44]=0.59)
RUNS=()
for mm in batch full mutual fullsub oracle; do for l in U1 C; do for s in 42 43 44; do RUNS+=("$mm $l $s"); done; done; done
case "$MODE" in
  train)
    read -r MM LAM S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    X=(); [ "$MM" = oracle ] && X=(--oracle-prec "${OP[$S]}")
    echo "train exp22 $MM fixed $LAM s$S on $(hostname)"
    python $E/train.py --exp exp22 --arm fixed --lam "$LAM" --seed "$S" --u1-loss mined --mine-mode "$MM" --nn-weight 1.0 "${X[@]}" ;;
  probe)
    read -r MM LAM S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    N="exp22_fixed_${MM}_${LAM}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python $E/probe.py --exp exp22 --ckpt "$CK/$N" --which best --date "$EXP22_DATE" ;;
  summary)
    LAB=(bat full mut sub orm); MMS=(batch full mutual fullsub oracle)
    EX=(U1_or1=exp19_fixed_oracle_a1_U1 C_or1=exp19_fixed_oracle_a1_C); VA=(); MO=(orig_U1=exp08_fixed_U1 orig_C=exp08_fixed_C or1_U1=exp19_fixed_oracle_a1_U1 or1_C=exp19_fixed_oracle_a1_C)
    for i in 0 1 2 3 4; do
      EX+=("U1_${LAB[$i]}=exp22_fixed_${MMS[$i]}_U1" "C_${LAB[$i]}=exp22_fixed_${MMS[$i]}_C"); VA+=("${LAB[$i]}=exp22_fixed_${MMS[$i]}")
      MO+=("${LAB[$i]}_U1=exp22_fixed_${MMS[$i]}_U1" "${LAB[$i]}_C=exp22_fixed_${MMS[$i]}_C")
    done
    python steer_v2/exp12_u1_objective/diagnose_u1.py --exp exp22 --date "$EXP22_DATE" --ckpts "$CK" --arms fixed_U1 fixed_C --extra "${EX[@]}"
    python steer_v2/exp13_u1_hard_negatives/analyze_hardneg.py --exp22 --variants "${VA[@]}" or1=exp19_fixed_oracle_a1 \
      --probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" "$STEER_V2_OUT/exp19_u1_oracle_positives/${EXP19_DATE}_probes" "$O/${EXP22_DATE}_probes" \
      --diag "$O/${EXP22_DATE}_diagnosis" --ckpts "$CK" --out "$O/${EXP22_DATE}_summary"
    python steer_v2/exp22_mined_positives/info_analysis.py --ckpts "$CK" --models "${MO[@]}" --out "$O/${EXP22_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
