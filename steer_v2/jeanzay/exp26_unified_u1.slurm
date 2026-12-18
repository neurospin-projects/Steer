#!/bin/bash
# STEER V2 Exp26: one U1 contrastive objective (mineonly | unified | unifiedconf) vs the current two-term form (Exp22 `full`,
# reused), fixed U1 / fixed C, Exp22 recipe (2,400 pairs, 100 epochs, full-set partners). Submitted by submit_exp26.sh.
#   MODE=train    array 0..17 : form x fixed U1 | fixed C x seeds 42-44
#   MODE=probe    array 0..17 : best checkpoint, probe.py --exp exp26 (encoder, fused heads, u1 / r1 / u2 heads; both test sets)
#   MODE=summary  single      : U1-term gradient conflict audit (current + new forms), diagnose_u1, analyze_hardneg --exp26, information bounds
#SBATCH --job-name=v2_exp26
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
E=steer_v2/exp08_steer_preference
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp26_unified_u1"
FORMS=(mineonly unified unifiedconf); LAB=(mo uni unc)
RUNS=(); for f in 0 1 2; do for l in U1 C; do for s in 42 43 44; do RUNS+=("$f $l $s"); done; done; done
case "$MODE" in
  train)
    read -r F LAM S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp26 ${FORMS[$F]} fixed $LAM s$S on $(hostname)"
    python $E/train.py --exp exp26 --arm fixed --lam "$LAM" --seed "$S" --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form "${FORMS[$F]}" ;;
  probe)
    read -r F LAM S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    N="exp26_fixed_${FORMS[$F]}_${LAM}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python $E/probe.py --exp exp26 --ckpt "$CK/$N" --which best --date "$EXP26_DATE" ;;
  summary)
    AUD=(); for l in U1 C; do for s in 42 43 44; do AUD+=("exp22_fixed_full_${l}_s$s"); for f in 0 1 2; do AUD+=("exp26_fixed_${FORMS[$f]}_${l}_s$s"); done; done; done
    python steer_v2/exp26_unified_u1/audit_u1_terms.py --ckpts "$CK" --runs "${AUD[@]}" --out "$O/${EXP26_DATE}_u1_term_audit"
    EX=(U1_A=exp22_fixed_full_U1 C_A=exp22_fixed_full_C); VA=(A=exp22_fixed_full); MO=(orig_U1=exp08_fixed_U1 orig_C=exp08_fixed_C A_U1=exp22_fixed_full_U1 A_C=exp22_fixed_full_C)
    for f in 0 1 2; do
      EX+=("U1_${LAB[$f]}=exp26_fixed_${FORMS[$f]}_U1" "C_${LAB[$f]}=exp26_fixed_${FORMS[$f]}_C"); VA+=("${LAB[$f]}=exp26_fixed_${FORMS[$f]}")
      MO+=("${LAB[$f]}_U1=exp26_fixed_${FORMS[$f]}_U1" "${LAB[$f]}_C=exp26_fixed_${FORMS[$f]}_C")
    done
    python steer_v2/exp12_u1_objective/diagnose_u1.py --exp exp26 --date "$EXP26_DATE" --ckpts "$CK" --arms fixed_U1 fixed_C --extra "${EX[@]}"
    python steer_v2/exp13_u1_hard_negatives/analyze_hardneg.py --exp26 --variants "${VA[@]}" or1=exp19_fixed_oracle_a1 \
      --probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" "$STEER_V2_OUT/exp22_mined_positives/${EXP22_DATE}_probes" \
               "$STEER_V2_OUT/exp19_u1_oracle_positives/${EXP19_DATE}_probes" "$O/${EXP26_DATE}_probes" \
      --diag "$O/${EXP26_DATE}_diagnosis" --ckpts "$CK" --out "$O/${EXP26_DATE}_summary"
    python steer_v2/exp22_mined_positives/info_analysis.py --ckpts "$CK" --models "${MO[@]}" --out "$O/${EXP26_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
