#!/bin/bash
# One training of Exp53 or Exp58 per task (evaluation runs on Neurospin from the pulled weights). Submitted by submit_exp5358.sh: RUNS = comma-separated list "exp:dataset:config:sampling", one per array index; REF_humor / REF_mosei_multitask = shared reference (Stage B only).
# Resubmitting continues an interrupted run from its last saved state (every 5 % of the epochs).
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
export MB_DATA_CATALOG="$SCRATCH/icml_v2/mb_catalog_jz_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"; bash "$SCRATCH/icml_v2/steer_v2/jeanzay/mb_catalog_jz.sh" > "$MB_DATA_CATALOG" || exit 1; trap 'rm -f "$MB_DATA_CATALOG"' EXIT
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r X d c s <<< "${A[$SLURM_ARRAY_TASK_ID]}"; r="REF_$d"; cd "$SCRATCH/icml_v2/steer_v2/exp53_realdata" || exit 1; echo "run: $X $d $c $s seed ${SEED:-42}"
timeout -k 30 900 python validate53.py --dataset "$d" --quick > "$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.checks" 2>&1 && timeout -k 30 600 python check53.py --dataset "$d" >> "$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.checks" 2>&1 || { echo "CHECKS FAILED"; exit 1; }
echo "checks passed $(date)"; REFARG=; case $c in vision|text|joint) REFARG="--reference ${!r}";; esac
if [[ " CoMM FactorCL SimCLR " == *" $c "* ]]; then python ../exp58_realdata_steer/base58.py --dataset "$d" --method "$c" --sampling "$s" --seed "${SEED:-42}"; else python train53.py --exp "$X" --dataset "$d" --config "$c" --sampling "$s" --seed "${SEED:-42}" $REFARG; fi; F=$?; echo "FINISHED $X $d $c $s failures=$F $(date)"; exit $F
