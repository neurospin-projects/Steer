#!/bin/bash
# STEER_EXP50 on real data. One GPU per run: checks, training, evaluation. Tasks: 0 humor A, 1 humor B, 2 MOSEI multitask A, 3 MOSEI multitask B (time limits are set by submit_steer_exp50mb.sh).
# Exp39 B took 110 min (humor) and 417 min (MOSEI multitask); B adds the penalties. Resubmitting continues an interrupted training (saved every 5 % of the epochs) and skips finished evaluations.
#SBATCH --job-name=s50mb
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=04:30:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs" V1_CKPT_ROOT="$SCRATCH/icml_v2/v1_ckpts/multibench"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
export MB_DATA_CATALOG="$SCRATCH/icml_v2/mb_catalog_jz_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"
bash "$SCRATCH/icml_v2/steer_v2/jeanzay/mb_catalog_jz.sh" > "$MB_DATA_CATALOG" || exit 1
cd "$STEER_V1_ROOT" || exit 1
S="$SCRATCH/icml_v2/steer_v2"; O="$STEER_V2_OUT/steer_exp50mb/eval"; DS=(humor humor mosei_multitask mosei_multitask); CF=(A B A B); d=${DS[$SLURM_ARRAY_TASK_ID]}; c=${CF[$SLURM_ARRAY_TASK_ID]}; mkdir -p "$O"
# guard, during checks and training only: if nothing new is printed for 30 min (UR-FUNNY) or 75 min (MOSEI, which prints every 21-32 min) (frozen disk), this task cancels itself and frees the GPU
QMAX=30; [ "$d" = mosei_multitask ] && QMAX=75
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge $((QMAX * 2)) ] && { echo "GUARD: silent for $QMAX min, task cancelled $(date)"; scancel "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
timeout -k 30 600 python "$S/steer_exp50/verify50mb.py" --dataset "$d" || { echo "checks failed, or the start froze for 10 min"; exit 1; }
python "$S/steer_exp50/train50mb.py" --dataset "$d" --config "$c" --workers 8 || exit 1
kill $GUARD 2>/dev/null      # evaluations may be silent for longer
F=0; have() { compgen -G "$O/$1/${d}__$2__s42$3.json" > /dev/null; }; M=V2_s50$c; A="--dataset $d --seed 42"
have encoder $M || python "$S/exp33_real_world_audit/encoder_diag.py" $A --model $M --out "$O/encoder" || F=1
have dep $M || python "$S/exp35_club_strength/real35.py" $A --model $M --out "$O/dep" || F=1
python "$S/exp33_real_world_audit/downstream.py" $A --model $M --out "$O/downstream" --blocks landscape,transfer --jobs 16 || F=1
have diag $M || python "$S/exp34_real_specialists/diagnostics34.py" $A --model $M --out "$O/diag" --jobs 16 || F=1
[ $c = A ] && { have diag V2_e39B || python "$S/exp34_real_specialists/diagnostics34.py" $A --model V2_e39B --out "$O/diag" --jobs 16 || F=1; }      # the reference has no such evaluation yet
rm -f "$MB_DATA_CATALOG"; echo "FINISHED steer_exp50mb $d $c failures=$F $(date)"; exit $F
