#!/bin/bash
# EXP56 confirmation. Array index = 3 x (seed - 43) + 0 P, 1 A1, 2 54E. One GPU per run: checks, training, steering evaluation, downstream evaluation. Resubmitting continues and skips what is finished.
#SBATCH --job-name=e56
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:15:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"
module purge
R="$SCRATCH/icml_v2"; export STEER_V1_ROOT="$R/v1_snapshot" STEER_V2_OUT="$R/icml_outputs" V1_CKPT_ROOT="$R/v1_ckpts/multibench"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
t=$SLURM_ARRAY_TASK_ID; CF=(P A1 54E); c=${CF[$((t % 3))]}; s=$((43 + t / 3)); S="$R/steer_v2"; P="$S/steer_exp50"; LR="$S/steer_exp50_lr"; F=0; K="$STEER_V2_OUT/checkpoints"; X="$STEER_V2_OUT/steer_exp50"; mkdir -p "$X/eval" "$X/eval_edges"
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_$t"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 60 ] && { echo "GUARD: silent for 30 min, task cancelled $(date)"; scancel "${SLURM_ARRAY_JOB_ID}_$t"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
die() { echo "$1"; exit 1; }

A=steer_exp50_lr_A1_s$s
if [ "$c" = 54E ]; then
  N=steer_exp50_54E_s$s; W="$K/$N"
  for i in $(seq 80); do [ -f "$K/$A/snapshots/ep040/DONE" ] && break; echo "waiting for the epoch-30 state of A1, seed $s"; sleep 30; done
  [ -f "$K/$A/state_ep030.pt" ] && [ -f "$K/$A/snapshots/ep040/DONE" ] || die "A1 of seed $s has not passed epoch 40"
  timeout -k 30 600 python "$S/steer_exp54/verify54.py" || die "checks failed, or the start froze for 10 min"
  OMP_NUM_THREADS=8 python "$S/steer_exp54/train54.py" --config 54E --seed "$s" --workers 20 || exit 1
else
  O=steer_exp50_lr_${c}_s$s; timeout -k 30 900 python "$LR/verify50f.py" --seeds "$s" || die "checks failed, or the start froze"
  timeout -k 30 600 python "$S/exp56_confirmation/verify56.py" --seed "$s" || die "the data stream is not reproducible"
  for u in 30 200; do OMP_NUM_THREADS=8 python "$LR/train50f.py" --config "$c" --seed "$s" --until $u --workers 20 || exit 1; done
  W="$K/$O/snapshots/ep200"; N=$O
  if [ "$c" = A1 ]; then N=steer_exp50_A1_s$s; mkdir -p "$K/$N"; cp "$W/"* "$K/$O/train_log.json" "$K/$N/" || exit 1; W="$K/$N"; fi
fi
kill $GUARD 2>/dev/null

# downstream evaluation (Exp55 pipeline), one folder per run
D="$STEER_V2_OUT/exp56/${c}_s$s"; mkdir -p "$D"
[ -f "$D/features/${c}_s$s/audit.json" ] || python "$S/exp55_downstream/extract55.py" --name "${c}_s$s" --ck "$W" --seed "$s" --out "$D" --workers 16 || F=1
for g in cvrep labrep full labels cvlow norm mlp cvrepmore; do OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$S/exp55_downstream/run55.py" --root "$D" --stage $g --models "${c}_s$s" --n-jobs 24 || F=1; done
# steering diagnostics of Exp54
if [ "$c" = P ]; then ( cd "$LR" && python measure50f.py --run "$N" --epochs 0 30 100 200 --n-jobs 22 --workers 16 ) || F=1
else
  [ -f "$X/eval/$N.json" ] || python "$P/eval50.py" --run "$N" --out "$X/eval" --n-jobs 22 || F=1
  [ -f "$X/eval_edges/$N.json" ] || python "$S/steer_exp54/eval54.py" --run "$N" --out "$X/eval_edges" --n-jobs 22 || F=1
fi
echo "FINISHED exp56 $c seed $s failures=$F $(date)"; exit $F
