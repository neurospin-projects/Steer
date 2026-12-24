#!/bin/bash
# STEER_EXP50 C, D. One GPU per task. Tasks: 0 Trifeature C, 1 Trifeature D, 2 UR-FUNNY C, 3 MOSEI multitask C, 4 UR-FUNNY D, 5 MOSEI multitask D (time limits are set by submit_steer_exp50cd.sh).
# Checks, training from scratch with live validation, final evaluation, adaptive PCA with evaluation before / after. The C tasks also give the finished A and B models of the same data set their PCA evaluation (no training).
# Resubmitting continues an interrupted training (saved every 5 %) and skips finished evaluations.
#SBATCH --job-name=s50cd
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"
module purge
R="$SCRATCH/icml_v2"; export STEER_V1_ROOT="$R/v1_snapshot" STEER_V2_OUT="$R/icml_outputs" V1_CKPT_ROOT="$R/v1_ckpts/multibench"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
t=$SLURM_ARRAY_TASK_ID; DS=(tri tri humor mosei_multitask humor mosei_multitask); CF=(C D C C D D); d=${DS[$t]}; c=${CF[$t]}; S="$R/steer_v2"; P="$S/steer_exp50"; F=0
# guard, during checks and training only: if nothing new is printed for 30 min (frozen disk), this task cancels itself and frees the GPU
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_$t"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 60 ] && { echo "GUARD: silent for 30 min, task cancelled $(date)"; scancel "${SLURM_ARRAY_JOB_ID}_$t"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null; rm -f "$MB_DATA_CATALOG"' EXIT

if [ "$d" = tri ]; then
  X="$STEER_V2_OUT/steer_exp50"; K="$STEER_V2_OUT/checkpoints"; mkdir -p "$X/eval"
  ev() { [ -f "$X/eval/$1.json" ] || python "$P/eval50.py" --run "$1" --out "$X/eval" --n-jobs 22 || F=1; }
  pc() { [ -f "$K/${1}_pca/DONE" ] || python "$P/pca50c.py" --run "$1" --workers 16 || { F=1; return; }; ev "${1}_pcafull"; ev "${1}_pca"; }
  timeout -k 30 600 python "$P/verify50c.py" || { echo "checks failed, or the start froze for 10 min"; exit 1; }
  OMP_NUM_THREADS=8 python "$P/train50c.py" --config "$c" --workers 20 || exit 1
  kill $GUARD 2>/dev/null; ev "steer_exp50_${c}_s42"; pc "steer_exp50_${c}_s42"
  [ $c = C ] && for o in A B; do [ -f "$K/steer_exp50_${o}_s42/DONE" ] && pc "steer_exp50_${o}_s42"; done
  ( flock 9; python "$P/analyze50c.py" --dir "$X" --ck "$K" > "$LOG.tables.txt" 2>&1 || F=1 ) 9> "$X/.lock"
else
  export MB_DATA_CATALOG="$R/mb_catalog_jz_${SLURM_JOB_ID}_$t.json"; bash "$S/jeanzay/mb_catalog_jz.sh" > "$MB_DATA_CATALOG" || exit 1
  B="$STEER_V2_OUT/steer_exp50mb"; O="$B/eval"; A="--dataset $d --seed 42"; mkdir -p "$O"; have() { compgen -G "$O/$1/${d}__$2__s42$3.json" > /dev/null; }
  dep() { have dep "$1" || OMP_NUM_THREADS=5 python "$S/exp35_club_strength/real35.py" $A --model "$1" --out "$O/dep" ${2:+--points "$2"}; }
  diag() { have diag "$1" || python "$S/exp34_real_specialists/diagnostics34.py" $A --model "$1" --out "$O/diag" --jobs "$2"; }
  pc() { [ -f "$B/checkpoints/$d/steer_exp50mb_${1}_seed42_pca/DONE" ] || python "$P/pca50mbc.py" --dataset "$d" --config "$1" || { F=1; return; }
         dep "V2_s50${1}_pcafull" C,R,U1,U2 & q=$!; dep "V2_s50${1}_pca" C,R,U1,U2 || F=1; wait $q || F=1; for e in pcafull pca; do diag "V2_s50${1}_$e" 22 || F=1; done; }
  timeout -k 30 600 python "$P/verify50mbc.py" --dataset "$d" || { echo "checks failed, or the start froze for 10 min"; exit 1; }
  OMP_NUM_THREADS=4 python "$P/train50mbc.py" --dataset "$d" --config "$c" --workers 8 || exit 1
  kill $GUARD 2>/dev/null; M="V2_s50$c"
  { have encoder $M || OMP_NUM_THREADS=5 python "$S/exp33_real_world_audit/encoder_diag.py" $A --model $M --out "$O/encoder"; } & q1=$!; dep $M || F=1; wait $q1 || F=1
  python "$S/exp33_real_world_audit/downstream.py" $A --model $M --out "$O/downstream" --blocks landscape,transfer --jobs 22 || F=1; diag $M 22 || F=1; pc "$c"
  [ $c = C ] && for o in A B; do [ -f "$B/checkpoints/$d/steer_exp50mb_${o}_seed42/DONE" ] && pc "$o"; done
  ( flock 9; python "$P/analyze50mbc.py" --dir "$B" --ref "$STEER_V2_OUT/exp39_club_steering/20261220" > "$LOG.tables.txt" 2>&1 || true ) 9> "$B/.lock"
fi
echo "FINISHED steer_exp50cd $d $c failures=$F $(date)"; exit $F
