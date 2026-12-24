#!/bin/bash
# Exp51 compactness extension, from Exp51BAL B (A: continued unchanged, B: + compactness on u1 and u2). One GPU: checks, both configurations together, adaptive PCA, 6 evaluations two at a time, probes along the spectrum.
# Estimated 8-14 min (from the measured times of Exp51BAL and of the four-head PCA). The job cancels itself if it prints nothing for 10 min.
#SBATCH --job-name=v2_exp51cpt
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:25:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
S="$SCRATCH/icml_v2/steer_v2"; X="$STEER_V2_OUT/exp51_shared_variance"; mkdir -p "$X/eval"; D="$S/exp51_shared_variance"
# guard: if nothing new is printed for 10 min (frozen disk), the job cancels itself and frees the GPU
echo "started on $(hostname) $(date)"
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 20 ] && { echo "GUARD: silent for 10 min, job cancelled $(date)"; scancel "$SLURM_JOB_ID"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
python "$D/train51cpt.py" --verify || exit 1
python "$D/train51cpt.py" --workers 22 || exit 1
python "$D/pca51all.py" --sources contA contB --workers 22 || exit 1
ev() { if [ ! -f "$X/eval/$1.json" ]; then python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$X/eval" --sigmas 0 --n-jobs 11; fi; }
seq_() { for r in "$@"; do ev "$r" || return 1; done; }
F=0; seq_ exp51_cpt_control_s42 exp51_pca4_contA_full_s42 exp51_pca4_contA_adaptive_s42 & P1=$!; seq_ exp51_cpt_compact_s42 exp51_pca4_contB_full_s42 exp51_pca4_contB_adaptive_s42 & P2=$!; wait $P1 || F=1; wait $P2 || F=1
FULL="exp51_pca4_combobal_full_s42 exp51_pca4_contA_full_s42 exp51_pca4_contB_full_s42"
python "$D/escape51.py" --runs $FULL ${FULL//_full_/_adaptive_} --out "$X/eval/EXP51CPT_escape.json" || F=1
python "$D/bands51.py" --runs $FULL --out "$X/eval/EXP51CPT_bands.json" || F=1
[ $F = 0 ] && { python "$D/analyze51cpt.py" --dir "$X" --ck "$STEER_V2_OUT/checkpoints" > /dev/null || F=1; }
echo "FINISHED exp51cpt failures=$F"; exit $F
