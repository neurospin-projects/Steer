#!/bin/bash
# Body of one Trifeature job on TGCC (one V100 node, 36 cores), called by msub.sh:  run_trifeature.sh steer_exp50_A | steer_exp50_B | exp51bal
# Same commands and settings as steer_exp50.slurm and exp51bal.slurm on Jean Zay; only the numbers of CPU workers differ. exp51bal is analysed on Neurospin after the pull (its reference runs are there).
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
S="$STEER_ROOT/steer_v2"; echo "started $1 on $(hostname) $(date)"
case "$1" in
steer_exp50_A|steer_exp50_B)
  c=${1##*_}; X="$STEER_V2_OUT/steer_exp50"; mkdir -p "$X/eval"
  timeout -k 30 900 python "$S/steer_exp50/verify50.py" || { echo "checks failed, or the start froze for 15 min"; exit 1; }
  OMP_NUM_THREADS=8 python "$S/steer_exp50/train50.py" --config "$c" --workers 24 || exit 1
  [ -f "$X/eval/steer_exp50_${c}_s42.json" ] || python "$S/steer_exp50/eval50.py" --run "steer_exp50_${c}_s42" --out "$X/eval" --n-jobs 32 || exit 1 ;;
exp51bal)
  X="$STEER_V2_OUT/exp51_shared_variance"; D="$S/exp51_shared_variance"; mkdir -p "$X/eval"; F=0
  timeout -k 30 1800 python "$D/train51bal.py" --verify || { echo "checks failed, or the start froze for 30 min"; exit 1; }
  python "$D/train51bal.py" --workers 24 || exit 1
  ev() { [ -f "$X/eval/$1.json" ] || python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$X/eval" --sigmas 0 --n-jobs 16; }
  two() { ev "exp51_bal_$1_s42" && ev "exp51_bal_$1_s42_at300"; }
  two gaussbal & P1=$!; two combobal & P2=$!; wait $P1 || F=1; wait $P2 || F=1
  python "$D/escape51.py" --runs exp51_bal_gaussbal_s42 exp51_bal_combobal_s42 --out "$X/eval/EXP51BAL_escape.json" || F=1
  [ $F = 0 ] || { echo "exp51bal: an evaluation failed"; exit 1; } ;;
*) echo "unknown job $1"; exit 1 ;;
esac
echo "FINISHED $1 $(date)"
