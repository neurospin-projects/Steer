#!/bin/bash
# Exp07 on the local H100. Usage (from Program/):
#   bash steer_v2/exp07_final_benchmark/run_local.sh            # everything
#   PHASES="1 2 3" bash steer_v2/exp07_final_benchmark/run_local.sh   # a subset
# Logs: icml_outputs/logs/exp07_<time>/ (nothing is printed to the terminal).
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=${PY:-general_env/bin/python3}
E=steer_v2/exp07_final_benchmark
DS=icml_outputs/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C
SEEDS=${SEEDS:-"42 43 44"}
PHASES=${PHASES:-"1 2 3 4 5 6"}
LOG=icml_outputs/logs/exp07_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOG"; echo "logs: $LOG"
has() { [[ " $PHASES " == *" $1 "* ]]; }
# 1) dataset + audit
if has 1; then
  [ -f $DS/metadata.json ] || $PY $E/build_dataset.py --workers 16 > "$LOG/build.log" 2>&1
  $PY $E/audit_pairs.py --data $DS > "$LOG/audit.log" 2>&1
fi
# 2) augmentation compatibility: supervised probes from scratch, 3 lanes in parallel
if has 2; then
  S="$PY steer_v2/exp06_m1_deformation/supervised.py --phase exp07 --data $DS --tag final"
  ( for T in "M1 U1" "M1 R"; do set -- $T; for A in simclr none; do $S --mod $1 --target $2 --arch alexnet --train-aug $A > "$LOG/sup_$1_$2_alexnet_$A.log" 2>&1; done; done
    $S --mod M2 --target U1 --arch alexnet --train-aug simclr > "$LOG/sup_M2_U1_alexnet_simclr.log" 2>&1 ) &
  ( for T in "M2 U2" "M2 R"; do set -- $T; for A in simclr none; do $S --mod $1 --target $2 --arch alexnet --train-aug $A > "$LOG/sup_$1_$2_alexnet_$A.log" 2>&1; done; done
    $S --mod M1 --target U2 --arch alexnet --train-aug simclr > "$LOG/sup_M1_U2_alexnet_simclr.log" 2>&1 ) &
  ( for T in "M1 U1" "M1 R" "M2 U2" "M2 R"; do set -- $T; $S --mod $1 --target $2 --arch resnet18 --train-aug simclr > "$LOG/sup_$1_$2_resnet18_simclr.log" 2>&1; done ) &
  wait
fi
# 3) random frozen AlexNet: 5 init seeds x 10 draws, one-shot + full
if has 3; then
  $PY $E/probe_encoders.py --data $DS --model random --tag random_alexnet --seeds 42,43,44,45,46 > "$LOG/probe_random.log" 2>&1
fi
# 4) SSL baselines: 3 arms x seeds, one lane per arm
if has 4; then
  for ARM in simclr clip steer_fixed; do
    ( for s in $SEEDS; do [ -f icml_outputs/checkpoints/exp07_${ARM}_s$s/enc_m1.pth ] || $PY $E/ssl_train.py --data $DS --arm $ARM --seed $s > "$LOG/ssl_${ARM}_s$s.log" 2>&1; done ) &
  done
  wait
fi
# 5) probe every trained model with the identical protocol
if has 5; then
  for ARM in simclr clip steer_fixed; do for s in $SEEDS; do
    $PY $E/probe_encoders.py --data $DS --model ckpt --ckpt icml_outputs/checkpoints/exp07_${ARM}_s$s --tag ${ARM}_s$s --seeds $s > "$LOG/probe_${ARM}_s$s.log" 2>&1
  done; done
fi
# 6) tables and figures
if has 6; then $PY $E/summarize.py > "$LOG/summary.log" 2>&1; fi
echo DONE > "$LOG/DONE"
