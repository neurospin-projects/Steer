#!/bin/bash
# Exp05: the exp03 battery applied to M1 = (R, U1) of the original tri15_corr00.
# Random frozen AlexNet on M1 is not rerun: exp01 (1-shot) and exp02 (1-shot + full) already used
# this exact data, protocol, seeds and draws.
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=${PY:-general_env/bin/python3}
DATA=CoMM/data/tri15_corr00
LOG=icml_outputs/logs/exp05_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOG"
$PY steer_v2/exp05_m1_audit/m1_checks.py > "$LOG/checks.log" 2>&1
$PY steer_v2/exp03_texture_redesign/pixel_baselines.py --data "$DATA" --tag orig_M1 --mod M1 --tasks share,unique1 --phase exp05 > "$LOG/pixel.log" 2>&1
S=steer_v2/exp03_texture_redesign/supervised.py
for T in R U1; do for ARCH in resnet18 alexnet; do for AUG in simclr none; do
  $PY $S --phase exp05 --data "$DATA" --tag orig --arch $ARCH --train-aug $AUG --mod M1 --target $T > "$LOG/sup_${T}_${ARCH}_${AUG}.log" 2>&1
done; done; done
echo DONE > "$LOG/DONE"
