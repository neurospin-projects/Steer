#!/bin/bash
# Exp06 on the local H100: build M1 candidates A/B/C, audit, sheets, random AlexNet,
# geometric shortcuts, supervised references. Usage (from Program/):
#   bash steer_v2/exp06_m1_deformation/run_local.sh
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=${PY:-general_env/bin/python3}
E=steer_v2/exp06_m1_deformation
DS=icml_outputs/exp06_m1_deformation/datasets
U2C=icml_outputs/jeanzay/datasets/tri15_u2C; [ -d icml_outputs/datasets/tri15_u2C ] && U2C=icml_outputs/datasets/tri15_u2C
LOG=icml_outputs/logs/exp06_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOG"
# 1) datasets (refuses to overwrite)
for c in A B C; do [ -f $DS/m1$c/metadata.json ] || $PY $E/generate.py --cand $c --m2-src $U2C --workers 12 > "$LOG/gen_$c.log" 2>&1 & done; wait
# 2) audit (+ the original dataset as reference) and visual sheets
for c in A B C; do $PY $E/audit.py --data $DS/m1$c --tag $c --m2-ref $U2C > "$LOG/audit_$c.log" 2>&1; done
$PY $E/audit.py --data CoMM/data/tri15_corr00 --tag original > "$LOG/audit_orig.log" 2>&1
$PY $E/sheets.py --out icml_outputs/exp06_m1_deformation/sheets --seed 31337 > "$LOG/sheets.log" 2>&1
# 3) random frozen AlexNet, exp01 protocol: 1-shot (5 seeds x 10 draws) and full supervision
for c in A B C; do
  ( $PY steer_v2/exp01_random_frozen/run.py --data-dir "$PWD/$DS/m1$c" --phase exp06 --tag random_alexnet_1shot_$c > "$LOG/random1_$c.log" 2>&1
    $PY steer_v2/exp01_random_frozen/run.py --data-dir "$PWD/$DS/m1$c" --phase exp06 --tag random_alexnet_full_$c --k-shot 0 --draws 42 > "$LOG/random0_$c.log" 2>&1 ) &
done; wait
# 4) geometric / pixel shortcuts
for c in A B C; do $PY $E/geom_baselines.py --data $DS/m1$c --tag $c > "$LOG/geom_$c.log" 2>&1 & done; wait
# 5) supervised AlexNet / ResNet-18, R and U1, trained clean or with the SSL aug; 3 candidates in parallel
for c in A B C; do (
  for T in U1 R; do for ARCH in alexnet resnet18; do for AUG in simclr none; do
    $PY $E/supervised.py --data $DS/m1$c --tag $c --arch $ARCH --train-aug $AUG --target $T > "$LOG/sup_${c}_${T}_${ARCH}_${AUG}.log" 2>&1
  done; done; done
  for ARCH in alexnet resnet18; do
    $PY $E/supervised.py --data $DS/m1$c --tag $c --arch $ARCH --train-aug m1safe --target U1 > "$LOG/sup_${c}_U1_${ARCH}_m1safe.log" 2>&1
  done ) &
done; wait
$PY $E/summarize.py > "$LOG/summary.log" 2>&1
echo DONE > "$LOG/DONE"
