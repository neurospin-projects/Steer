#!/bin/bash
# Exp04 on the local H100. Usage (from Program/): bash steer_v2/exp04_shape_visibility/run_local.sh
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1   # shared server: avoid BLAS thread contention
PY=${PY:-general_env/bin/python3}
DS=icml_outputs/datasets
LOG=icml_outputs/logs/exp04_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOG"
[ -f $DS/exp04_shapevis_D/metadata.json ] || $PY steer_v2/exp04_shape_visibility/render_variants.py > "$LOG/render.log" 2>&1
# 1) random frozen AlexNet, exp01 protocol, the four configs in parallel
for c in A B C D; do
  $PY steer_v2/exp01_random_frozen/run.py --data-dir "$PWD/$DS/exp04_shapevis_$c" --device cuda --phase exp04 --tag random_alexnet_1shot_$c > "$LOG/random_$c.log" 2>&1 &
done
wait
# 2) supervised AlexNet (simclr aug, 3 seeds): texture from M2, shape from M2, shape from M1
S=steer_v2/exp03_texture_redesign/supervised.py
for c in A B C; do $PY $S --phase exp04 --data "$DS/exp04_shapevis_$c" --tag $c --arch alexnet --train-aug simclr > "$LOG/sup_tex_$c.log" 2>&1; done
for c in A B C D; do $PY $S --phase exp04 --data "$DS/exp04_shapevis_$c" --tag $c --arch alexnet --train-aug simclr --mod M2 --target R > "$LOG/sup_shapeM2_$c.log" 2>&1; done
for c in A C; do $PY $S --phase exp04 --data "$DS/exp04_shapevis_$c" --tag $c --arch alexnet --train-aug simclr --mod M1 --target R > "$LOG/sup_shapeM1_$c.log" 2>&1; done
echo "EXP04 DONE" > "$LOG/DONE"
