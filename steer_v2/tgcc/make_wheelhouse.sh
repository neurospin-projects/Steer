#!/bin/bash
# Only if TGCC login nodes cannot reach PyPI. Run on NEUROSPIN with the Python version the TGCC module provides, e.g. 3.10:
#   bash steer_v2/tgcc/make_wheelhouse.sh 3.11   (done 2026-12-17: 31 wheels; pushed by push_to_tgcc.sh env)
set -e
PV="${1:?python version of the TGCC module, e.g. 3.10}"
W=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/tgcc_wheelhouse_py$(echo $PV | tr -d .); mkdir -p $W
python3 -m pip download --dest $W --only-binary=:all: --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 --python-version "$PV" --implementation cp \
  "numpy<2" six scipy "scikit-learn<1.7" pandas matplotlib pyyaml pillow tensorboard typing_extensions einops tqdm joblib
echo "wheels in $W ($(ls $W | wc -l) files); torch/torchvision come from the TGCC pytorch module"
