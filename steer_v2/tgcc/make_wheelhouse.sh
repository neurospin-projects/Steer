#!/bin/bash
# Only if TGCC login nodes cannot reach PyPI. Run on NEUROSPIN with the Python version the TGCC module provides, e.g. 3.10:
#   bash steer_v2/tgcc/make_wheelhouse.sh 3.10  &&  rsync -a /tmp/steer_wheelhouse/ tgcc:/ccc/work/cont003/neurospi/baroudch/STEER/wheelhouse/
set -e
PV="${1:?python version of the TGCC module, e.g. 3.10}"
W=/tmp/steer_wheelhouse; mkdir -p $W
python3 -m pip download --dest $W --only-binary=:all: --platform manylinux2014_x86_64 --python-version "$PV" \
  "numpy<2" scipy "scikit-learn<1.7" pandas matplotlib pyyaml pillow tensorboard typing_extensions einops tqdm joblib
echo "wheels in $W ($(ls $W | wc -l) files); torch/torchvision come from the TGCC pytorch module"
