#!/bin/bash
# Build a clean venv for STEER V2 on Jean-Zay (login node, ~10 min). Replaces the damaged env_jeanzay.
#   cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/build_env_steer.sh
# Plain /usr/bin/python3 (module trees are not mounted on H100 compute nodes); ~/.local is ignored.
# torch 2.6.0 = the local version Exp07 ran with (pip wheel bundles its own CUDA 12.4).
set -e
export PYTHONNOUSERSITE=1
ENV="${STEER_ENV:-$SCRATCH/env_steer}"
[ -e "$ENV" ] && { echo "$ENV already exists -- remove it or set STEER_ENV to another path"; exit 1; }
/usr/bin/python3 -m venv "$ENV"
source "$ENV/bin/activate"
python -m pip install --no-cache-dir --upgrade pip "setuptools<81" wheel
python -m pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0
python -m pip install --no-cache-dir numpy scipy "scikit-learn<1.7" pandas matplotlib pyyaml pillow tensorboard typing_extensions
python -c "import torch, torchvision, sklearn, yaml, PIL, numpy, pandas, matplotlib; from torch.utils.tensorboard import SummaryWriter; print('env OK  python', __import__('sys').version.split()[0], ' torch', torch.__version__, ' sklearn', sklearn.__version__)"
echo "built $ENV"
