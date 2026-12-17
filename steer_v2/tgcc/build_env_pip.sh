#!/bin/bash
# Plan B environment (as on Jean-Zay): an ISOLATED venv with pip torch 2.6.0 (+cu124 libraries bundled) and our stack,
# built from the offline wheelhouse. Only the INTERPRETER comes from TGCC (python3/3.11.4); none of its site-packages.
# Run on the LOGIN node:  cd /ccc/work/cont003/gen13800/baroudch/STEER/repo && STEER_CLUSTER=tgcc bash steer_v2/tgcc/build_env_pip.sh
set -e
source "$(dirname "$0")/../cluster/cluster_env.sh"
ENV="$STEER_BASE/envs/steer_pip"; WH="$STEER_BASE/wheelhouse_torch26"
[ -d "$WH" ] || { echo "missing $WH -- run push_to_tgcc.sh envpip on rosette first"; exit 1; }
module purge >/dev/null 2>&1
module load flavor/buildcompiler/gcc/11 flavor/buildmpi/openmpi flavor/python3/cuda-12.2 gnu/11 mpi/openmpi/4 python3/3.11.4   # interpreter only (no pytorch module)
[ -e "$ENV" ] || python3 -m venv "$ENV"
module purge >/dev/null 2>&1; unset PYTHONPATH LD_LIBRARY_PATH                                         # isolation from the module stack
source "$ENV/bin/activate"
python -c "import sys; print('venv python', sys.version.split()[0], sys.prefix)"
python -m pip install --no-index --find-links "$WH" --upgrade pip 2>/dev/null || true
python -m pip install --no-index --find-links "$WH" torch==2.6.0 torchvision==0.21.0 "numpy<2" scipy "scikit-learn<1.7" pandas matplotlib \
  pyyaml pillow tensorboard typing_extensions einops tqdm joblib six
python -m pip freeze > "$STEER_BASE/envs/steer_pip_freeze_$(date +%Y%m%d).txt"
python - <<'PY'
import torch, numpy, sklearn, sys
print("torch", torch.__version__, "cuda build", torch.version.cuda, "from", torch.__file__)
assert "steer_pip" in torch.__file__, "torch is NOT the venv's own copy"
print("arch list includes sm_70:", "sm_70" in torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else "n/a (no GPU here)")
print("numpy", numpy.__version__, "sklearn", sklearn.__version__)
PY
echo "steer_pip ready: $ENV   (select it with STEER_ENV_KIND=pip, the default in cluster/tgcc.env)"
