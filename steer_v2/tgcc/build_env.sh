#!/bin/bash
# Build the STEER environment on TGCC (LOGIN node; no GPU needed). Reuses the TGCC PyTorch module (--system-site-packages)
# and installs only what is missing into a venv in WORK. Caches go to scratch, never HOME.
#   cd /ccc/work/cont003/gen13800/baroudch/STEER/repo && STEER_CLUSTER=tgcc bash steer_v2/tgcc/build_env.sh
set -e
source "$(dirname "$0")/../cluster/cluster_env.sh"
ENV="$STEER_BASE/envs/steer"
module purge >/dev/null 2>&1; module load $STEER_MODULES
echo "modules: $STEER_MODULES  -> python $(python3 -c 'import sys;print(sys.version.split()[0])')"
[ -e "$ENV" ] || python3 -m venv --system-site-packages "$ENV"
source "$ENV/bin/activate"
NEED="numpy scipy sklearn pandas matplotlib yaml PIL tensorboard typing_extensions einops tqdm joblib torchvision"
missing=$(python - <<PY
import importlib
need = "$NEED".split()
pkg = {"sklearn": "scikit-learn<1.7", "yaml": "pyyaml", "PIL": "pillow", "numpy": "numpy<2"}
print(" ".join(pkg.get(m, m) for m in need if importlib.util.find_spec(m) is None))
PY
)
echo "missing: ${missing:-none}"
if [ -n "$missing" ]; then
  if [ -d "$STEER_BASE/wheelhouse" ]; then          # no outbound network: wheels built on neurospin (make_wheelhouse.sh)
    python -m pip install --no-index --find-links "$STEER_BASE/wheelhouse" $missing
  else
    python -m pip install $missing
  fi
fi
python -m pip freeze > "$STEER_BASE/envs/steer_freeze_$(date +%Y%m%d).txt"
python "$STEER_ROOT/steer_v2/tgcc/verify_env.py" --no-gpu
echo "environment ready: $ENV"
