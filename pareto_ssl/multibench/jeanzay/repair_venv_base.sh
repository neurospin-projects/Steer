#!/bin/bash
# Re-point env_jeanzay at a live Python 3.9 WITHOUT reinstalling anything.
#
# WHY: the venv was built on /gpfslocalsup/pub/anaconda-py3/2021.05 (via the
# python/3.9.12 module). IDRIS has since removed /gpfslocalsup, so
#   env_jeanzay/bin/python3.9 -> <deleted path>
# is a dangling symlink. A broken symlink is not executable, so PATH lookup skips
# it and silently falls through to /usr/bin/python: `activate` exits 0, VIRTUAL_ENV
# is set, and yet sys.prefix is /usr and every import fails. The python/3.9.12
# module is dead too -- its hook sources the same missing conda.sh.
#
# The 137 installed packages are untouched on lustre, so only the interpreter
# reference needs fixing. cp39 wheels are ABI-compatible across 3.9.x patch
# releases, which is why pointing at the system 3.9 preserves the environment.
#
# Run on a Jean-Zay LOGIN NODE:
#   bash pareto_ssl/multibench/jeanzay/repair_venv_base.sh
#   PYBIN=/path/to/python3.9 bash ...     # to choose the interpreter explicitly
#
# Reversible: pyvenv.cfg is backed up, and the old symlink target is printed.

set -e

ENV_DIR="${ENV_DIR:-$SCRATCH/env_jeanzay}"
[ -d "$ENV_DIR" ] || { echo "ERROR: $ENV_DIR not found"; exit 1; }

echo "=== current state ==="
echo "  bin/python3.9 -> $(readlink "$ENV_DIR/bin/python3.9" 2>/dev/null || echo '<not a symlink>')"
if [ -x "$ENV_DIR/bin/python3.9" ]; then
    echo "  that target IS executable -- the venv may already be healthy"
else
    echo "  that target is NOT executable (dangling) -- this is the fault"
fi
echo "--- pyvenv.cfg:"; sed 's/^/    /' "$ENV_DIR/pyvenv.cfg"

# ── pick a live 3.9 interpreter ───────────────────────────────────────────────
if [ -z "$PYBIN" ]; then
    for c in /usr/bin/python3.9 /usr/bin/python3; do
        if [ -x "$c" ] && "$c" -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,9) else 1)' 2>/dev/null; then
            PYBIN="$c"; break
        fi
    done
fi
[ -n "$PYBIN" ] || { echo "ERROR: no working python3.9 found. Pass PYBIN=/path/to/python3.9"; exit 1; }
# Must be 3.9: the installed wheels are cp39 and will not import on 3.10+.
"$PYBIN" -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,9) else 1)' \
    || { echo "ERROR: $PYBIN is $("$PYBIN" --version 2>&1), not 3.9 -- wheels are cp39"; exit 1; }
PYVER="$("$PYBIN" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"
PYHOME="$(dirname "$(readlink -f "$PYBIN")")"
echo ""
echo "=== repointing to $PYBIN ($PYVER), home=$PYHOME ==="

cp -a "$ENV_DIR/pyvenv.cfg" "$ENV_DIR/pyvenv.cfg.bak.$(date +%Y%m%d_%H%M%S)"
ln -sfn "$PYBIN" "$ENV_DIR/bin/python3.9"
ln -sfn python3.9 "$ENV_DIR/bin/python3"
ln -sfn python3.9 "$ENV_DIR/bin/python"
cat > "$ENV_DIR/pyvenv.cfg" <<CFG
home = ${PYHOME}
include-system-site-packages = false
version = ${PYVER}
CFG
echo "  bin/python3.9 -> $(readlink "$ENV_DIR/bin/python3.9")"
echo "--- new pyvenv.cfg:"; sed 's/^/    /' "$ENV_DIR/pyvenv.cfg"

# ── verify ────────────────────────────────────────────────────────────────────
echo ""
echo "=== verifying (fresh shell, so activate is really exercised) ==="
env -i HOME="$HOME" PATH=/usr/bin:/bin bash -lc "
set -e
source '$ENV_DIR/bin/activate'
python - <<'PY'
import sys
print('  executable :', sys.executable)
print('  prefix     :', sys.prefix)
print('  base_prefix:', sys.base_prefix)
assert sys.prefix != sys.base_prefix, 'FAILED: still not inside the venv'
import numpy, sklearn, scipy, cvxpy
print('  numpy', numpy.__version__, '| sklearn', sklearn.__version__, '| cvxpy', cvxpy.__version__)
import torch, torch._utils
print('  torch', torch.__version__)
PY
"
echo ""
echo "NOTE: torch.cuda.is_available() is not checked here -- login nodes have no GPU."
echo "      env_probe.slurm checks it on a compute node."
echo ""
echo "=== DONE ==="
