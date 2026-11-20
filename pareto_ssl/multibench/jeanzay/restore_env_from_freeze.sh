#!/bin/bash
# Build (or rebuild) this project's Python environment to an exact recorded state.
#
# WHY THIS EXISTS: env_jeanzay is SHARED between this project and the
# morphometric y-aware (brain MRI) project. On 2026-08-28 that project was
# pip-installed into it, which added 60 packages, downgraded numpy
# 2.0.2 -> 1.26.4 and pytorch-lightning 2.5.2 -> 2.1.3, and left torch damaged
# ("No module named 'torch._utils'"), killing the MOSEI runs. Installing either
# project into this env can break the other — restore from a freeze when it does.
#
# The nightly backup cron saves a pip freeze to
# jeanzay_backup/env/requirements_jeanzay_<date>.txt, so any past state is
# recoverable exactly. Aug 27 2026 is the last state known to run this project.
#
# Run on a Jean-Zay LOGIN NODE (needs internet):
#   REQ=$SCRATCH/requirements_jeanzay_20260827.txt bash restore_env_from_freeze.sh
#
# Optional:
#   ENV_DIR=...  target venv (default $SCRATCH/env_jeanzay — the name every launcher
#                already uses)
#   PYBIN=...    interpreter to build with. Default: resolved from the "Python
#                X.Y.Z" line the cron appends to the freeze file.
set -e

REQ="${REQ:?set REQ to the requirements_jeanzay_<date>.txt to restore}"
ENV_DIR="${ENV_DIR:-$SCRATCH/env_jeanzay}"
[ -f "$REQ" ] || { echo "ERROR: $REQ not found"; exit 1; }

# The cron appends "Python X.Y.Z" to the freeze. pip cannot parse that line, so
# strip it out — and use it to pick the interpreter, so the rebuild matches.
# The cron used to write a bare "Python X.Y.Z"; it now writes "# Python X.Y.Z".
# Accept both, else PYVER comes out empty and the venv gets built with whatever
# bare `python` resolves to on the login node (wrong minor -> wheels mismatch).
PYVER=$(grep -oE '^#?[[:space:]]*Python [0-9]+\.[0-9]+\.[0-9]+' "$REQ" | head -1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+')
CLEAN="$(mktemp)"; DROPPED="$(mktemp)"; trap 'rm -f "$CLEAN" "$DROPPED"' EXIT

# The freeze file is not a clean requirements file: the cron appends
# "Python X.Y.Z" and redirects stderr into it, so pip WARNING/ERROR lines land
# there too. Keep only real requirement specs; show whatever is discarded so a
# genuinely-needed line can never vanish silently.
grep -E '^[A-Za-z0-9][A-Za-z0-9._-]*[[:space:]]*(==|@|>=|<=|~=|!=)' "$REQ" > "$CLEAN" || true
grep -vE '^[A-Za-z0-9][A-Za-z0-9._-]*[[:space:]]*(==|@|>=|<=|~=|!=)' "$REQ" | grep -E '.' > "$DROPPED" || true
echo "=== target: $(grep -c . "$CLEAN") packages, python ${PYVER:-<unrecorded>} ==="
if [ -s "$DROPPED" ]; then echo "  non-requirement lines ignored:"; sed 's/^/    | /' "$DROPPED"; fi

if [ -z "$PYBIN" ] && [ -z "$PYVER" ]; then
    echo "ERROR: no Python version recorded in $REQ and no PYBIN given."
    echo "       Pass PYBIN=/path/to/pythonX.Y explicitly (module avail python)."
    exit 1
fi
if [ -z "$PYBIN" ]; then
    _mm="${PYVER%.*}"                       # 3.9.21 -> 3.9
    for c in "python${_mm}" "/usr/bin/python${_mm}"; do
        command -v "$c" >/dev/null 2>&1 && { PYBIN=$(command -v "$c"); break; }
    done
fi
[ -n "$PYBIN" ] || { echo "ERROR: no python${PYVER%.*} found. Try 'module avail python', load it, or pass PYBIN=/path/to/python${PYVER%.*}"; exit 1; }
echo "  interpreter: $PYBIN ($("$PYBIN" --version 2>&1))"

export PIP_CACHE_DIR="$SCRATCH/pip_cache"
export TMPDIR="$SCRATCH/tmp"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

# Move any existing env aside rather than deleting: if the build fails we still
# have the metadata describing what was installed.
if [ -e "$ENV_DIR" ]; then
    OLD="${ENV_DIR}.old.$(date +%Y%m%d_%H%M%S)"
    echo "=== Moving existing env aside -> $OLD ==="
    mv "$ENV_DIR" "$OLD"
fi

echo "=== Creating venv at $ENV_DIR ==="
"$PYBIN" -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python --version
pip install --upgrade pip

# torch/torchvision are pinned as +cu124 local versions, which exist only on the
# PyTorch index; everything else comes from PyPI. --extra-index-url covers both.
#
# --no-deps is deliberate and important. A pip freeze is ALREADY the complete
# transitive closure, so nothing is missing. Without it the resolver re-derives
# dependencies from current metadata and drags in packages the recorded env never
# had: salesforce-lavis==1.0.2 declares spacy, spacy is absent from the freeze,
# and building it on python 3.9 fails ("Failed to build 'spacy'"), aborting the
# whole install. --no-deps reproduces the recorded set exactly, which is the point.
echo "=== Installing pinned packages (--no-deps: the freeze is already the full closure) ==="
pip install --no-deps -r "$CLEAN" --extra-index-url https://download.pytorch.org/whl/cu124

# --no-deps skips pip's consistency check, so run it explicitly. Warnings about
# packages that were already inconsistent on Jean-Zay are expected and harmless.
echo ""
echo "=== pip check (informational) ==="
pip check || true

echo ""
echo "=== Verifying ==="
python -c "import torch, torch._utils, numpy, sklearn, scipy; print('torch', torch.__version__, '| numpy', numpy.__version__)"
echo ""
echo "=== Diff vs the target freeze (empty means exact) ==="
if diff <(pip freeze | sort) <(sort "$CLEAN"); then echo "  exact match"; else echo "  ^ differences above — usually harmless (pip/setuptools), check nothing pinned drifted"; fi
echo ""
echo "Done. The slurm templates activate \$SCRATCH/env_jeanzay, so nothing else to change."
