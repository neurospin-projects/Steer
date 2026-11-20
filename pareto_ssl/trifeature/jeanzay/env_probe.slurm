#!/bin/bash
# Diagnose why `import numpy` fails inside a batch job while working on the login
# node. Prints the interpreter the job actually gets, its sys.path, and the venv's
# own config. Costs ~1 minute; no training.
#
# Submit:  sbatch pareto_ssl/trifeature/jeanzay/env_probe.slurm
#          PYMODULE= sbatch ...      # to test without loading any python module
#SBATCH --job-name=env_probe
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=00:05:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err

# deliberately NOT set -e: we want every probe to run even if one fails
echo "=== host / shell ==="
hostname; echo "shell=$0"; echo "SCRATCH=${SCRATCH:-<UNSET>}"

echo ""
echo "=== before module purge ==="
echo "which python : $(command -v python || echo none)"
echo "which python3: $(command -v python3 || echo none)"
echo "PYTHONPATH   = ${PYTHONPATH:-<unset>}"
echo "PYTHONHOME   = ${PYTHONHOME:-<unset>}"
echo "CONDA_PREFIX = ${CONDA_PREFIX:-<unset>}"

module purge
PYMODULE=${PYMODULE-}
if [ -n "$PYMODULE" ]; then
    echo ""
    echo "=== module load $PYMODULE ==="
    module load "$PYMODULE" && echo "  loaded OK" || echo "  FAILED -- name is wrong or unavailable"
fi
echo "after purge/load, which python: $(command -v python || echo none)"

echo ""
echo "=== venv on disk ==="
ls -la "$SCRATCH/env_jeanzay/bin/" 2>/dev/null | grep -E 'python|activate'
echo "--- pyvenv.cfg:"
cat "$SCRATCH/env_jeanzay/pyvenv.cfg" 2>/dev/null || echo "  MISSING pyvenv.cfg"
echo "--- site-packages numpy present on disk?"
ls -d "$SCRATCH/env_jeanzay"/lib*/python3.*/site-packages/numpy 2>/dev/null || echo "  no numpy dir found"

echo ""
echo "=== after activate ==="
source "$SCRATCH/env_jeanzay/bin/activate"
echo "activate exit status = $?"
echo "VIRTUAL_ENV = ${VIRTUAL_ENV:-<unset>}"
echo "which python = $(command -v python || echo none)"
python -c "import sys; print('executable:', sys.executable); print('prefix:', sys.prefix); print('base_prefix:', sys.base_prefix); print('sys.path:'); [print('   ', p) for p in sys.path]" 2>&1
echo "--- imports:"
python -c "import numpy; print('numpy', numpy.__version__)" 2>&1 | tail -3
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | tail -3

echo ""
echo "=== the exact failing invocation, reproduced ==="
cd "$SCRATCH/equiv_baseline" 2>/dev/null && { echo "cwd=$(pwd)"; python -c "import numpy; print('numpy from equiv_baseline cwd:', numpy.__version__)" 2>&1 | tail -3; } || echo "  $SCRATCH/equiv_baseline not present"
echo ""
echo "=== DONE ==="
