#!/bin/bash
# Re-probe every existing trifeature decomp_R run under a chosen readout.
# Skips directories that do not exist, so it is safe to re-run as more arms finish.
#
# Usage:
#   bash launch_reprobe_trifeature.sh                     # readout=dim, corr00, both arms
#   READOUT=amp bash launch_reprobe_trifeature.sh         # amplitude readout
#   ARMS="enc" SEEDS="42 43 44" bash launch_reprobe_trifeature.sh
set -e

READOUT=${READOUT:-dim}
CORR=${CORR:-00}
ARMS=${ARMS:-"enc proj"}
SEEDS=${SEEDS:-"42 43 44 45 46"}
LCS=${LCS:-"0 1"}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$SCRATCH/pareto_ssl_multibench"
n=0; skipped=0
for M in $ARMS; do
  for LC in $LCS; do
    for S in $SEEDS; do
      METHOD="simclr_simplex_${M}_decomp_R"
      D="$ROOT/pareto_ssl/results_corr_sweep/_parts/corr${CORR}_${METHOD}_s${S}_lc${LC}"
      if [ ! -d "$D/$METHOD" ]; then
          echo "  skip (no run): corr${CORR} ${M} lc${LC} s${S}"; skipped=$((skipped+1)); continue
      fi
      echo "  submit: corr${CORR} ${M} lc${LC} s${S} readout=${READOUT}"
      CORR=$CORR SEED=$S METHOD=$METHOD LAM_CLUB=$LC READOUT=$READOUT \
        sbatch --job-name="rp${READOUT}_${M}_lc${LC}_s${S}" "$SCRIPT_DIR/reprobe_trifeature.slurm"
      n=$((n+1))
    done
  done
done
echo ""
echo "  submitted $n job(s), skipped $skipped"
echo "  logs  : \$SCRATCH/Output/logs/rp${READOUT}_*"
echo "  output: <run>/results_readout_${READOUT}.json"
