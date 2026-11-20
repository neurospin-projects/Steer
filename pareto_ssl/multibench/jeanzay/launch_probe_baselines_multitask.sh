#!/bin/bash
# Probe every lambda-blind baseline on the 7-label MOSEI build.
# Skips methods whose mosei checkpoints do not exist, so it is safe to re-run.
#
# Usage:
#   bash launch_probe_baselines_multitask.sh
#   METHODS="comm factorcl" SEEDS="42 43 44" bash launch_probe_baselines_multitask.sh
#   METHODS=factorcl RUN_TAG=_pd7_official bash launch_probe_baselines_multitask.sh
set -e
METHODS=${METHODS:-"comm gmc factorcl"}
RUN_TAG=${RUN_TAG:-}
SAVE_Z_DIR=${SAVE_Z_DIR:-}
PROBE_FIT=${PROBE_FIT:-valid}
SEEDS=${SEEDS:-"42 43 44 45 46"}
APPROACH=${APPROACH:-2}
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
n=0; skip=0
for M in $METHODS; do
  for S in $SEEDS; do
    D="$SCRATCH/Output/multibench/mosei/approach${APPROACH}/${M}_filmnone${RUN_TAG}_base_seed${S}"
    if ! ls "$D"/*.pth >/dev/null 2>&1; then
        echo "  skip (no checkpoints): $M s$S"; skip=$((skip+1)); continue
    fi
    echo "  submit: ${M}${RUN_TAG} s$S"
    METHOD=$M SEED=$S APPROACH=$APPROACH RUN_TAG="$RUN_TAG" SAVE_Z_DIR="$SAVE_Z_DIR" PROBE_FIT="$PROBE_FIT" \
      sbatch --job-name="mtbase_${M}${RUN_TAG}_s${S}" "$SCRIPT_DIR/probe_baselines_multitask.slurm"
    n=$((n+1))
  done
done
echo ""
echo "  submitted $n, skipped $skip"
echo "  results: \$SCRATCH/Output/probe/multibench/mosei_multitask/approach${APPROACH}/<method>_..._seed<S>/<task>/probe_matched.json"
