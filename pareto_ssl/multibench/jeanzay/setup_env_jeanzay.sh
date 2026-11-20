#!/bin/bash
# Install MultiBench dependencies into the shared env_jeanzay environment.
#
# Assumes env_jeanzay already exists (created by pareto_ssl/mmimdb/jeanzay/setup_env_jeanzay.sh).
# Run this on a Jean-Zay LOGIN NODE:
#   cd $SCRATCH/pareto_ssl_multibench/pareto_ssl/multibench/jeanzay
#   bash setup_env_jeanzay.sh

set -e

ENV_DIR="$SCRATCH/env_jeanzay"

if [ ! -d "$ENV_DIR" ]; then
  echo "ERROR: $ENV_DIR not found."
  echo "Run pareto_ssl/mmimdb/jeanzay/setup_env_jeanzay.sh first to create the base environment."
  exit 1
fi

export PIP_CACHE_DIR="$SCRATCH/pip_cache"
export TMPDIR="$SCRATCH/tmp"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

source "$ENV_DIR/bin/activate"

echo "=== Installing MultiBench extra dependencies into $ENV_DIR ==="
pip install gdown h5py sentence-transformers tensorboard

echo ""
echo "=== Done. Activate with: source $ENV_DIR/bin/activate ==="
