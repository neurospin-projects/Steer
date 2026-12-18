#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp30.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --include='exp30_synthetic_comparison/' --include='exp30_synthetic_comparison/*_fixed/***' \
  --include='exp30_synthetic_comparison/*_diagnostics/***' --include='exp30_synthetic_comparison/*_readout/***' \
  --include='exp30_synthetic_comparison/checkpoints/' --include='exp30_synthetic_comparison/checkpoints/*/' --include='exp30_synthetic_comparison/checkpoints/*/manifest.json' \
  --include='checkpoints/' --include='checkpoints/exp29_*/' --include='checkpoints/exp29_*/*.json' \
  --include='logs/' --include='logs/v2_exp30*' --include='logs/exp30_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
