#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp29.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*/feats/***' --include='exp29_steer_v2_ablations/***' \
  --include='checkpoints/' --include='checkpoints/exp29_*/' --include='checkpoints/exp29_*/*.json' \
  --include='logs/' --include='logs/v2_exp29*' --include='logs/preflight_exp29*' --include='logs/exp29_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
