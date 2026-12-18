#!/bin/bash
# Run from NEUROSPIN: pulls Exp27 probes (no feats) / pair identity / summary, checkpoint JSONs and logs (no weights).
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp27.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*/feats/***' --include='exp27_exclusive_routing/***' \
  --include='checkpoints/' --include='checkpoints/exp27_*/' --include='checkpoints/exp27_*/*.json' \
  --include='logs/' --include='logs/v2_exp27*' --include='logs/preflight_exp27*' --include='logs/exp27_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
