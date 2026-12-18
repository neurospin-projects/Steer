#!/bin/bash
# Run from NEUROSPIN: pulls Exp26 probes (no feats) / diagnosis / summary, checkpoint JSONs and logs (no weights).
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp26.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*/feats/***' --include='exp26_unified_u1/***' \
  --include='checkpoints/' --include='checkpoints/exp26_*/' --include='checkpoints/exp26_*/*.json' \
  --include='logs/' --include='logs/v2_exp26*' --include='logs/preflight_exp26*' --include='logs/exp26_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
