#!/bin/bash
# Run from NEUROSPIN: pulls Exp24 probes (no feats) / pair identity / summary, checkpoint JSONs and logs (no weights).
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp24.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*/feats/***' --include='exp24_cond_mined_positives/***' \
  --include='checkpoints/' --include='checkpoints/exp24_*/' --include='checkpoints/exp24_*/*.json' \
  --include='logs/' --include='logs/v2_exp24*' --include='logs/preflight_exp24*' --include='logs/exp24_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
