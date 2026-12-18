#!/bin/bash
# Run from NEUROSPIN: pulls Exp18 probes (no feats) / diagnosis / summary, checkpoint JSONs and logs (no weights).
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp18.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*/feats/***' --include='exp18_u1_positives/***' \
  --include='checkpoints/' --include='checkpoints/exp18_*/' --include='checkpoints/exp18_*/*.json' \
  --include='logs/' --include='logs/v2_exp18*' --include='logs/preflight_exp18*' --include='logs/exp18_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
