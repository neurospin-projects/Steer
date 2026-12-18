#!/bin/bash
# Run from NEUROSPIN: pulls Exp22 probes (no feats) / diagnosis / summary, checkpoint JSONs and logs (no weights).
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp22.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*/feats/***' --include='exp22_mined_positives/***' \
  --include='checkpoints/' --include='checkpoints/exp22_*/' --include='checkpoints/exp22_*/*.json' \
  --include='logs/' --include='logs/v2_exp22*' --include='logs/preflight_exp22*' --include='logs/exp22_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
