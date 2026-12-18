#!/bin/bash
# Run from NEUROSPIN: pulls Exp19 probes (no feats) / diagnosis / summary, checkpoint JSONs and logs (no weights).
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp19.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*/feats/***' --include='exp19_u1_oracle_positives/***' \
  --include='checkpoints/' --include='checkpoints/exp19_*/' --include='checkpoints/exp19_*/*.json' \
  --include='logs/' --include='logs/v2_exp19*' --include='logs/preflight_exp19*' --include='logs/exp19_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
