#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp37.sh   (results, configs, train logs, logs; no weights / targets)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*.pth' --exclude='*.pt' --exclude='*.npz' \
  --include='exp37_unique_objectives/***' --include='checkpoints/' --include='checkpoints/exp37_*/' --include='checkpoints/exp37_*/*.json' \
  --include='logs/' --include='logs/v2_exp37*' --include='logs/exp37_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
