#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp38.sh   (results, train logs, configs, logs; no weights)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*.pth' --exclude='*.pt' \
  --include='exp38_residual_pathway/***' --include='checkpoints/' --include='checkpoints/exp38_*/' --include='checkpoints/exp38_*/*.json' \
  --include='logs/' --include='logs/v2_exp38*' --include='logs/exp38_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
