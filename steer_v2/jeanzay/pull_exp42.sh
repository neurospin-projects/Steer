#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp42.sh   (results, train logs + logs; no weights)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*.pth' --exclude='*.pt' --include='exp42_factorcl/***' --include='checkpoints/' --include='checkpoints/exp42_*/***' --include='checkpoints/exp29_cond_eq*/***' --include='checkpoints/exp41_*/***' \
  --include='logs/' --include='logs/v2_exp42*' --include='logs/exp42_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
