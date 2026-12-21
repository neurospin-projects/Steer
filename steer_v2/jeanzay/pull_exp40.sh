#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp40.sh   (results, train logs + logs; no weights)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*.pth' --exclude='*.pt' --include='exp40_41/***' --include='checkpoints/' --include='checkpoints/exp40_*/***' --include='checkpoints/exp29_cond_eq*/***' --include='checkpoints/exp41_*/***' \
  --include='logs/' --include='logs/v2_exp40*' --include='logs/exp40_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
