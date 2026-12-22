#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp43.sh   (results, TensorBoard, train logs + logs; no weights)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*.pth' --exclude='*.pt' --include='exp43_disentangle/***' --include='checkpoints/' \
  --include='checkpoints/exp29_fixed_exp43A_*/***' --include='checkpoints/exp43_*/***' \
  --include='logs/' --include='logs/v2_exp43*' --include='logs/exp43_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
