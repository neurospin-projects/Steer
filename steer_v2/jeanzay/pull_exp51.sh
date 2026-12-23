#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp51.sh   (evaluation JSONs, TensorBoard, logs; no weights)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*.pth' --exclude='*.pt' --include='exp51_shared_variance/***' --include='checkpoints/' --include='checkpoints/exp51_*/' --include='checkpoints/exp51_*/*.json' \
  --include='logs/' --include='logs/v2_exp51*' --include='logs/exp51_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
