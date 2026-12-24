#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_steer_exp50_heads.sh   (evaluation JSONs, TensorBoard, logs; no weights)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*.pth' --exclude='*.pt' --exclude='*.tmp' --include='steer_exp50_heads/***' --include='checkpoints/' --include='checkpoints/steer_exp50_heads*/' --include='checkpoints/steer_exp50_heads*/*.json' \
  --include='logs/' --include='logs/s50_heads*' --include='logs/steer_exp50_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
