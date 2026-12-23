#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp47b.sh   (evaluation JSONs, TensorBoard, logs; no weights)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*.pth' --exclude='*.pt' --include='exp47b_bottleneck/***' --include='checkpoints/' --include='checkpoints/exp47b_*/' --include='checkpoints/exp47b_*/*.json' \
  --include='logs/' --include='logs/v2_exp47b*' --include='logs/exp47b_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
