#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp44.sh   (results, TensorBoard, logs; no weights)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*.pth' --exclude='*.pt' --include='exp44_club_reliable/***' --include='checkpoints/' \
  --include='checkpoints/exp44_*/***' --include='logs/' --include='logs/v2_exp44*' --include='logs/exp44_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
