#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp35.sh   (results + logs; no checkpoints)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='exp35_club/checkpoints/***' --exclude='exp35_club/*/smoke/ckpt/***' --include='exp35_club/***' \
  --include='logs/' --include='logs/v2_exp35*' --include='logs/exp35_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
