#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp31.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --include='exp31_real_world/***' --exclude='exp31_real_world/checkpoints/**/*.pth' \
  --include='logs/' --include='logs/v2_exp31*' --include='logs/exp31_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
