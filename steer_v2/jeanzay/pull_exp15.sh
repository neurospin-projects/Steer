#!/bin/bash
# Run from NEUROSPIN: pulls the Exp15 supervised results and logs (not the datasets).
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp15.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='exp15_color_u1/datasets/***' --include='exp15_color_u1/***' \
  --include='logs/' --include='logs/v2_exp15*' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
