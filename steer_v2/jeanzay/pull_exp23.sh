#!/bin/bash
# Run from NEUROSPIN: pulls the Exp23 diagnostic outputs and logs.
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp23.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --include='exp23_r_memorisation/***' --include='logs/' --include='logs/v2_exp23*' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
