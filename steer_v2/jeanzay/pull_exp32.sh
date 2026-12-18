#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp32.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --include='exp32_adapter_strength_and_interference/***' --include='logs/' --include='logs/v2_exp32*' --include='logs/exp32_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
