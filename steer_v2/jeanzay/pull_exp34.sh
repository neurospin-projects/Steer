#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp34.sh
# results + logs (specialist checkpoints are NOT pulled; add them with --include if needed)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='exp34_specialists/checkpoints/***' --include='exp34_specialists/***' --include='logs/' --include='logs/v2_exp34*' \
  --include='logs/exp34_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
