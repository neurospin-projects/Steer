#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp28.sh
# Pulls the Exp28 diagnostics JSONs, the recovered Exp27 probe, and their logs (no weights).
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --include='exp28_steer_v2_reference/***' --include='exp27_exclusive_routing/***' \
  --include='logs/' --include='logs/v2_exp28*' --include='logs/v2_exp27_probe_fix*' --include='logs/exp28_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
