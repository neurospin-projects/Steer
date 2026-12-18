#!/bin/bash
# Run from NEUROSPIN: pulls Exp17 probes / diagnosis / summary, the 6 checkpoint configs + logs (not the weights).
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp17.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*/feats/***' --include='exp17_resnet18_u1/***' \
  --include='checkpoints/' --include='checkpoints/exp17_*/' --include='checkpoints/exp17_*/config.json' --include='checkpoints/exp17_*/*.json' \
  --include='logs/' --include='logs/v2_exp17*' --include='logs/preflight_exp17*' --include='logs/exp17_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
