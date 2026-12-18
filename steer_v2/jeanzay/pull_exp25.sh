#!/bin/bash
# Run from NEUROSPIN: pulls Exp25 (15 and 5 preferences per step) probes (no feats) / audits / summaries, checkpoint JSONs, logs.
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp25.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*/feats/***' --include='exp25_gradient_routing/***' \
  --include='checkpoints/' --include='checkpoints/exp25_*/' --include='checkpoints/exp25_*/*.json' \
  --include='checkpoints/exp14_cond_d9600p5_*/' --include='checkpoints/exp14_cond_d9600p5_*/*.json' \
  --include='checkpoints/exp24_cond_d9600fullp5_*/' --include='checkpoints/exp24_cond_d9600fullp5_*/*.json' \
  --include='logs/' --include='logs/v2_exp25*' --include='logs/preflight_exp25*' --include='logs/exp25*_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
