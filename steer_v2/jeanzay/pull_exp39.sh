#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp39.sh   (results, train logs + logs; no weights)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='*.pth' --exclude='*.pt' --include='exp34_specialists/' --include='exp34_specialists/checkpoints/' --include='exp34_specialists/checkpoints/humor/***' --include='exp39_club_steering/***' \
  --include='logs/' --include='logs/v2_exp39*' --include='logs/exp39_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
