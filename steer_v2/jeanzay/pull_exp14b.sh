#!/bin/bash
# Run from NEUROSPIN: pulls Exp14b probes (no feats), pair identities, summary, the 6 checkpoint JSONs and logs (no weights).
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp14b.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --exclude='exp14_datascale/dataset/***' --exclude='exp14_datascale/sealed_final_eval/***' \
  --include='exp14_datascale/***' --include='checkpoints/' --include='checkpoints/exp14_cond_d9600u*/' --include='checkpoints/exp14_cond_d9600u*/*.json' \
  --include='logs/' --include='logs/v2_exp14b*' --include='logs/preflight_exp14b*' --include='logs/exp14b_jobids.txt' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
