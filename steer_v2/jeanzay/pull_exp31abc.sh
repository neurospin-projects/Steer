#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_exp31abc.sh
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
rsync -az --prune-empty-dirs --itemize-changes --include='exp31a_quality_audit/***' --include='exp31b_gradient_interaction/***' --include='exp31c_backbone_lr/***' \
  --include='checkpoints/' --include='checkpoints/exp29_cond_unifullexcl_blr*/' --include='checkpoints/exp29_cond_unifullexcl_blr*/*.json' \
  --include='logs/' --include='logs/v2_exp31a*' --include='logs/v2_exp31b*' --include='logs/v2_exp31c*' --include='logs/exp31ab*' --include='logs/exp31c*' \
  --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$'
