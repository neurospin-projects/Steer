#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_steer_exp50_work.sh   (steer_exp50 run from $WORK: evaluation JSONs, TensorBoard, logs; no weights)
W=$(ssh jeanzay 'bash -lc "echo WORK=\$WORK"' | sed -n 's/^WORK=//p' | tail -1); [ -n "$W" ] || { echo "\$WORK is not defined on Jean Zay"; exit 1; }
rsync -az --prune-empty-dirs --itemize-changes --exclude='*.pth' --exclude='*.pt' --exclude='*.tmp' --include='steer_exp50/***' --include='checkpoints/' --include='checkpoints/steer_exp50_*/' --include='checkpoints/steer_exp50_*/*.json' \
  --include='logs/' --include='logs/steer_exp50*' --exclude='*' "jeanzay:$W/icml_v2/icml_outputs/" /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/ | grep -v '/$'
exit ${PIPESTATUS[0]}
