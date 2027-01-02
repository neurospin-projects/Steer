#!/bin/bash
# Exp94: bring the new methods' scores home (no weights). Existing local files are never overwritten.   bash pull94.sh [features]
cd "$(dirname "$0")/../../icml_outputs" || exit 1; R=jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs
for p in exp58/cells exp64 exp67/eval exp69 exp72/cells exp75 exp94/tri; do mkdir -p $p
  rsync -am --ignore-existing --exclude 'runs/' $([ "$1" = features ] || echo --exclude features/) --include '*/' --include '*DeCUR*' --include '*FOCAL*' --include '*CrossSelf*' --include '*InfMask*' $([ "$1" = features ] && echo "--include *.npy --include *.json") --exclude '*' $R/$p/ $p/ & done; wait
