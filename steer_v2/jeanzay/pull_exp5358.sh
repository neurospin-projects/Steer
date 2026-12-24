#!/bin/bash
# Run on NEUROSPIN:  bash steer_v2/jeanzay/pull_exp5358.sh        (weights, snapshots, logs of Exp53 and Exp58; not the resume states nor the data cache)
P=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs; R=jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs
rsync -az --prune-empty-dirs --exclude='state.pt*' --include='exp53/' --include='exp53/runs/***' --include='exp58/' --include='exp58/runs/***' --exclude='*' $R/ $P/
rsync -az --include='logs/' --include='logs/e53*' --include='logs/e58*' --include='logs/exp5358*' --exclude='*' $R/ $P/jeanzay/; ls -d $P/exp5[38]/runs/*/*/DONE 2>/dev/null
