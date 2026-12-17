#!/bin/bash
# Push the STEER V1 MultiBench checkpoints Experiment 33 compares against, from the local Jean-Zay backup on NEUROSPIN to
# $SCRATCH/icml_v2/v1_ckpts/multibench (read-only copies: weights, train_meta.json, stored probe curves). Never deletes.
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/push_exp33_v1ckpts.sh
set -e
P=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
JZ=jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/v1_ckpts/multibench/
cd "$P/jeanzay_backup/Output/multibench"
LIST=$(mktemp)
while read -r d; do
  [ -n "$d" ] || continue
  ls "$d"/*.pth "$d"/train_meta.json >> "$LIST"
  ls "$d"/readout_dim/probe_validation.json "$d"/readout_dim/fixedlam_*/probe_validation.json >> "$LIST" 2>/dev/null || true
done < "$P/steer_v2/jeanzay/exp33_v1_dirs.txt"
echo "$(wc -l < "$LIST") files"
rsync -av --mkpath --files-from="$LIST" ./ "$JZ"
rm -f "$LIST"
echo "V1 checkpoints pushed"
