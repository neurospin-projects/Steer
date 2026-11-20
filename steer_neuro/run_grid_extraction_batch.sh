#!/bin/bash
# Sequential --grid extraction for every checkpoint that doesn't have
# embeddings_ukb_grid/ yet (15 CSVs). Single local GPU -> sequential, not
# parallel. Idempotent: skips any checkpoint whose embeddings_ukb_grid/
# already has 15 files.
set -x
cd "$(dirname "$0")"

CKPTS=(
  "results/Output_prism_neuro/bottleneck/2026-09-05/11-09-44/prism_neuro_final.pt"
  "results/Output_prism_neuro/bottleneck/2026-09-05/20-22-13/prism_neuro_final.pt"
  "results/Output_prism_neuro/bottleneck/2026-09-05/20-31-05/prism_neuro_final.pt"
  "results/Output_prism_neuro/last_stage/2026-09-05/11-09-44/prism_neuro_final.pt"
  "results/Output_prism_neuro/last_stage/2026-09-05/20-22-13/prism_neuro_final.pt"
  "results/Output_prism_neuro/last_stage/2026-09-05/20-31-04/prism_neuro_final.pt"
  "results/Output_prism_neuro/last_stage/2026-09-05/20-31-05/prism_neuro_final.pt"
  "results/Output_prism_neuro/full/2026-09-05/11-09-44/prism_neuro_final.pt"
  "results/Output_prism_neuro/full/2026-09-05/20-22-13/prism_neuro_final.pt"
  "results/Output_prism_neuro/full/2026-09-05/20-22-22/prism_neuro_final.pt"
  "results/Output_prism_neuro/full/2026-09-05/20-31-05/prism_neuro_final.pt"
  "results/Output_prism_neuro/full/2026-09-05/20-31-06/prism_neuro_final.pt"
)

for ckpt in "${CKPTS[@]}"; do
  out_dir="$(dirname "$ckpt")/embeddings_ukb_grid"
  n=$(ls "$out_dir"/prism_neuro_ukb_lam-*.csv 2>/dev/null | wc -l)
  if [ "$n" -ge 15 ]; then
    echo "[skip] $out_dir already has $n grid CSVs"
    continue
  fi
  echo "[run] $ckpt -> $out_dir"
  ../general_env/bin/python3 extract_embeddings.py --ckpt "$ckpt" --out_dir "$out_dir" --grid
done

echo "[done] all checkpoints processed"
