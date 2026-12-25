#!/bin/bash
# Run on the workstation: pulls Exp62-65 results (weights and features included; only finished files are complete)
P=$(cd "$(dirname "$0")/../.." && pwd); R=jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs; X="--exclude=smoke_* --exclude=*.tmp* --exclude=state.pt --exclude=snapshots --exclude=hydra --exclude=checkpoint*"
for e in 62 63 64 65; do mkdir -p "$P/icml_outputs/exp$e"; rsync -a $X "$R/exp$e/" "$P/icml_outputs/exp$e/" 2>/dev/null & done; wait; echo pulled
