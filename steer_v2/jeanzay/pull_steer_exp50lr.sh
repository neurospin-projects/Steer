#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_steer_exp50lr.sh        (once: evaluations, tables, TensorBoard, CSV, logs; no weights)
#                    ... pull_steer_exp50lr.sh live      (repeats every 3 minutes, live logs only, until Ctrl-C)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
N=(--exclude='*.pth' --exclude='*.pt' --exclude='*.tmp' --exclude='*.npz' --exclude='snapshots/' --exclude='.lock')
if [ "$1" = live ]; then
  while true; do
    rsync -az --prune-empty-dirs "${N[@]}" --include='steer_exp50_lr/' --include='steer_exp50_lr/live/***' --include='steer_exp50_lr/tb/***' --include='logs/' --include='logs/s50lr*' --exclude='*' "$REMOTE" "$LOCAL"
    clear; date; for f in "$LOCAL"logs/s50lr_*.out; do echo "== $(basename "$f")"; grep -E "^epoch .*%," "$f" | tail -n 1 | cut -c1-230; grep -A12 "VALIDATION" "$f" | tail -n 12 | sed -n '/VALIDATION/,$p' | cut -c1-200; tail -n 1 "$f" | grep FINISHED; done; sleep 180
  done
fi
rsync -az --prune-empty-dirs --itemize-changes "${N[@]}" --include='steer_exp50_lr/***' --include='checkpoints/' --include='checkpoints/steer_exp50_lr_*/' --include='checkpoints/steer_exp50_lr_*/*.json' --include='logs/' --include='logs/s50lr*' --include='logs/steer_exp50_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
