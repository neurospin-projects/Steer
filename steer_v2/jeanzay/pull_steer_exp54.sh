#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_steer_exp54.sh        (once, STEER_EXP54 and STEER_CEILING: evaluations, tables, TensorBoard, CSV, logs; no weights)
#                    ... pull_steer_exp54.sh live      (repeats every 3 minutes, live logs only, until Ctrl-C)
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
N=(--exclude='*.pth' --exclude='*.pt' --exclude='*.tmp' --exclude='*.npz' --exclude='snapshots/')
if [ "$1" = live ]; then
  while true; do
    rsync -az --prune-empty-dirs "${N[@]}" --include='steer_exp50/' --include='steer_exp50/live/***' --include='steer_exp50/tb/***' --include='steer_exp50_lr/' --include='steer_exp50_lr/live/***' --include='logs/' --include='logs/s54*' --include='logs/sceil*' --exclude='*' "$REMOTE" "$LOCAL"
    clear; date; for f in "$LOCAL"logs/{s54,sceil}_*.out; do echo "== $(basename "$f")"; grep -E "^epoch .*%," "$f" | tail -n 1 | cut -c1-230; grep -E "before removal|lost from|WARNING [a-z]" "$f" | tail -n 3 | cut -c1-230; grep -A8 "VALIDATION" "$f" | tail -n 9 | sed -n '/VALIDATION/,$p' | cut -c1-200; tail -n 1 "$f" | grep FINISHED; done; sleep 180
  done
fi
rsync -az --prune-empty-dirs --itemize-changes "${N[@]}" --include='steer_exp50/***' --include='steer_exp50_lr/' --include='steer_exp50_lr/measure/***' --include='checkpoints/' --include='checkpoints/steer_exp50_54[EB]_s42*/' --include='checkpoints/steer_exp50_54[EB]_s42*/*.json' --include='logs/' --include='logs/s54*' --include='logs/sceil*' --include='logs/steer_exp50_jobids.txt' --exclude='*' "$REMOTE" "$LOCAL" | grep -v '/$' ; true
