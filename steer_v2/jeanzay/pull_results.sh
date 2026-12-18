#!/bin/bash
# Pull STEER V2 results + logs from Jean-Zay to Neurospin, every 60 s (Ctrl-C to stop).
#   from: jeanzay:$SCRATCH/icml_v2/icml_outputs/
#   to  : Program/icml_outputs/jeanzay/   (separate from local runs; never deletes local files)
# Checkpoints are skipped unless WITH_CKPT=1.  ONCE=1 does a single pull and exits.
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
EVERY=${EVERY:-60}
# one persistent ssh connection, reused by every pull
SSH="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h:%p -o ControlPersist=10m"
EXCL=(--exclude=__pycache__)
[ "${WITH_CKPT:-0}" = 1 ] || EXCL+=(--exclude=checkpoints/)
mkdir -p "$LOCAL"
while true; do
  echo "[$(date +%H:%M:%S)] pulling"
  rsync -az --itemize-changes "${EXCL[@]}" -e "$SSH" "$REMOTE" "$LOCAL" | grep -v '/$'
  [ "${ONCE:-0}" = 1 ] && break
  sleep "$EVERY"
done
