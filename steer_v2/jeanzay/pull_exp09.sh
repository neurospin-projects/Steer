#!/bin/bash
# Pull Exp09 results from Jean-Zay to Neurospin (run from a neurospin terminal). Every 60 s; ONCE=1 = single pull.
#   pulls : exp09_training_capacity/ (probes, feats, summary), exp09 logs + preflight,
#           checkpoints/exp09_*/ JSON only (config, train_log) -- no .pth / .pt weights unless WITH_CKPT=1
#   into  : Program/icml_outputs/jeanzay/   (never deletes local files)
# Local summary from the pulled files (if the Jean-Zay summary job could not run):
#   cd Program && STEER_V2_OUT=icml_outputs/jeanzay general_env/bin/python3 steer_v2/exp09_training_capacity/analyze_capacity.py --probes icml_outputs/jeanzay/exp09_training_capacity/<DATE>_probes --ckpts icml_outputs/jeanzay/checkpoints --out icml_outputs/jeanzay/exp09_training_capacity/<DATE>_summary
REMOTE="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/"
LOCAL="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay/"
EVERY=${EVERY:-60}
SSH="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h:%p -o ControlPersist=10m"
F=(--include='exp09_training_capacity/***'
   --include='logs/' --include='logs/v2_exp09*' --include='logs/preflight_exp09*' --include='logs/exp09_jobids.txt' --include='logs/exp09_off*_jobids.txt'
   --include='checkpoints/' --include='checkpoints/exp09_*/')
if [ "${WITH_CKPT:-0}" = 1 ]; then F+=(--include='checkpoints/exp09_*/*'); else F+=(--include='checkpoints/exp09_*/*.json'); fi
F+=(--exclude='*')
mkdir -p "$LOCAL"
while true; do
  echo "[$(date +%H:%M:%S)] pulling exp09"
  rsync -az --prune-empty-dirs --itemize-changes "${F[@]}" -e "$SSH" "$REMOTE" "$LOCAL" | grep -v '/$'
  [ "${ONCE:-0}" = 1 ] && break
  sleep "$EVERY"
done
