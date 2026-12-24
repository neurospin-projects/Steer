#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/pull_backup_scratch.sh          (copy; run it again to continue after an interruption)
#                    ... pull_backup_scratch.sh --check     (counts what is missing or differs in size or date; copies nothing)
# Backs up ALL weights and results of $SCRATCH to icml_outputs/jeanzay_backup/. Never deletes anything. Left out, already on Neurospin: code, image folders named dataset/, MultiBench data.
R="${BACKUP_SRC:-jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy}"; D="${BACKUP_DST:-/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay_backup}"; mkdir -p "$D"
O=(-a --relative --partial --timeout=600 --exclude=dataset/ --exclude=__pycache__/); S=("$R/./icml_v2/icml_outputs" "$R/./icml_v2/v1_ckpts" "$R/./Output")
if [ "$1" = --check ]; then L=$(rsync -n --itemize-changes "${O[@]}" "${S[@]}" "$D/") || { echo "CHECK FAILED (connection or missing folder)"; exit 1; }; echo "files missing or different: $(grep -c '^>f' <<< "$L")"; exit 0; fi
rsync --info=progress2 "${O[@]}" "${S[@]}" "$D/" && echo "BACKUP DONE -> $D" || { echo "INTERRUPTED: run the same command again to continue"; exit 1; }
