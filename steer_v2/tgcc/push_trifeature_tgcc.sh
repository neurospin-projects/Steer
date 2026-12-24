#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/tgcc/push_trifeature_tgcc.sh      (code, Trifeature data and the two checkpoints Exp51bal starts from; the environment is already on TGCC)
set -e
cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
B="${TGCC_BASE:-/ccc/work/cont003/gen13800/baroudch/STEER}"; C=icml_outputs/jeanzay_backup/icml_v2/icml_outputs/checkpoints
for c in exp51_full_linear5_s42 exp48_red128_condmine_s42; do [ -f "$C/$c/DONE" ] || { echo "missing in the Neurospin backup: $c"; exit 1; }; done
bash steer_v2/tgcc/push_to_tgcc.sh code synthetic
ssh tgcc "mkdir -p $B/icml_outputs/checkpoints"
rsync -a $C/exp51_full_linear5_s42 $C/exp48_red128_condmine_s42 "tgcc:$B/icml_outputs/checkpoints/"
echo "ALL PUSHED"
