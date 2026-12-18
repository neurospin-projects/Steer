#!/bin/bash
# Run from NEUROSPIN: pushes the Exp14 extra TRAINING pairs (7,200) to Jean-Zay. The sealed final evaluation set is NOT pushed.
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/push_exp14_data.sh
set -e
JZ="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2"
rsync -av --mkpath icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200 "$JZ/icml_outputs/exp14_datascale/dataset/"
