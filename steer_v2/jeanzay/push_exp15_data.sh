#!/bin/bash
# Run from NEUROSPIN: pushes the three Exp15 colour-candidate datasets (M1 images + metadata; M2 is a relative link to
# the exp07 dataset already on Jean-Zay).
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/push_exp15_data.sh
set -e
JZ="jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2"
rsync -av --mkpath icml_outputs/exp15_color_u1/datasets/candC "$JZ/icml_outputs/exp15_color_u1/datasets/"
