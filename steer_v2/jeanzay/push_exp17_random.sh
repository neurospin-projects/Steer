#!/bin/bash
# Run from NEUROSPIN: pushes the local Exp17 test-1 random-floor results (read by the test-2 summary).
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/push_exp17_random.sh
set -e
rsync -av --mkpath icml_outputs/exp17_resnet18_u1/20261212_random_probes "jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/exp17_resnet18_u1/"
