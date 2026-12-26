#!/bin/bash
# code to Jean Zay
cd "$(dirname "$0")/.."; tar cf - exp80_scale_shortcut/*.py jeanzay/exp80.slurm | timeout 50 ssh -o BatchMode=yes jeanzay "bash -lc 'cd \$SCRATCH/icml_v2/steer_v2 && tar xf -'"
