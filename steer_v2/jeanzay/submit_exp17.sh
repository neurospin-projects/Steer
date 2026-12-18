#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp17.sh
# Exp17 test 2: fixed-U1 training with ResNet-18 and plain AlexNet (3 seeds each): 6 train -> 12 probe -> diagnosis + summary.
# Reference: Exp08 fixed U1 (LoRA AlexNet) checkpoints and their Exp09 re-probe (20261127).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127
for s in 42 43 44; do
  [ -f "icml_outputs/checkpoints/exp08_fixed_U1_s$s/best_enc_m1.pth" ] || { echo "missing exp08_fixed_U1_s$s -- nothing submitted"; exit 1; }
done
[ -d "icml_outputs/exp09_training_capacity/${REF_PROBES}_probes/exp08_fixed_U1_s42_best" ] || { echo "missing reference probes -- nothing submitted"; exit 1; }
grep -q '"exp17"' steer_v2/lib/paths.py || { echo "code not pushed (no exp17 phase) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp17_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=${EXP17_DATE:-$(date +%Y%m%d)}                     # EXP17_DATE=20261212 to add runs to the existing probe dir
TA=0-5; PA=0-11
[ "${RESNET_ONLY:-0}" = 1 ] && { TA=0-2; PA=0-5; }      # rerun only the ResNet-18 arm (runs 0-2)
E="ALL,EXP17_DATE=$D,REF_PROBES=$REF_PROBES"
S=steer_v2/jeanzay/exp17_resnet18_u1.slurm
T=$(sbatch --parsable --job-name=v2_exp17_train --array=$TA --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp17_probe --array=$PA --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp17_summary --time=01:30:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp17: train $T (6) -> probe $P (12) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp17_jobids.txt
