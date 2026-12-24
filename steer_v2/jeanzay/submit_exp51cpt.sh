#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp51cpt.sh      (one job: compactness on the unique heads, from Exp51BAL B)
set -e
cd "$SCRATCH/icml_v2"
for c in exp48_red128_condmine_s42 exp51_bal_combobal_s42 exp51_pca4_combobal_full_s42 exp51_pca4_combobal_adaptive_s42; do for p in enc_m1 enc_m2 proj_r1 proj_r2 proj_u1 proj_u2; do [ -s "icml_outputs/checkpoints/$c/$p.pth" ] || { echo "$c/$p.pth not found"; exit 1; }; done; done
for f in exp51_bal_combobal_s42 exp51_pca4_combobal_full_s42 exp51_pca4_combobal_adaptive_s42; do [ -s "icml_outputs/exp51_shared_variance/eval/$f.json" ] || { echo "evaluation $f not found"; exit 1; }; done
[ -s steer_v2/exp47b_bottleneck/assets/balanced9600_s42.npz ] || { echo "partner file not found: push the code first"; exit 1; }
j=$(sbatch --parsable steer_v2/jeanzay/exp51cpt.slurm)
echo "exp51cpt job $j" | tee -a icml_outputs/logs/exp51_jobids.txt
