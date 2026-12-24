#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp51pcax.sh      (one short job, no training: adaptive PCA on the Exp51KERNEL and Exp51BAL models)
set -e
cd "$SCRATCH/icml_v2"
for c in exp51_full_linear5_s42 exp51_pca_adaptive_s42 exp51_kern_kernel5_s42 exp51_bal_gaussbal_s42 exp51_bal_combobal_s42; do [ -f "icml_outputs/checkpoints/$c/DONE" ] || { echo "checkpoint $c not found"; exit 1; }; done
for f in exp51_pca_cont128_s42_at0 exp51_pca_adaptive_s42 exp51_full_linear5_s42 exp51_kern_kernel5_s42 exp51_bal_gaussbal_s42 exp51_bal_combobal_s42 EXP51PCA_escape; do [ -f "icml_outputs/exp51_shared_variance/eval/$f.json" ] || { echo "evaluation $f not found"; exit 1; }; done
j=$(sbatch --parsable steer_v2/jeanzay/exp51pcax.slurm)
echo "exp51pcax job $j" | tee -a icml_outputs/logs/exp51_jobids.txt
