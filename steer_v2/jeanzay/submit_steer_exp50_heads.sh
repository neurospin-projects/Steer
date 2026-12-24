#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_steer_exp50_heads.sh      (array of two jobs: A original routing, B equal head weights). Node jzxh026 is left out: a job froze there on 2026-12-23.
set -e
cd "$SCRATCH/icml_v2"
for f in icml_outputs/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C/metadata.json icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200/metadata_train_extra.json steer_v2/exp22_mined_positives/assets/mining9600_s42.npz; do [ -f "$f" ] || { echo "missing: $f"; exit 1; }; done
j=$(sbatch --parsable --exclude=jzxh026 steer_v2/jeanzay/steer_exp50_heads.slurm)
echo "steer_exp50_heads job $j" | tee -a icml_outputs/logs/steer_exp50_jobids.txt
