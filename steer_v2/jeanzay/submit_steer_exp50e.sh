#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_steer_exp50e.sh      -> STEER_EXP50 E (acquisition balance), Trifeature, seed 42
# Node jzxh026 is left out: a job froze there on 2026-12-23.
set -e
cd "$SCRATCH/icml_v2"
for f in icml_outputs/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C/metadata.json icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200/metadata_train_extra.json steer_v2/exp22_mined_positives/assets/mining9600_s42.npz icml_outputs/steer_exp50/eval/steer_exp50_C_s42.json; do [ -f "$f" ] || { echo "missing: $f"; exit 1; }; done
if squeue -u "$USER" -h -o %j | grep -qx s50e; then echo "a steer_exp50 E job is already in the queue: nothing submitted"; exit 1; fi
echo "steer_exp50 E: $(sbatch --parsable --exclude=jzxh026 steer_v2/jeanzay/steer_exp50e.slurm)" | tee -a icml_outputs/logs/steer_exp50_jobids.txt
