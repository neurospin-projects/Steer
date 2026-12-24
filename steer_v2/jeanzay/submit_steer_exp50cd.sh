#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_steer_exp50cd.sh            -> Trifeature C and D, UR-FUNNY C, MOSEI multitask C
#                   cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_steer_exp50cd.sh real-D     -> UR-FUNNY D, MOSEI multitask D (only after the results of C have been read)
# Node jzxh026 is left out: a job froze there on 2026-12-23.
set -e
cd "$SCRATCH/icml_v2"; bash steer_v2/jeanzay/mb_catalog_jz.sh > /dev/null
for f in icml_outputs/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C/metadata.json icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200/metadata_train_extra.json steer_v2/exp22_mined_positives/assets/mining9600_s42.npz; do [ -f "$f" ] || { echo "missing: $f"; exit 1; }; done
if squeue -u "$USER" -h -o %j | grep -qx s50cd; then echo "steer_exp50cd jobs are already in the queue: nothing submitted"; exit 1; fi
go() { sbatch --parsable --exclude=jzxh026 --array="$1" --time="$2" steer_v2/jeanzay/steer_exp50cd.slurm; }
case "${1:-first}" in
  first) o="Trifeature C, D: $(go 0-1 02:00:00) | UR-FUNNY C: $(go 2 02:30:00) | MOSEI multitask C: $(go 3 09:00:00)";;
  real-D) o="UR-FUNNY D: $(go 4 02:30:00) | MOSEI multitask D: $(go 5 09:00:00)";;
  *) echo "unknown: $1"; exit 1;;
esac
echo "steer_exp50cd $o" | tee -a icml_outputs/logs/steer_exp50_jobids.txt
