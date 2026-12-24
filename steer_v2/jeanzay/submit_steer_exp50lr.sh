#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_steer_exp50lr.sh                 -> seed 42, five models, to epoch 30
#                   ... submit_steer_exp50lr.sh seeds                -> seeds 43 and 44, five models each, to epoch 30
#                   ... submit_steer_exp50lr.sh resume A1 N1 P       -> the named models, seed 42, from epoch 30 to 200
# Node jzxh026 is left out: a job froze there on 2026-12-23. AN and CN jobs (s50nr) are never touched.
set -e
cd "$SCRATCH/icml_v2"
for f in icml_outputs/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C/metadata.json icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200/metadata_train_extra.json steer_v2/exp22_mined_positives/assets/mining9600_s{42,43,44}.npz; do [ -f "$f" ] || { echo "missing: $f"; exit 1; }; done
if squeue -u "$USER" -h -o %j | grep -qx s50lr; then echo "steer_exp50_lr jobs are already in the queue: nothing submitted"; exit 1; fi
go() { sbatch --parsable --exclude=jzxh026 --array="$1" --time="$2" --export=ALL,UNTIL="$3" steer_v2/jeanzay/steer_exp50lr.slurm; }
case "${1:-first}" in
  first) o="seed 42 to epoch 30: $(go 0-4 00:40:00 30)";;
  seeds) o="seeds 43, 44 to epoch 30: $(go 5-14 00:40:00 30)";;
  resume) shift; [ $# -gt 0 ] || { echo "name the models: A10 N10 A1 N1 P"; exit 1; }; l=; for c in "$@"; do case $c in A10) i=0;; N10) i=1;; A1) i=2;; N1) i=3;; P) i=4;; *) echo "unknown model: $c"; exit 1;; esac; [ -f "icml_outputs/checkpoints/steer_exp50_lr_${c}_s42/state_ep030.pt" ] || { echo "$c has no saved state of epoch 30"; exit 1; }; l="$l,$i"; done; o="$* from epoch 30 to 200: $(go "${l#,}" 01:45:00 200)";;
  *) echo "unknown: $1"; exit 1;;
esac
echo "steer_exp50_lr $o" | tee -a icml_outputs/logs/steer_exp50_jobids.txt
