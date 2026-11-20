#!/bin/bash
# Launch Pareto-SSL MultiBench training jobs on Jean-Zay.
#
# Experiment index:
#   1  — approach 1 (MeanPool),      simclr_single_per_batch, mosi
#   2  — approach 1 (MeanPool),      simclr_single_per_batch, humor
#   3  — approach 1 (MeanPool),      factorcl_warmup,          mosi
#   4  — approach 1 (MeanPool),      factorcl_warmup,          humor
#   5  — approach 2 (Transformer),   simclr_single_per_batch, mosi
#   6  — approach 2 (Transformer),   simclr_single_per_batch, humor
#   7  — approach 2 (Transformer),   factorcl_warmup,          mosi
#   8  — approach 2 (Transformer),   factorcl_warmup,          humor
#
# Approach 3 (frozen encoder) is submitted separately via launch_ap3.sh
# after approach 2 finishes and enc_v.pth / enc_t.pth exist.
#
# Usage (run from Jean-Zay):
#   cd $SCRATCH/pareto_ssl_multibench/pareto_ssl/multibench/jeanzay
#   bash launch_all.sh 1 2         → MeanPool, simclr, both datasets
#   bash launch_all.sh 7 8         → Transformer, factorcl, both datasets
#   bash launch_all.sh 1 2 3 4 5 6 7 8   → everything

EXPERIMENTS="${@:-1 2 3 4 5 6 7 8}"
SEED_LIST="42"
OUTPUT_DIR="generated_jobs"
mkdir -p "$OUTPUT_DIR"

# time budgets: approach 1 is much faster (no Transformer)
TIME_AP1="04:00:00"
TIME_AP2="08:00:00"

_submit() {
  local APPROACH=$1 METHOD=$2 DATASET=$3 LAM_DIST=$4 SEED=$5 TIME=$6
  local JOB_FILE="${OUTPUT_DIR}/mb_${DATASET}_ap${APPROACH}_${METHOD}_s${SEED}.slurm"
  sed \
    -e "s/XX_APPROACH/${APPROACH}/g" \
    -e "s/XX_METHOD/${METHOD}/g" \
    -e "s/XX_DATASET/${DATASET}/g" \
    -e "s/XX_LAM_DIST/${LAM_DIST}/g" \
    -e "s/XX_SEED/${SEED}/g" \
    -e "s/XX_TIME/${TIME}/g" \
    template.slurm > "$JOB_FILE"
  echo "Submitting $JOB_FILE"
  sbatch "$JOB_FILE"
}

for SEED in $SEED_LIST; do
  echo "$EXPERIMENTS" | grep -qw "1" && _submit 1 simclr_single_per_batch mosi uniform    $SEED $TIME_AP1
  echo "$EXPERIMENTS" | grep -qw "2" && _submit 1 simclr_single_per_batch humor uniform    $SEED $TIME_AP1
  echo "$EXPERIMENTS" | grep -qw "3" && _submit 1 factorcl_warmup          mosi warmup    $SEED $TIME_AP1
  echo "$EXPERIMENTS" | grep -qw "4" && _submit 1 factorcl_warmup          humor warmup   $SEED $TIME_AP1
  echo "$EXPERIMENTS" | grep -qw "5" && _submit 2 simclr_single_per_batch mosi uniform    $SEED $TIME_AP2
  echo "$EXPERIMENTS" | grep -qw "6" && _submit 2 simclr_single_per_batch humor uniform    $SEED $TIME_AP2
  echo "$EXPERIMENTS" | grep -qw "7" && _submit 2 factorcl_warmup          mosi warmup    $SEED $TIME_AP2
  echo "$EXPERIMENTS" | grep -qw "8" && _submit 2 factorcl_warmup          humor warmup   $SEED $TIME_AP2
done
