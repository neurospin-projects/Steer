#!/bin/bash
# Launch Pareto-SSL MultiBench approach 3 (frozen encoder) training jobs.
#
# Approach 3 reuses encoder weights from approach 2.
# Run this AFTER approach 2 has finished and enc_v.pth / enc_t.pth exist.
#
# Experiment index:
#   1  — approach 3, simclr_single_per_batch, mosi
#   2  — approach 3, simclr_single_per_batch, humor
#   3  — approach 3, factorcl_warmup,          mosi
#   4  — approach 3, factorcl_warmup,          humor
#
# Usage (run from Jean-Zay):
#   cd $SCRATCH/pareto_ssl_multibench/pareto_ssl/multibench/jeanzay
#   bash launch_ap3.sh 3 4    → factorcl only (both datasets)
#   bash launch_ap3.sh 1 2 3 4  → all

EXPERIMENTS="${@:-1 2 3 4}"
SEED_LIST="42"
OUTPUT_DIR="generated_jobs"
mkdir -p "$OUTPUT_DIR"

_submit() {
  local APPROACH=3 METHOD=$1 DATASET=$2 LAM_DIST=$3 SEED=$4
  local JOB_FILE="${OUTPUT_DIR}/mb_${DATASET}_ap3_${METHOD}_s${SEED}.slurm"

  # Encoder source: approach 2, same method + dataset + seed
  local ENC_SRC=2

  # Build a custom slurm from template, adding enc_ckpt args
  sed \
    -e "s/XX_APPROACH/3/g" \
    -e "s/XX_METHOD/${METHOD}/g" \
    -e "s/XX_DATASET/${DATASET}/g" \
    -e "s/XX_LAM_DIST/${LAM_DIST}/g" \
    -e "s/XX_SEED/${SEED}/g" \
    -e "s/XX_TIME/04:00:00/g" \
    -e "s/XX_ENC_SOURCE_APPROACH/${ENC_SRC}/g" \
    template.slurm > "$JOB_FILE"

  # Append enc_ckpt args to the python call
  SCRATCH_ROOT="\$SCRATCH/pareto_ssl_multibench"
  ENC_DIR="\$SCRATCH/Output/multibench/${DATASET}/approach${ENC_SRC}/${METHOD}_seed${SEED}"
  sed -i "s|--device    cuda|--device    cuda \\\\\n    --enc_ckpt_v  \"${ENC_DIR}/enc_v.pth\" \\\\\n    --enc_ckpt_t  \"${ENC_DIR}/enc_t.pth\"|g" "$JOB_FILE"

  echo "Submitting $JOB_FILE"
  sbatch "$JOB_FILE"
}

for SEED in $SEED_LIST; do
  echo "$EXPERIMENTS" | grep -qw "1" && _submit simclr_single_per_batch mosi uniform $SEED
  echo "$EXPERIMENTS" | grep -qw "2" && _submit simclr_single_per_batch humor uniform $SEED
  echo "$EXPERIMENTS" | grep -qw "3" && _submit factorcl_warmup         mosi warmup  $SEED
  echo "$EXPERIMENTS" | grep -qw "4" && _submit factorcl_warmup         humor warmup  $SEED
done
