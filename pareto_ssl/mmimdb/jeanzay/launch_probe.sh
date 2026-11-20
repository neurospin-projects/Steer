#!/bin/bash
# Launch Pareto-SSL MM-IMDb probe jobs on Jean-Zay
#
# Each experiment = one (method, stage, mode) combination.
#
# Usage:
#   bash launch_probe.sh 1        → validation, simclr_single_per_batch, stage 1
#   bash launch_probe.sh 2        → validation, factorcl_warmup,          stage 1
#   bash launch_probe.sh 3        → fewshot,    simclr_single_per_batch, stage 1
#   bash launch_probe.sh 4        → fewshot,    factorcl_warmup,          stage 1
#   bash launch_probe.sh 1 2 3 4  → all experiments
#
# Run from Jean-Zay:
#   cd $SCRATCH/pareto_ssl_mmimdb/pareto_ssl/mmimdb/jeanzay
#   bash launch_probe.sh 1 2 3 4

EXPERIMENTS="${@:-1 2 3 4}"
SEED_LIST="42"
OUTPUT_DIR="generated_jobs"
mkdir -p "$OUTPUT_DIR"

# ── Experiment 1: validation probe — simclr_single_per_batch, stage 1 ─────────
if echo "$EXPERIMENTS" | grep -qw "1"; then
  for SEED in $SEED_LIST; do
    METHOD="simclr_single_per_batch"
    STAGE=1
    MODE="validation"
    TIME="01:00:00"
    JOB_FILE="${OUTPUT_DIR}/probe_mmimdb_${METHOD}_stage${STAGE}_${MODE}_seed${SEED}.slurm"
    sed -e "s/XX_METHOD/$METHOD/g" -e "s/XX_STAGE/$STAGE/g" -e "s/XX_SEED/$SEED/g" -e "s/XX_MODE/$MODE/g" -e "s/XX_TIME/$TIME/g" probe_template.slurm > "$JOB_FILE"
    echo "Submitting $JOB_FILE"
    sbatch "$JOB_FILE"
  done
fi

# ── Experiment 2: validation probe — factorcl_warmup, stage 1 ─────────────────
if echo "$EXPERIMENTS" | grep -qw "2"; then
  for SEED in $SEED_LIST; do
    METHOD="factorcl_warmup"
    STAGE=1
    MODE="validation"
    TIME="01:00:00"
    JOB_FILE="${OUTPUT_DIR}/probe_mmimdb_${METHOD}_stage${STAGE}_${MODE}_seed${SEED}.slurm"
    sed -e "s/XX_METHOD/$METHOD/g" -e "s/XX_STAGE/$STAGE/g" -e "s/XX_SEED/$SEED/g" -e "s/XX_MODE/$MODE/g" -e "s/XX_TIME/$TIME/g" probe_template.slurm > "$JOB_FILE"
    echo "Submitting $JOB_FILE"
    sbatch "$JOB_FILE"
  done
fi

# ── Experiment 3: fewshot probe — simclr_single_per_batch, stage 1 ────────────
if echo "$EXPERIMENTS" | grep -qw "3"; then
  for SEED in $SEED_LIST; do
    METHOD="simclr_single_per_batch"
    STAGE=1
    MODE="fewshot"
    TIME="01:00:00"
    JOB_FILE="${OUTPUT_DIR}/probe_mmimdb_${METHOD}_stage${STAGE}_${MODE}_seed${SEED}.slurm"
    sed -e "s/XX_METHOD/$METHOD/g" -e "s/XX_STAGE/$STAGE/g" -e "s/XX_SEED/$SEED/g" -e "s/XX_MODE/$MODE/g" -e "s/XX_TIME/$TIME/g" probe_template.slurm > "$JOB_FILE"
    echo "Submitting $JOB_FILE"
    sbatch "$JOB_FILE"
  done
fi

# ── Experiment 4: fewshot probe — factorcl_warmup, stage 1 ───────────────────
if echo "$EXPERIMENTS" | grep -qw "4"; then
  for SEED in $SEED_LIST; do
    METHOD="factorcl_warmup"
    STAGE=1
    MODE="fewshot"
    TIME="01:00:00"
    JOB_FILE="${OUTPUT_DIR}/probe_mmimdb_${METHOD}_stage${STAGE}_${MODE}_seed${SEED}.slurm"
    sed -e "s/XX_METHOD/$METHOD/g" -e "s/XX_STAGE/$STAGE/g" -e "s/XX_SEED/$SEED/g" -e "s/XX_MODE/$MODE/g" -e "s/XX_TIME/$TIME/g" probe_template.slurm > "$JOB_FILE"
    echo "Submitting $JOB_FILE"
    sbatch "$JOB_FILE"
  done
fi
