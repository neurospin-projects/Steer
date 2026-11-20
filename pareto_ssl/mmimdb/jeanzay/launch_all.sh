#!/bin/bash
# Launch Pareto-SSL MM-IMDb experiments on Jean-Zay
#
# Usage:
#   bash launch_all.sh 1        → Stage 1, simclr_single_per_batch
#   bash launch_all.sh 2        → Stage 1, factorcl_warmup
#   bash launch_all.sh 3        → Stage 2, simclr_single_per_batch (warm-start from stage 1)
#   bash launch_all.sh 4        → Stage 2, factorcl_warmup (warm-start from stage 1)
#   bash launch_all.sh 1 2 3 4  → all experiments
#
# Run this from Jean-Zay (not neurospin):
#   cd $SCRATCH/pareto_ssl_mmimdb/pareto_ssl/mmimdb/jeanzay
#   bash launch_all.sh 1 2

EXPERIMENTS="${@:-1 2}"
SEED_LIST="42"
OUTPUT_DIR="generated_jobs"
mkdir -p "$OUTPUT_DIR"

# ── Experiment 1: Stage 1 — frozen BLIP2, simclr_single_per_batch ─────────────
if echo "$EXPERIMENTS" | grep -qw "1"; then
  for SEED in $SEED_LIST; do
    METHOD="simclr_single_per_batch"
    STAGE=1
    TIME="20:00:00"
    JOB_FILE="${OUTPUT_DIR}/pareto_mmimdb_${METHOD}_stage${STAGE}_seed${SEED}.slurm"

    sed -e "s/XX_METHOD/$METHOD/g" -e "s/XX_STAGE/$STAGE/g" -e "s/XX_SEED/$SEED/g" -e "s/XX_TIME/$TIME/g" template.slurm > "$JOB_FILE"

    echo "Submitting $JOB_FILE"
    sbatch "$JOB_FILE"
  done
fi

# ── Experiment 2: Stage 1 — frozen BLIP2, factorcl_warmup ─────────────────────
if echo "$EXPERIMENTS" | grep -qw "2"; then
  for SEED in $SEED_LIST; do
    METHOD="factorcl_warmup"
    STAGE=1
    TIME="20:00:00"
    JOB_FILE="${OUTPUT_DIR}/pareto_mmimdb_${METHOD}_stage${STAGE}_seed${SEED}.slurm"

    sed -e "s/XX_METHOD/$METHOD/g" -e "s/XX_STAGE/$STAGE/g" -e "s/XX_SEED/$SEED/g" -e "s/XX_TIME/$TIME/g" template.slurm > "$JOB_FILE"

    echo "Submitting $JOB_FILE"
    sbatch "$JOB_FILE"
  done
fi

# ── Experiment 3: Stage 2 — unfreeze Q-Former, simclr_single_per_batch ────────
if echo "$EXPERIMENTS" | grep -qw "3"; then
  for SEED in $SEED_LIST; do
    METHOD="simclr_single_per_batch"
    STAGE=2
    TIME="10:00:00"
    JOB_FILE="${OUTPUT_DIR}/pareto_mmimdb_${METHOD}_stage${STAGE}_seed${SEED}.slurm"

    sed -e "s/XX_METHOD/$METHOD/g" -e "s/XX_STAGE/$STAGE/g" -e "s/XX_SEED/$SEED/g" -e "s/XX_TIME/$TIME/g" template.slurm > "$JOB_FILE"

    echo "Submitting $JOB_FILE"
    sbatch "$JOB_FILE"
  done
fi

# ── Experiment 4: Stage 2 — unfreeze Q-Former, factorcl_warmup ────────────────
if echo "$EXPERIMENTS" | grep -qw "4"; then
  for SEED in $SEED_LIST; do
    METHOD="factorcl_warmup"
    STAGE=2
    TIME="10:00:00"
    JOB_FILE="${OUTPUT_DIR}/pareto_mmimdb_${METHOD}_stage${STAGE}_seed${SEED}.slurm"

    sed -e "s/XX_METHOD/$METHOD/g" -e "s/XX_STAGE/$STAGE/g" -e "s/XX_SEED/$SEED/g" -e "s/XX_TIME/$TIME/g" template.slurm > "$JOB_FILE"

    echo "Submitting $JOB_FILE"
    sbatch "$JOB_FILE"
  done
fi
