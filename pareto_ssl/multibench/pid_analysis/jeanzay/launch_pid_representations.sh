#!/bin/bash
# Submit the PID-on-representations job to Jean-Zay.
#
# Run from the Jean-Zay login node, inside $SCRATCH/pareto_ssl_multibench.
#
# ── Choose the METHOD (which trained model's representations to analyse) ──
#   bash .../launch_pid_representations.sh                              # simclr_lora_curve (default)
#   METHOD=simclr_lora_linear    bash .../launch_pid_representations.sh
#   METHOD=simclr_lora_enc_curve bash .../launch_pid_representations.sh # approach-5 (LoRA encoder)
#
# ── Choose the SPLIT ──
#   SPLIT=train bash .../launch_pid_representations.sh                  # more pairs, cleaner PID
#
# ── Point at a different DATASET / CHECKPOINT (e.g. another data dir) ──
#   ENC_DIR=/path/to/checkpoint DATA_DIR=/path/to/dataset bash .../launch_pid_representations.sh
#
# ── FAST preset: 5 λ, 1 seed, 25 discrim epochs (~4x faster, slightly noisier) ──
#   FAST=1 bash .../launch_pid_representations.sh
#   (fine-tune further with LAMBDAS=... SEEDS=... DISCRIM_EPOCHS=...)
#
# Any combination works, e.g.:
#   FAST=1 METHOD=simclr_lora_enc_curve SPLIT=train bash .../launch_pid_representations.sh
#
# Requires the trained checkpoint to exist:
#   <ENC_DIR>/{enc_0.pth (or lora_enc_0.pth), lora_proj_m1.pth, lora_proj_m2.pth, train_meta.json}

METHOD="${METHOD:-simclr_lora_curve}"
SPLIT="${SPLIT:-test}"
ENC_DIR="${ENC_DIR:-$SCRATCH/pareto_ssl_multibench/pareto_ssl/results_15shapes_jeanzay/_parts/${METHOD}/${METHOD}}"
DATA_DIR="${DATA_DIR:-$SCRATCH/pareto_ssl_multibench/CoMM/data/trifeatures_15shapes_corr00}"

if [ ! -f "$ENC_DIR/lora_proj_m1.pth" ]; then
    echo "ERROR: no trained LoRA checkpoint at $ENC_DIR"
    echo "  (expected lora_proj_m1.pth — has the '${METHOD}' training job finished?)"
    exit 1
fi

export METHOD SPLIT ENC_DIR DATA_DIR FAST LAMBDAS SEEDS DISCRIM_EPOCHS
JOBID=$(sbatch pareto_ssl/multibench/pid_analysis/jeanzay/pid_representations.slurm | awk '{print $4}')
echo "Submitted PID-on-representations:"
echo "  method   = ${METHOD}"
echo "  split    = ${SPLIT}"
echo "  fast     = ${FAST:-0}"
echo "  enc_dir  = ${ENC_DIR}"
echo "  data_dir = ${DATA_DIR}"
echo "  job      = ${JOBID}"
echo "  monitor  : sacct -j ${JOBID} --format=JobID,JobName,State,ExitCode"
echo "  log      : $SCRATCH/Output/logs/pid_repr_${JOBID}.out"
echo "  results  : $SCRATCH/Output/pid_representations/"
