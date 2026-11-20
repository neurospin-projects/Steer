#!/bin/bash
# Submit the PID-on-MultiBench-representations job to Jean-Zay.
#
# Run from the Jean-Zay login node, inside $SCRATCH/pareto_ssl_multibench.
#
# Default target: mosi / approach2 / simclr_single_per_batch_filmproj_base_seed42
#   bash .../launch_pid_multibench_representations.sh
#
# ── Analyse a different trained model (point ENC_DIR at its final-checkpoint dir) ──
#   ENC_DIR=$SCRATCH/pareto_ssl_multibench/pareto_ssl/multibench/results/Output/multibench/humor/approach2/<run> \
#     bash .../launch_pid_multibench_representations.sh
#
# ── FAST preset (5 λ, 1 seed, 25 epochs) ──
#   FAST=1 bash .../launch_pid_multibench_representations.sh
#
# ── Split ──
#   SPLIT=valid bash .../launch_pid_multibench_representations.sh   # default: test
#
# approach / dataset / film_mode / dims are read from ENC_DIR/train_meta.json.
# The FINAL checkpoint (enc_v.pth/enc_t.pth/proj_v.pth/proj_t.pth at top of ENC_DIR) is used.

MB_OUT="$SCRATCH/pareto_ssl_multibench/pareto_ssl/multibench/results/Output/multibench"
ENC_DIR="${ENC_DIR:-$MB_OUT/mosi/approach2/simclr_single_per_batch_filmproj_base_seed42}"
SPLIT="${SPLIT:-test}"

if [ ! -f "$ENC_DIR/proj_v.pth" ]; then
    echo "ERROR: no trained checkpoint at $ENC_DIR"
    echo "  (expected proj_v.pth). List available runs with:"
    echo "    find $MB_OUT -name proj_v.pth"
    exit 1
fi

export ENC_DIR SPLIT FAST LAMBDAS SEEDS DISCRIM_EPOCHS
JOBID=$(sbatch pareto_ssl/multibench/pid_analysis/jeanzay/pid_multibench_representations.slurm | awk '{print $4}')
echo "Submitted PID-on-MultiBench-representations:"
echo "  enc_dir = ${ENC_DIR}"
echo "  split   = ${SPLIT}"
echo "  fast    = ${FAST:-0}"
echo "  job     = ${JOBID}"
echo "  monitor : sacct -j ${JOBID} --format=JobID,JobName,State,ExitCode"
echo "  log     : $SCRATCH/Output/logs/pid_mb_repr_${JOBID}.out"
echo "  results : $SCRATCH/Output/pid_representations/"
