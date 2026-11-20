#!/bin/bash
# Submit the PID analysis job to Jean-Zay.
#
# Usage (from Jean-Zay login node, inside the code directory):
#   bash pareto_ssl/multibench/pid_analysis/jeanzay/launch_pid.sh                        # text+vision, all sections
#   bash pareto_ssl/multibench/pid_analysis/jeanzay/launch_pid.sh --x2 audio             # text+audio
#   bash pareto_ssl/multibench/pid_analysis/jeanzay/launch_pid.sh --no-shapes            # skip image section
#   bash pareto_ssl/multibench/pid_analysis/jeanzay/launch_pid.sh --x2 audio --no-shapes

SKIP_SHAPES=""
X2_MODALITY="vision"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-shapes) SKIP_SHAPES="--skip-shapes"; shift ;;
        --x2)        X2_MODALITY="$2";            shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

export SKIP_SHAPES
export X2_MODALITY

echo "Submitting PID job: X2=${X2_MODALITY}  skip_shapes=${SKIP_SHAPES:-none}"
sbatch pareto_ssl/multibench/pid_analysis/jeanzay/pid_analysis.slurm
echo "Job submitted. Monitor with: squeue -u \$USER"
echo "Logs: /lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/pid_analysis_<jobid>.out"
