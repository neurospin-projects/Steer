#!/bin/bash
# Launch the 15-shapes trifeature benchmark on Jean Zay — one SLURM job PER
# METHOD (named after that method, so squeue/sacct show pass/fail per method
# directly), each training into its own private folder so concurrent jobs
# never touch the same results.json (no race condition). Once every job has
# finished, run merge_results.py to combine them into the final
# pareto_ssl/results_15shapes/results.json (with Pareto metrics recomputed
# jointly across all merged methods).
#
# Usage: bash launch_benchmark_15shapes.sh [method ...]
#   method ...  : any of the 12 registered methods (default: the 8 below, i.e.
#                 replicate pareto_ssl/results_15shapes/results.json exactly)
#
#   Default 8 (rosette reference, see
#   pareto_ssl/results_15shapes/runs/run_20260622_170817/run_log.txt):
#     simclr_both clip gmc comm factorcl_heads factorcl
#     simclr_single_per_batch factorcl_warmup
#
#   +4 LoRA/fix3 methods (not yet in the rosette reference — add explicitly
#   once the 8-method replication above is confirmed to match):
#     simclr_lora_linear simclr_lora_curve
#     simclr_lora_enc_linear simclr_lora_enc_curve
#
# Env overrides:
#   SEED=43 bash launch_benchmark_15shapes.sh comm     # default SEED=42
#   TIME=02:00:00 bash launch_benchmark_15shapes.sh ... # override the per-job time (default below)
#
# Examples:
#   bash launch_benchmark_15shapes.sh                                   # replicate the 8 rosette methods, 8 jobs
#   bash launch_benchmark_15shapes.sh simclr_single_per_batch comm       # just these two, 2 jobs
#   bash launch_benchmark_15shapes.sh simclr_lora_curve simclr_lora_enc_curve  # LoRA, once ready
#
# After all jobs finish:
#   python pareto_ssl/trifeature/merge_results.py
set -e

DEFAULT_METHODS=(simclr_both clip gmc comm factorcl_heads factorcl simclr_single_per_batch factorcl_warmup)
KNOWN_METHODS=("${DEFAULT_METHODS[@]}" simclr_lora_linear simclr_lora_curve simclr_lora_enc_linear simclr_lora_enc_curve)

if [ "$#" -eq 0 ]; then
    METHODS=("${DEFAULT_METHODS[@]}")
else
    METHODS=("$@")
fi

# Validate requested methods against the known registry (pareto_config.yaml).
for m in "${METHODS[@]}"; do
    known=0
    for known_m in "${KNOWN_METHODS[@]}"; do
        [ "$m" = "$known_m" ] && known=1 && break
    done
    if [ "$known" -eq 0 ]; then
        echo "ERROR: unknown method '$m'. Known methods:"
        printf '  %s\n' "${KNOWN_METHODS[@]}"
        exit 1
    fi
done

SEED="${SEED:-42}"
# Per-job time (each job trains ONE method now, not several) — generous
# single tier covering fixed (~15-20 min) and lambda/LoRA (~25-35 min) methods.
TIME="${TIME:-01:30:00}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/template_benchmark_15shapes.slurm"

declare -a JOBIDS
echo "Submitting ${#METHODS[@]} job(s), one per method:"
for METHOD in "${METHODS[@]}"; do
    TMP=$(mktemp /tmp/slurm_tf15_XXXXXX.slurm)
    sed -e "s/XX_METHOD/${METHOD}/g" \
        -e "s/XX_SEED/$SEED/g" \
        -e "s/XX_TIME/$TIME/g" \
        "$TEMPLATE" > "$TMP"
    JOBID=$(sbatch "$TMP" | awk '{print $4}')
    rm "$TMP"
    JOBIDS+=("$JOBID")
    echo "  ${METHOD}: job ${JOBID}  (out_dir: pareto_ssl/results_15shapes/_parts/${METHOD})"
done

JOBID_LIST=$(IFS=,; echo "${JOBIDS[*]}")
echo ""
echo "All jobs submitted. Track them with:"
echo "  sacct -j ${JOBID_LIST} --format=JobID,JobName%25,State,ExitCode"
echo ""
echo "Once every job shows COMPLETED, merge results with:"
echo "  python pareto_ssl/trifeature/merge_results.py"
