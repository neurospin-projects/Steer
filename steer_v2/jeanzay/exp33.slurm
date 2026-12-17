#!/bin/bash
# STEER V2 Experiment 33: real-world preference-steering audit on EXISTING checkpoints. No encoder is trained.
#   MODE=smoke       array 0   : every script on MOSEI s42 (V2 exclusive + V1 paper) at tiny sizes -> smoke dir
#   MODE=downstream  array 0..82 : steer_v2/jeanzay/exp33_jobs.txt line i (dataset model seed): landscapes, components,
#                                  ablations, transfer, low-label (sections 6, 7, 11, 12, 14, 15, 18)
#   MODE=encoder     array 0..82 : same list: objectives, representations, adapter ablations, functional influence (8-10, 12, 13)
#   MODE=routing     array 0..23 : V2 exclusive / unrestricted checkpoints (section 16)
#   MODE=protocol    array 0..55 : steer_v2/jeanzay/exp33_protocol_jobs.txt line i: the ORIGINAL probe.py, validation sweep,
#                                  probe_fit {valid, train} x read-out {dim, none} (Phase 1 protocol comparability)
#   MODE=protocol_consensus array : exp33_protocol_consensus_jobs.txt (generated on neurospin from the sweeps): --fixed_lam re-probe
#SBATCH --job-name=v2_exp33
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export V1_CKPT_ROOT="$SCRATCH/icml_v2/v1_ckpts/multibench"          # pushed by push_exp33_v1ckpts.sh (read-only copies)
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
export MB_DATA_CATALOG="$SCRATCH/icml_v2/mb_catalog_jz_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.json"
bash "$SCRATCH/icml_v2/steer_v2/jeanzay/mb_catalog_jz.sh" > "$MB_DATA_CATALOG"
cd "$STEER_V1_ROOT"
E="$SCRATCH/icml_v2/steer_v2/exp33_real_world_audit"
J="$SCRATCH/icml_v2/steer_v2/jeanzay"
OUT="$STEER_V2_OUT/exp33_real_world_audit/${EXP33_DATE:?set EXP33_DATE}"
line() { sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1"; }
cap() { [ "$1" = avmnist ] && echo "--comp-train-cap 20000" || true; }   # AV-MNIST: 55k x 10 classes; section-11 component probes only
case "$MODE" in
  smoke)
    S="$OUT/smoke"
    python "$E/downstream.py" --dataset mosei --model V2_exclusive --seed 42 --out "$S/downstream" --max-train 1500 --blocks landscape,transfer,ablation,lowlabel
    python "$E/downstream.py" --dataset mosei --model V1_paper --seed 42 --out "$S/downstream" --max-train 1500 --blocks landscape
    python "$E/downstream.py" --dataset avmnist --model V2_plain --seed 42 --out "$S/downstream" --max-train 1500 --blocks landscape,lowlabel
    python "$E/encoder_diag.py" --dataset mosei --model V2_exclusive --seed 42 --out "$S/encoder" --val-batches 2 --train-batches 2 --n-rep 200 --side 4
    python "$E/encoder_diag.py" --dataset avmnist --model V2_exclusive --seed 42 --out "$S/encoder" --val-batches 2 --train-batches 2 --n-rep 200 --side 4
    python "$E/routing_audit.py" --dataset mosei --model V2_exclusive --seed 42 --out "$S/routing" --n-batches 1
    python "$E/analyze_exp33.py" --root "$S"
    echo "SMOKE OK" ;;
  downstream)
    read -r ds model seed < <(line "$J/exp33_jobs.txt"); [ -n "$ds" ] || exit 0
    python "$E/downstream.py" --dataset "$ds" --model "$model" --seed "$seed" --out "$OUT/downstream" $(cap "$ds") ;;
  encoder)
    read -r ds model seed < <(line "$J/exp33_jobs.txt"); [ -n "$ds" ] || exit 0
    python "$E/encoder_diag.py" --dataset "$ds" --model "$model" --seed "$seed" --out "$OUT/encoder" ;;
  routing)
    read -r ds model seed < <(grep -E " V2_(exclusive|unrestricted) " "$J/exp33_jobs.txt" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p"); [ -n "$ds" ] || exit 0
    python "$E/routing_audit.py" --dataset "$ds" --model "$model" --seed "$seed" --out "$OUT/routing" ;;
  protocol)
    read -r ds model seed < <(line "$J/exp33_protocol_jobs.txt"); [ -n "$ds" ] || exit 0
    d=$(python "$E/registry33.py" "$ds" "$model" "$seed")
    for fit in valid train; do for ro in dim none; do
      python pareto_ssl/multibench/probe.py --enc_dir "$d" --dataset "$ds" --approach 5 --mode validation --film_mode simplex_enc_decomp_R \
        --readout "$ro" --probe_fit "$fit" --no_cka --out_dir "$OUT/protocol/$ds/${model}_s${seed}/fit_${fit}/ro_${ro}"
    done; done ;;
  protocol_consensus)
    read -r ds model seed fit ro lam < <(line "$J/exp33_protocol_consensus_jobs.txt"); [ -n "$ds" ] || exit 0
    d=$(python "$E/registry33.py" "$ds" "$model" "$seed")
    python pareto_ssl/multibench/probe.py --enc_dir "$d" --dataset "$ds" --approach 5 --mode validation --film_mode simplex_enc_decomp_R \
      --readout "$ro" --probe_fit "$fit" --no_cka --fixed_lam "$lam" --out_dir "$OUT/protocol/$ds/${model}_s${seed}/fit_${fit}/ro_${ro}" ;;
  *) echo "MODE must be smoke|downstream|encoder|routing|protocol|protocol_consensus"; exit 1 ;;
esac
rm -f "$MB_DATA_CATALOG"
