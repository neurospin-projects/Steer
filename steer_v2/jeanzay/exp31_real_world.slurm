#!/bin/bash
# STEER V2 Exp31 (Phase 3): STEER V2 on the paper's MultiBench datasets + preference-independent / unrestricted controls.
# Code: our trainer on top of the V1 MultiBench code (read-only copy in $SCRATCH/icml_v2/v1_snapshot), data located by a
# catalog generated from $MB_DATA_DIR (default $SCRATCH/data/multibench). Evaluation: the V1 probe
# (pareto_ssl/multibench/probe.py) unchanged. Submitted by submit_exp31.sh.
#   MODE=smoke  array 0..3  : per dataset: exact-routing check on a real batch, 2-batch training, V1 probe on that checkpoint
#   MODE=train  array 0..47 : 4 datasets x 4 arms x seeds 42-44
#   MODE=probe  array 0..47 : V1 probe, validation mode, probe_fit train; read-out none (STEER V2) and dim (adaptive control)
#   MODE=train_m5 / probe_m5 array 0..11 : AV-MNIST, 5 preferences per update (balanced PrefCycle): {exclusive, none} x CLUB {0.25, 0.5} x seeds
#SBATCH --job-name=v2_exp31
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
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot"         # V1 code (incl. pareto_ssl/multibench, CoMM), read-only copy
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
export MB_DATA_CATALOG="$SCRATCH/icml_v2/mb_catalog_jz_${SLURM_JOB_ID}.json"   # per job: a shared file was read mid-rewrite by concurrent array tasks (2 consensus probes failed)
bash "$SCRATCH/icml_v2/steer_v2/jeanzay/mb_catalog_jz.sh" > "$MB_DATA_CATALOG"
cd "$STEER_V1_ROOT"                                 # relative data paths of the V1 catalog resolve from here
TR="$SCRATCH/icml_v2/steer_v2/exp31_real_world"
CK="$STEER_V2_OUT/exp31_real_world/checkpoints"
DS=(mosei mosei_multitask humor avmnist)
ARMS=("cond --routing exclusive --loss-weight pref" "cond --routing none --loss-weight pref" "fixedC --routing exclusive --loss-weight pref" "plain --routing none --loss-weight pref")
NAMES=(steerv2_exclusive_pref steerv2_none_pref steerv2_fixedC steerv2_plain)
LC=0.25                                             # the reported MultiBench CLUB weight (lc025) on every dataset
probe_one() {   # $1 dataset  $2 checkpoint dir  $3 readout  $4 extra args
  # --film_mode: run_validation takes the mode from the CLI (default none = preference-blind), not from train_meta (smoke 2026-12-16)
  # --no_cka: V1's backbone-CKA diagnostic calls the conditioned encoder without a preference and crashes (smoke 2026-12-15)
  python pareto_ssl/multibench/probe.py --enc_dir "$2" --dataset "$1" --approach 5 --mode validation --film_mode simplex_enc_decomp_R --readout "$3" --probe_fit train --no_cka \
    --out_dir "$STEER_V2_OUT/exp31_real_world/${EXP31_DATE}_probes/$1/$(basename "$2")_ro$3" $4
}
case "$MODE" in
  smoke)
    d=${DS[$SLURM_ARRAY_TASK_ID]}
    python "$TR/verify_mb_routing.py" --dataset "$d" --batch 16
    python "$TR/train_mb_v2.py" --dataset "$d" --seed 42 --mode cond --routing exclusive --lam-club $LC --epochs 1 --max-batches 2 --tag _smoke
    probe_one "$d" "$CK/$d/steerv2_exclusive_pref_lc${LC}_smoke_seed42" none "" ;;
  train)
    I=$SLURM_ARRAY_TASK_ID; d=${DS[$((I / 12))]}; A=${ARMS[$(((I / 3) % 4))]}; S=$((42 + I % 3)); read -r MO REST <<< "$A"
    python "$TR/train_mb_v2.py" --dataset "$d" --seed $S --mode $MO $REST --lam-club $LC ;;
  probe)
    I=$SLURM_ARRAY_TASK_ID; d=${DS[$((I / 12))]}; J=$(((I / 3) % 4)); S=$((42 + I % 3))
    C="$CK/$d/${NAMES[$J]}_lc${LC}_seed$S"
    [ -f "$C/train_meta.json" ] || { echo "SKIP: $C not trained"; exit 0; }
    case $J in
      2) probe_one "$d" "$C" none "--fixed_lam 0.333333,0.333333,0.333334" ;;   # matched-capacity: read at its training preference
      3) probe_one "$d" "$C" none "" ;;                                          # plain: preference-independent
      *) probe_one "$d" "$C" none ""; probe_one "$d" "$C" dim "" ;;              # STEER V2 fixed read-out + adaptive read-out control
    esac
    # validation-selected (cwes) checkpoint, when the run produced one: reported separately from the final checkpoint
    if [ -f "$C/cwes/train_meta.json" ]; then
      case $J in 2) probe_one "$d" "$C/cwes" none "--fixed_lam 0.333333,0.333333,0.333334" ;; *) probe_one "$d" "$C/cwes" none "" ;; esac
    fi ;;
  smoke_resume)   # resume exactness: uninterrupted 3-epoch run vs the same run interrupted after epoch 2 and resumed
    A=(--dataset avmnist --seed 42 --mode cond --routing exclusive --lam-club $LC --epochs 3 --max-batches 3 --ckpt-every 1)
    python "$TR/train_mb_v2.py" "${A[@]}" --tag _rsA
    python "$TR/train_mb_v2.py" "${A[@]}" --tag _rsB --stop-after-epoch 2
    python "$TR/train_mb_v2.py" "${A[@]}" --tag _rsB
    python - "$CK/avmnist" <<'PY'
import sys, os, torch, json
d = sys.argv[1]; a, b = [os.path.join(d, f"steerv2_exclusive_pref_lc0.25_rs{x}_seed42") for x in "AB"]
diff = max(float((torch.load(os.path.join(a, f), map_location="cpu")[k] - torch.load(os.path.join(b, f), map_location="cpu")[k]).abs().max())
           for f in ("enc_v.pth", "enc_t.pth", "proj_v_u.pth", "proj_t_r.pth") for k in torch.load(os.path.join(a, f), map_location="cpu"))
la, lb = json.load(open(os.path.join(a, "train_log.json"))), json.load(open(os.path.join(b, "train_log.json")))
print(f"RESUME CHECK: max |weight diff| uninterrupted vs resumed = {diff:.3e}; epochs {len(la)} / {len(lb)}; "
      f"val L_U2 last {la[-1]['val_L_U2']:.5f} / {lb[-1]['val_L_U2']:.5f}; cwes dir exists: {os.path.exists(os.path.join(a, 'cwes', 'train_meta.json'))}")
PY
    ;;
  probe_consensus)   # paper protocol: re-probe every seed at the ONE consensus lambda (consensus_pick rule on validation)
    read -r ds run ro lam < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SCRATCH/icml_v2/steer_v2/jeanzay/exp31_consensus_jobs.txt")
    [ -n "$ds" ] || { echo "no job $SLURM_ARRAY_TASK_ID"; exit 0; }
    probe_one "$ds" "$CK/$ds/$run" "$ro" "--fixed_lam $lam" ;;
  train_m5)   # AV-MNIST, 5 preferences per update (V1 balanced PrefCycle, as the paper's _m5 rows): arm x CLUB x seed
    I=$SLURM_ARRAY_TASK_ID; R5=(exclusive none); C5=(0.25 0.5); S=$((42 + I % 3))
    python "$TR/train_mb_v2.py" --dataset avmnist --seed $S --mode cond --routing ${R5[$((I / 6))]} --loss-weight pref \
      --lam-club ${C5[$(((I / 3) % 2))]} --prefs-per-update 5 ;;
  probe_m5)
    I=$SLURM_ARRAY_TASK_ID; R5=(exclusive none); C5=(0.25 0.5); S=$((42 + I % 3))
    C="$CK/avmnist/steerv2_${R5[$((I / 6))]}_pref_lc${C5[$(((I / 3) % 2))]}_m5_seed$S"
    [ -f "$C/train_meta.json" ] || { echo "SKIP: $C not trained"; exit 0; }
    probe_one avmnist "$C" none ""; probe_one avmnist "$C" dim ""
    [ -f "$C/cwes/train_meta.json" ] && probe_one avmnist "$C/cwes" none "" ;;
  *) echo "MODE must be smoke|smoke_resume|train|probe|probe_consensus|train_m5|probe_m5"; exit 1 ;;
esac
