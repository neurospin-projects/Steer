#!/bin/bash
# STEER V2 Exp27h: the Exp27 D recipe (unified mined U1 + exclusive adapter routing, unrestricted backbone, 9,600 pairs,
# PaLoRA, 200 epochs, cwes) with 64-d heads (encoder 512, heads 512 -> 128 -> 64) and / or 5 preferences per step.
# Reference D = exp27_cond_d9600unifullexcl (probes ${EXP27_DATE}_probes). Submitted by submit_exp27h.sh.
#   MODE=train    array 0..8  : H (64-d heads, 15 prefs) | Hp5 (64-d heads, 5 prefs) | Dp5 (256-d heads, 5 prefs) x seeds 42-44
#   MODE=probe    array 0..35 : run i/4 at best | cwes | final | cwes on 9,600 labels (probe.py --exp exp27)
#   MODE=summary  single      : pair identity, analyze_datascale --decisions exp27h, specialisation audit, information bounds
#SBATCH --job-name=v2_exp27h
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot"
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
E=steer_v2/exp08_steer_preference
X=steer_v2/exp14_datascale
XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp27_exclusive_routing"
COMMON=(--exp exp27 --arm cond --schedule palora --placement all --epochs 200 --cwes --extra-train "$XD" --samples-per-epoch 2400
        --routing exclusive --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified)
H64=(--proj 64 --head-hidden 128)
NAMES=(exp27_cond_d9600unifullexcl_h64 exp27_cond_d9600unifullexcl_h64_p5 exp27_cond_d9600unifullexcl_p5)
RUNS=(); for i in 0 1 2; do for s in 42 43 44; do RUNS+=("$i $s"); done; done
W4=(best cwes final cwesX)
case "$MODE" in
  train)
    read -r I S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train ${NAMES[$I]} s$S on $(hostname)"
    case "$I" in
      0) python $E/train.py "${COMMON[@]}" "${H64[@]}" --variant d9600unifullexcl_h64 --seed "$S" ;;
      1) python $E/train.py "${COMMON[@]}" "${H64[@]}" --prefs-per-step 5 --variant d9600unifullexcl_h64_p5 --seed "$S" ;;
      2) python $E/train.py "${COMMON[@]}" --prefs-per-step 5 --variant d9600unifullexcl_p5 --seed "$S" ;;
    esac ;;
  probe)
    read -r I S <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 4))]}"; W=${W4[$((SLURM_ARRAY_TASK_ID % 4))]}
    N="${NAMES[$I]}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    if [ "$W" = cwesX ]; then python $E/probe.py --exp exp27 --ckpt "$CK/$N" --which cwes --probe-train expanded --date "$H_DATE"
    else python $E/probe.py --exp exp27 --ckpt "$CK/$N" --which "$W" --date "$H_DATE"; fi ;;
  summary)
    S_OUT="$O/${H_DATE}_summary_h64_p5"
    python $X/pair_identity.py --ckpts $(for i in 0 1 2; do for s in 42 43 44; do echo "$CK/${NAMES[$i]}_s$s"; done; done) --which best cwes final \
      --out "$O/${H_DATE}_pair_identity_h64_p5.json"
    python $X/analyze_datascale.py --decisions exp27h --root "$STEER_V2_OUT" --probes "$O/${EXP27_DATE}_probes" "$O/${H_DATE}_probes" \
      --pairs "$O/${EXP27_DATE}_pair_identity.json" "$O/${H_DATE}_pair_identity_h64_p5.json" --out "$S_OUT"
    SPEC=(); for s in 42 43 44; do SPEC+=("exp27_cond_d9600unifullexcl_s$s"); for n in "${NAMES[@]}"; do SPEC+=("${n}_s$s"); done; done
    python steer_v2/exp27_exclusive_routing/audit_specialisation.py --ckpts "$CK" --runs "${SPEC[@]}" --out "$S_OUT/specialisation"
    for LAMV in U1 R C; do
      python steer_v2/exp22_mined_positives/info_analysis.py --ckpts "$CK" --which cwes --lam "$LAMV" \
        --models D=exp27_cond_d9600unifullexcl H=exp27_cond_d9600unifullexcl_h64 Hp5=exp27_cond_d9600unifullexcl_h64_p5 Dp5=exp27_cond_d9600unifullexcl_p5 \
        --out "$S_OUT/info_at_${LAMV}"
    done ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
