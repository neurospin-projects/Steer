#!/bin/bash
# Placement x strength ablation: "why not condition everything?"
#
#   placement : enc (encoder only) | proj (heads only) | both
#   strength  : lora_alpha, applied per site
#
# Selection is on the VALIDATION split (records 2400-2600); the test split is touched
# only by the final winner runs, so choosing among 9 configurations cannot leak.
#
#   bash pareto_ssl/trifeature/jeanzay/launch_placement_ablation.sh              # sweep, 3 seeds, val
#   STAGE=test PLACEMENTS="enc:8 both:4" SEEDS="42 43 44 45 46" bash ...         # winners, 5 seeds, test
#   DRY=1 bash ...
#
# Results: pareto_ssl/tri_ablation/<stage>/_parts/<placement>_a<alpha>_s<seed>
# Each run records the ACHIEVED dW/W per site in train_meta.json -- alpha does not pin it
# (the both arm reached 1.47 at the alpha the enc arm runs 0.20 at), so rows are compared
# against measured strength, not nominal alpha.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE=${STAGE:-sweep}                       # sweep -> eval on val | test -> eval on test
EVAL_SPLIT=$([ "$STAGE" = "test" ] && echo test || echo val)
PLACEMENTS=${PLACEMENTS:-"enc:2 enc:4 enc:8 proj:2 proj:4 proj:8 both:2 both:4 both:8"}
SEEDS=${SEEDS:-"42 43 44"}
LAM_CLUB=${LAM_CLUB:-0.5}
DATA_DIR=${DATA_DIR:-CoMM/data/tri15_corr00}
TIME=${TIME:-03:00:00}
DRY=${DRY:-0}

n=0
for spec in $PLACEMENTS; do
  place=${spec%%:*}; alpha=${spec##*:}
  case "$place" in
    enc)  METHOD=simclr_simplex_enc_decomp_R;  A_ENC=$alpha; A_HEAD="" ;;
    proj) METHOD=simclr_simplex_proj_decomp_R; A_ENC="";     A_HEAD=$alpha ;;
    both) METHOD=simclr_simplex_both_decomp_R; A_ENC=$alpha; A_HEAD=$alpha ;;
    *) echo "unknown placement '$place' (enc|proj|both)"; exit 1 ;;
  esac
  for s in $SEEDS; do
    OUT="pareto_ssl/tri_ablation/${STAGE}/_parts/${place}_a${alpha}_s${s}"
    if [ "$DRY" = "1" ]; then
        echo "  would submit ${place} alpha=${alpha} seed=${s} eval=${EVAL_SPLIT} -> $OUT"
        n=$((n+1)); continue
    fi
    sbatch --job-name="tabl_${place}_a${alpha}_s${s}" --time="$TIME" \
           --export=ALL,ABL_METHOD="$METHOD",ABL_OUT="$OUT",ABL_SEED="$s",ABL_ALPHA_ENC="$A_ENC",ABL_ALPHA_HEAD="$A_HEAD",ABL_EVAL="$EVAL_SPLIT",ABL_LAM_CLUB="$LAM_CLUB",ABL_DATA="$DATA_DIR" \
           "$HERE/placement_ablation.slurm"
    n=$((n+1))
  done
done
echo "$n job(s) [stage=$STAGE, eval on $EVAL_SPLIT] -> pareto_ssl/tri_ablation/${STAGE}/_parts"
