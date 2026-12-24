#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/diag_steer_exp50_penalty.sh
# Copies the final weights of six finished Trifeature runs from Jean Zay, then measures the removal penalty on the local GPU (three processes). No model is trained or changed. Finished parts are skipped.
P=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program; cd "$P" || exit 1; J=icml_outputs/jeanzay; O=$J/steer_exp50/diag; mkdir -p "$O"
rsync -az --prune-empty-dirs --exclude='snapshots/' --exclude='state.*' --include='steer_exp50_[ABCD]_s42/' --include='steer_exp50_heads_[AB]_s42/' --include='*.pth' --include='config.json' --include='DONE' --exclude='*' jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/checkpoints/ "$J/checkpoints/" || { echo "copy failed"; exit 1; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3 TF_ENABLE_ONEDNN_OPTS=0; q=()
for r in "steer_exp50_A_s42 steer_exp50_B_s42" "steer_exp50_C_s42 steer_exp50_D_s42" "steer_exp50_heads_A_s42 steer_exp50_heads_B_s42"; do python3 steer_v2/steer_exp50/diag50.py --ck "$J/checkpoints" --out "$O" --n-jobs 12 --workers 8 --runs $r > "$O/log_${r%% *}.txt" 2>&1 & q+=($!); done
f=0; for i in "${q[@]}"; do wait "$i" || f=1; done; [ $f = 0 ] || { echo "a part failed:"; tail -n 5 "$O"/log_*.txt; exit 1; }
python3 steer_v2/steer_exp50/analyze_diag50.py --dir "$O"
