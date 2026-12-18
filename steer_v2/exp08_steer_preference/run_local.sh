#!/bin/bash
# Exp08 local launcher (H100). Jobs run LANES at a time; each writes its own log.
#   PHASES="1 2 3 4"  1 = train priority (cond, off, fixed R/U1/U2/C) x SEEDS
#                     2 = train fixed midpoints (RU1, RU2, U1U2) x SEEDS
#                     3 = probes (best + final of every exp08 checkpoint)   4 = summary
# Usage: cd <Program> ; bash steer_v2/exp08_steer_preference/run_local.sh
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-general_env/bin/python3}
E=steer_v2/exp08_steer_preference
PHASES=${PHASES:-"1 2 3 4"}
SEEDS=${SEEDS:-"42 43 44"}
LANES=${LANES:-6}
DATE=${DATE:-$(date +%Y%m%d)}
LOG=icml_outputs/logs/exp08_$(date +%Y%m%d_%H%M%S); mkdir -p "$LOG"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
echo "logs -> $LOG"
run_jobs() {  # stdin: "name<TAB>command" lines
  while IFS=$'\t' read -r name cmd; do printf '%s\0' "$cmd > $LOG/$name.log 2>&1 && echo done $name || echo FAILED $name"; done \
    | xargs -0 -P "$LANES" -I{} bash -c "{}"
}
jobs_train() {
  for p in "$@"; do for s in $SEEDS; do
    case $p in
      cond|off) printf 'train_%s_s%s\t%s %s/train.py --arm %s --seed %s\n' "$p" "$s" "$PY" "$E" "$p" "$s" ;;
      *)        printf 'train_fixed_%s_s%s\t%s %s/train.py --arm fixed --lam %s --seed %s\n' "$p" "$s" "$PY" "$E" "$p" "$s" ;;
    esac
  done; done
}
for ph in $PHASES; do
  echo "=== phase $ph  $(date)"
  case $ph in
    1) jobs_train cond off R U1 U2 C | run_jobs ;;
    2) jobs_train RU1 RU2 U1U2 | run_jobs ;;
    3) for ck in $(ls -d icml_outputs/checkpoints/exp08_cond_s* icml_outputs/checkpoints/exp08_off_s* icml_outputs/checkpoints/exp08_fixed_* 2>/dev/null); do
         [ -f "$ck/config.json" ] || { echo "skip $ck (no config.json: training incomplete)"; continue; }
         for w in best final; do printf 'probe_%s_%s\t%s %s/probe.py --ckpt %s --which %s --date %s\n' "$(basename $ck)" "$w" "$PY" "$E" "$ck" "$w" "$DATE"; done
       done | run_jobs ;;
    4) $PY $E/analyze.py --probes icml_outputs/exp08_steer_preference_diagnosis/${DATE}_probes > "$LOG/summary.log" 2>&1 && echo summary ok || echo summary FAILED ;;
  esac
done
echo "=== DONE $(date)" | tee "$LOG/DONE"
