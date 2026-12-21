#!/bin/bash
# Rosette -> Jean-Zay control bridge (authorised by the user 2026-12-21). Every action is one explicit subcommand; nothing runs
# unless called. Uses the existing `jeanzay` SSH alias (non-interactive key) and the project's own push / pull scripts.
#   bash steer_v2/jeanzay/jz.sh push                       sync code from neurospin (push_exp08.sh)
#   bash steer_v2/jeanzay/jz.sh submit <script> [ENV=VAL..] run steer_v2/jeanzay/<script> on Jean-Zay in $SCRATCH/icml_v2 with the env
#   bash steer_v2/jeanzay/jz.sh sbatch <args...>           raw sbatch in $SCRATCH/icml_v2
#   bash steer_v2/jeanzay/jz.sh queue                      squeue (non-dependency jobs first) + count
#   bash steer_v2/jeanzay/jz.sh cancel <job name>          scancel -u $USER -n <name>  (names only, never IDs of other users)
#   bash steer_v2/jeanzay/jz.sh log <pattern> [n]          tail of the newest matching log in icml_outputs/logs
#   bash steer_v2/jeanzay/jz.sh pull <exp>                 bash steer_v2/jeanzay/pull_<exp>.sh (results back to neurospin)
set -e
P=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
R='cd $SCRATCH/icml_v2'
run() { ssh -o BatchMode=yes -o ConnectTimeout=20 jeanzay "$@"; }
case "$1" in
  push)   cd "$P" && bash steer_v2/jeanzay/push_exp08.sh > /tmp/jz_push_$$.log 2>&1 && echo "push OK ($(grep -c . /tmp/jz_push_$$.log) lines)"; rm -f /tmp/jz_push_$$.log ;;
  submit) s=$2; shift 2; run "$R && env $* bash steer_v2/jeanzay/$s" ;;
  sbatch) shift; run "$R && sbatch $*" ;;
  queue)  run 'squeue -u $USER -o "%.18i %.10j %.8T %.10M %.10l %R" | grep -v "(Dependency)"; echo "total: $(squeue -u $USER -h | wc -l) jobs ($(squeue -u $USER -h -t PD | wc -l) pending)"' ;;
  cancel) [ -n "$2" ] || { echo "job name required"; exit 1; }; run "scancel -u \$USER -n $2 && echo cancelled $2" ;;
  log)    run "$R && f=\$(ls -t icml_outputs/logs/*$2* 2>/dev/null | head -1); echo \"== \$f\"; tail -n ${3:-30} \"\$f\"" ;;
  pull)   cd "$P" && bash steer_v2/jeanzay/pull_$2.sh | tail -3 ;;
  *) sed -n 2,11p "$0"; exit 1 ;;
esac
