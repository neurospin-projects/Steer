#!/bin/bash
# Overnight Exp33 launch on TGCC, self-gating:
#   1. smoke job (all Exp33 scripts at small sizes + the analysis); its LAST task writes SMOKE_OK only if every other task exited 0
#   2. full Exp33 jobs, queued AFTER the smoke job (ccc_msub -a), each task first checks SMOKE_OK and exits in seconds without it
# Task files are split into chunks so jobs spread over idle v100l nodes and stay well inside the 24 h normal QoS.
#   cd /ccc/work/cont003/gen13800/baroudch/STEER/repo && STEER_CLUSTER=tgcc EXP33_DATE=20261218 bash steer_v2/tgcc/submit_exp33_tgcc.sh
set -e
source "$(dirname "$0")/../cluster/cluster_env.sh"
: "${EXP33_DATE:?set EXP33_DATE}"
S="$STEER_ROOT/steer_v2"; T="$STEER_BASE/tasks"; O="$STEER_V2_OUT/exp33_real_world_audit/$EXP33_DATE"
bash "$S/tgcc/make_tasks.sh" >/dev/null
mkdir -p "$O/smoke" "$T/exp33_chunks"; rm -f "$O/smoke/SMOKE_OK"
# smoke + gate line (runs last, sequentially: sees every earlier task's exit code)
cp "$T/exp33_smoke.txt" "$T/exp33_smoke_gated.txt"
echo "bad=0; for f in \$JD/task_*.rc; do read c _ < \$f; [ \"\$c\" = 0 ] || bad=\$((bad+1)); done; echo \"failed smoke tasks: \$bad\"; [ \$bad = 0 ] && touch $O/smoke/SMOKE_OK && echo SMOKE_OK" >> "$T/exp33_smoke_gated.txt"
sm=$(bash "$S/tgcc/msub.sh" --name exp33_smoke --tasks "$T/exp33_smoke_gated.txt" --hours 3 --exp exp33 | grep -oE 'Session [0-9]+' | grep -oE '[0-9]+')
[ -n "$sm" ] || { echo "smoke submission failed"; exit 1; }
echo "smoke job $sm"
GUARD="[ -f $O/smoke/SMOKE_OK ] || { echo 'Exp33 smoke did not pass: skipping'; exit 3; };"
sub() {   # $1 part  $2 dataset  $3 chunk size  $4 parallel  $5 hours
  local src="$T/exp33_$1_$2.txt"; [ -s "$src" ] || return 0
  rm -f "$T/exp33_chunks/$1_$2_"*
  sed "s#^#$GUARD #" "$src" | split -l "$3" -d - "$T/exp33_chunks/$1_$2_"
  for f in "$T/exp33_chunks/$1_$2_"*; do
    bash "$S/tgcc/msub.sh" --name "e33_$1_$2_${f##*_}" --tasks "$f" --parallel "$4" --hours "$5" --after "$sm" --exp exp33 | grep -E "Session|rror|denied" || true
  done
}
for ds in mosei mosei_multitask humor avmnist; do
  sub encoder "$ds" 8 4 20
  sub routing "$ds" 6 3 8
  sub protocol "$ds" 16 4 20
  sub downstream "$ds" $([ "$ds" = mosei_multitask ] && echo 3 || echo 6) 3 24
done
echo "submitted; manifest: $STEER_BASE/manifests/jobs.tsv ; check with: STEER_CLUSTER=tgcc bash $S/tgcc/jobs.sh status exp33"
