#!/bin/bash
# Job monitoring and failure triage on TGCC. Never resubmits by itself.
#   STEER_CLUSTER=tgcc bash steer_v2/tgcc/jobs.sh list                 my queued/running jobs (ccc_mpp)
#                                         status [name-filter]         every manifest row + per-task completion
#                                         failed [name-filter]         failed tasks with a classified reason
#                                         log <job_dir> <task>         tail one task log
#                                         peek <job_id>                running job output (ccc_mpeek)
#                                         cancel <job_id>              ccc_mdel
#                                         retry <job_dir>              writes <job_dir>/retry_tasks.txt with ONLY failed tasks (submit it yourself)
source "$(dirname "$0")/../cluster/cluster_env.sh" >/dev/null
M="$STEER_BASE/manifests/jobs.tsv"
classify() {   # $1 = task log
  local f=$1
  if grep -qiE "CUDA out of memory|OutOfMemoryError" "$f"; then echo "GPU_OOM"
  elif grep -qiE "DUE TO TIME LIMIT|TIME LIMIT|walltime" "$f"; then echo "WALLTIME"
  elif grep -qiE "ModuleNotFoundError|ImportError|No module named|module: command not found" "$f"; then echo "ENVIRONMENT"
  elif grep -qiE "missing checkpoint|\[missing\]" "$f"; then echo "MISSING_CHECKPOINT"
  elif grep -qiE "FileNotFoundError|No such file|missing: " "$f"; then echo "MISSING_DATA_OR_PATH"
  elif grep -qiE "\bnan\b|inf loss|non-finite" "$f"; then echo "NUMERICAL"
  elif grep -qiE "Disk quota|No space left|Input/output error|Stale file" "$f"; then echo "FILESYSTEM"
  elif grep -qiE "AssertionError|Traceback" "$f"; then echo "IMPLEMENTATION ($(grep -E 'Error' "$f" | tail -1 | cut -c1-90))"
  else echo "UNKNOWN"; fi
}
case "$1" in
  list) ccc_mpp -u "$USER" 2>/dev/null || squeue -u "$USER" ;;
  status)
    [ -f "$M" ] || { echo "no manifest yet"; exit 0; }
    tail -n +2 "$M" | grep -- "${2:-}" | while IFS=$'\t' read -r ts exp name proj part jid jd n par h; do
      ok=$(grep -l '^0 ' "$jd"/task_*.rc 2>/dev/null | wc -l); bad=$(grep -L '^0 ' "$jd"/task_*.rc 2>/dev/null | wc -l)
      sched=$( (ccc_mpp -u "$USER" 2>/dev/null || squeue -u "$USER" 2>/dev/null) | grep -c "\b$jid\b")
      state=$([ "$sched" -gt 0 ] && echo QUEUED/RUNNING || { [ $((ok + bad)) -eq "$n" ] && echo FINISHED || echo ENDED_INCOMPLETE; })
      printf '%-32s job %-10s %-8s %-9s %3s/%-3s ok  %3s failed  %s\n' "$name" "$jid" "$part" "$proj" "$ok" "$n" "$bad" "$state"
    done ;;
  failed)
    tail -n +2 "$M" | grep -- "${2:-}" | while IFS=$'\t' read -r ts exp name proj part jid jd n par h; do
      for rc in "$jd"/task_*.rc; do [ -f "$rc" ] || continue; read -r code secs < "$rc"; [ "$code" = 0 ] && continue
        i=$(basename "$rc" .rc); i=${i#task_}
        echo "$name task $i rc=$code ($(classify "$jd/task_$i.log")) :: $(sed -n "$((i + 1))p" "$jd/tasks.txt" | cut -c1-110)"; done
      for o in "$jd"/job_*.e; do [ -s "$o" ] && grep -qiE "TIME LIMIT|CANCELLED|error" "$o" && echo "$name scheduler: $(grep -iE 'TIME LIMIT|CANCELLED|error' "$o" | head -1)"; done
    done ;;
  log) tail -n 60 "$2/task_$3.log" ;;
  peek) ccc_mpeek "$2" ;;
  cancel) ccc_mdel "$2" ;;
  retry)
    jd=$2; : > "$jd/retry_tasks.txt"
    for rc in "$jd"/task_*.rc; do read -r code _ < "$rc"; [ "$code" = 0 ] && continue; i=$(basename "$rc" .rc); i=${i#task_}; sed -n "$((i + 1))p" "$jd/tasks.txt" >> "$jd/retry_tasks.txt"; done
    n=$(( $(wc -l < "$jd/tasks.txt") )); for i in $(seq 0 $((n - 1))); do [ -f "$jd/task_$i.rc" ] || sed -n "$((i + 1))p" "$jd/tasks.txt" >> "$jd/retry_tasks.txt"; done
    echo "$(wc -l < "$jd/retry_tasks.txt") tasks -> $jd/retry_tasks.txt  (fix the cause first; then msub.sh --tasks it)" ;;
  *) sed -n 2,10p "$0" ;;
esac
