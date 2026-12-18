#!/bin/bash
# Submit a TASK FILE (one shell command per line) as ONE TGCC job that runs the tasks P at a time on one node / one GPU.
# Writes the job script, submits it with ccc_msub, and appends a row to the experiment manifest. Never resubmits on its own.
#   STEER_CLUSTER=tgcc bash steer_v2/tgcc/msub.sh --name exp33_ds_mosei --tasks tasks.txt --parallel 3 --hours 12 [--gpu|--cpu]
#        [--minutes M] [--partition v100l] [--project gen13800] [--cpus 36] [--qos test (<= 30 min, 2 jobs)|long (<= 3 days)] [--after <jobid> (start after it ends)] [--dry]
set -e
source "$(dirname "$0")/../cluster/cluster_env.sh"
NAME=; TASKS=; PAR=1; HOURS=2; MIN=; AFTER=; KIND=gpu; PART=; PROJ="$STEER_PROJECT"; CPUS=; QOS=; DRY=0; EXP=
while [ $# -gt 0 ]; do case "$1" in
  --name) NAME=$2; shift 2;; --tasks) TASKS=$(readlink -f "$2"); shift 2;; --parallel) PAR=$2; shift 2;; --hours) HOURS=$2; shift 2;; --minutes) MIN=$2; shift 2;; --after) AFTER=$2; shift 2;;
  --gpu) KIND=gpu; shift;; --cpu) KIND=cpu; shift;; --partition) PART=$2; shift 2;; --project) PROJ=$2; shift 2;; --cpus) CPUS=$2; shift 2;;
  --qos) QOS=$2; shift 2;; --exp) EXP=$2; shift 2;; --dry) DRY=1; shift;; *) echo "unknown option $1"; exit 1;; esac; done
[ -n "$NAME" ] && [ -f "$TASKS" ] || { echo "need --name and an existing --tasks file"; exit 1; }
[ -n "$PART" ] || { [ $KIND = gpu ] && PART=$STEER_GPU_PARTITION || PART=$STEER_CPU_PARTITION; }
if [ -z "$CPUS" ]; then case $PART in v100l|v100l-os) CPUS=36;; v100xl) CPUS=72;; v100) CPUS=10;; rome) CPUS=32;; *) CPUS=8;; esac; fi
TS=$(date +%Y%m%d_%H%M%S); JD="$STEER_LOGS/$NAME.$TS"; mkdir -p "$JD"; cp "$TASKS" "$JD/tasks.txt"
N=$(grep -cve '^\s*$' "$JD/tasks.txt")
cat > "$JD/job.msub" <<JOB
#!/bin/bash
#MSUB -r $NAME
#MSUB -o $JD/job_%I.o
#MSUB -e $JD/job_%I.e
#MSUB -q $PART
#MSUB -A $PROJ
#MSUB -T $( [ -n "$MIN" ] && echo $((MIN * 60)) || echo $((HOURS * 3600)) )
#MSUB -n 1
#MSUB -c $CPUS
#MSUB -m work,scratch
$( [ -n "$QOS" ] && echo "#MSUB -Q $QOS" )
$( [ $KIND = gpu ] && [ -n "$STEER_GPU_DIRECTIVE" ] && echo "$STEER_GPU_DIRECTIVE" )
set -o pipefail
export STEER_CLUSTER=$STEER_CLUSTER
source "$STEER_ROOT/steer_v2/cluster/cluster_env.sh"
steer_activate
export OMP_NUM_THREADS=\$(( $CPUS / $PAR > 0 ? $CPUS / $PAR : 1 ))
cd "$STEER_V1_ROOT"
echo "job \$SLURM_JOB_ID on \$(hostname) | \$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo no-gpu) | $N tasks x$PAR"
run_task() {   # \$1 = task index; output, exit code and timing per task
  i=\$1; cmd=\$(sed -n "\$((i + 1))p" "$JD/tasks.txt")
  steer_catalog "\${SLURM_JOB_ID}_\$i"
  start=\$(date +%s); bash -c "\$cmd" > "$JD/task_\$i.log" 2>&1; rc=\$?
  echo "\$rc \$(( \$(date +%s) - start ))" > "$JD/task_\$i.rc"; rm -f "\$MB_DATA_CATALOG"; return 0
}
export -f run_task steer_catalog; export JD="$JD"   # the job directory, visible to every task (the smoke gate reads its sibling exit codes)
# all tasks run inside ONE launcher step (TGCC: ccc_mprun -n 1 -c <cpus>); processes started inside inherit its setup
$( [ -n "$STEER_LAUNCH" ] && echo "$STEER_LAUNCH $CPUS " )bash -c "seq 0 $((N - 1)) | xargs -P $PAR -I{} bash -c 'run_task {}'"
echo "done: \$(grep -l '^0 ' $JD/task_*.rc 2>/dev/null | wc -l)/$N tasks exit 0"
JOB
if [ $DRY = 1 ]; then echo "dry run: $JD/job.msub"; cat "$JD/job.msub"; exit 0; fi
OUT=$(ccc_msub ${AFTER:+-a $AFTER} "$JD/job.msub" 2>&1); echo "$OUT"
JID=$(echo "$OUT" | grep -oE '[0-9]{5,}' | tail -1)
M="$STEER_BASE/manifests/jobs.tsv"; mkdir -p "$(dirname "$M")"
[ -f "$M" ] || printf 'submitted\texp\tname\tproject\tpartition\tjob_id\tjob_dir\tn_tasks\tparallel\thours\n' > "$M"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$TS" "${EXP:-$NAME}" "$NAME" "$PROJ" "$PART" "${JID:-SUBMIT_FAILED}" "$JD" "$N" "$PAR" "$HOURS" >> "$M"
echo "manifest: $M"
