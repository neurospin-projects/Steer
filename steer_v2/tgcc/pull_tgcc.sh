#!/bin/bash
# Pull TGCC results to NEUROSPIN (run on rosette; reuses the shared `ssh tgcc` login). Never deletes anything locally.
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/tgcc/pull_tgcc.sh
# -> icml_outputs/tgcc/{logs, manifests, icml_outputs_tests, icml_outputs/<experiment results>, envs/*freeze*}
B=/ccc/work/cont003/gen13800/baroudch/STEER
L=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/tgcc
mkdir -p "$L"
# fail loudly if TGCC is unreachable (a stale shared connection makes every rsync fail silently)
if ! timeout 60 ssh tgcc true; then
  echo "CANNOT REACH TGCC. If a shared connection went stale: ssh -O exit tgcc; ssh tgcc   (password once), then rerun this pull."; exit 1
fi
R="rsync -az --prune-empty-dirs --itemize-changes"
$R tgcc:$B/logs/ "$L/logs/" | grep -v '/$'
$R tgcc:$B/manifests/ "$L/manifests/" | grep -v '/$'
$R --exclude='*.pth' --exclude='*.pt' tgcc:$B/icml_outputs_tests/ "$L/icml_outputs_tests/" 2>/dev/null | grep -v '/$'
$R --include='*/' --include='exp33_real_world_audit/***' --exclude='*' tgcc:$B/icml_outputs/ "$L/icml_outputs/" | grep -v '/$'
$R --include='steer_freeze_*.txt' --exclude='*' tgcc:$B/envs/ "$L/envs/" 2>/dev/null | grep -v '/$'
ssh tgcc "sacct -u \$USER -S \$(date -d '-3 days' +%F) --format=JobID%14,JobName%22,Partition%8,Account%10,State%12,ExitCode,Elapsed,AllocTRES%55 2>&1; ls -d $B/envs/steer 2>&1" > "$L/sacct_last3days.txt"
echo "pulled -> $L"
