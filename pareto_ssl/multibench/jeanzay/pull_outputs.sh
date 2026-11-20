#!/bin/bash
# Mirror everything we work on from Jean-Zay back to neurospin.
#
# Run FROM a neurospin machine that can SSH to Jean-Zay:
#   bash pareto_ssl/multibench/jeanzay/pull_outputs.sh          # loop every 120s
#   ONCE=1 bash pareto_ssl/multibench/jeanzay/pull_outputs.sh   # single pass
#
# PREREQ: SSH KEY auth to Jean-Zay (no password), otherwise it prompts every cycle:
#   ssh-copy-id jeanzay     # one time (uses the ~/.ssh/config alias)
# (and your neurospin IP must be registered with IDRIS, else connections time out).
#
# WHAT IT PULLS
#   1. $SCRATCH/Output/                     -> multibench/trifeature outputs, TB events, logs
#   2. .../pareto_ssl/results_15shapes_jeanzay/  -> TRIFEATURE results.json + _parts/<method>_s<seed>
#   2b. .../pareto_ssl/results_corr_sweep/       -> H2 correlation-sweep runs
#      (these live INSIDE the code tree on Jean-Zay, which is why they were missed
#       before — the trifeature slurms write to a path relative to the code dir.)
#   3. CODE=1 only: a READ-ONLY mirror of the remote .py files, for checking what
#      actually ran on the cluster.
#
# ── IMPORTANT: never pulls remote code over your local files ──────────────────
# Local is the source of truth: you edit locally and push with sync_to_jeanzay.sh.
# Pulling $SCRATCH/pareto_ssl_multibench/pareto_ssl/ onto pareto_ssl/ would silently
# overwrite local edits with whatever is on the cluster (possibly older). The code
# mirror therefore goes to a separate directory and is opt-in.
#
# Flags:
#   ONCE=1     single pass instead of the polling loop
#   SKIP_CKPT=1 exclude *.pth checkpoints (metrics only; much faster)
#   FULL=1     drop every exclusion (checkpoints AND the other skipped patterns)
#              NOTE: checkpoints are KEPT BY DEFAULT since 2026-09-21 -- Jean-Zay
#              purges $SCRATCH files untouched for ~30 days, and the mosei_multitask
#              weights were lost exactly that way. Pull them, do not rely on SCRATCH.
#   CODE=1     also mirror remote .py/.sh/.slurm into _jeanzay_code_mirror/
#   INTERVAL=n seconds between cycles (default 120)
set -u

# Every destination below is RELATIVE to the repo root, so the script must run from
# there. Invoking it from its own directory silently created
# pareto_ssl/multibench/jeanzay/pareto_ssl/... (once), and after that tree was removed
# rsync failed outright with "mkdir ... No such file or directory". Anchor on the
# script's own location instead of trusting the caller's cwd.
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$_ROOT" || { echo "cannot cd to repo root $_ROOT"; exit 1; }

# ssh alias from ~/.ssh/config (HostName jean-zay.idris.fr, User ulq59dy, ForwardAgent,
# keepalives). Spelling out user@host bypasses those settings -- ssh only matches the
# Host block against the name as typed. Override with JZ=... if needed.
JZ="${JZ:-jeanzay}"
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
REMOTE_CODE="${JZ_SCRATCH}/pareto_ssl_multibench"
INTERVAL="${INTERVAL:-120}"

LOCAL_OUT="pareto_ssl/multibench/results/Output/"
LOCAL_TRI="pareto_ssl/results_15shapes_jeanzay/"
# H2 correlation sweep writes OUTSIDE results_15shapes_jeanzay, so it was being
# missed entirely — the runs finished on Jean-Zay and never reached Neurospin.
LOCAL_CORR="pareto_ssl/results_corr_sweep/"
# Modality-pair variants (e.g. results_M3M2 = R shape / U1 colour / U2 texture) live in
# their own trees so they cannot overwrite the M1/M2 runs -- and so they need their own
# pull, or they finish on Jean-Zay and never arrive. PAIR_TREES is a space-separated
# list of directory names under the remote pareto_ssl/.
# Every variant tree that lives beside results_corr_sweep. Each new pair or augmentation
# variant writes its own directory (results_<PAIR>[_<augtag>]) so runs cannot overwrite
# each other -- which also means each must be listed here or it never leaves Jean-Zay.
# results_ablation_mech = the 5-arm x 5-seed mechanism ablation (2026-10-26). It is
# a NEW tree with no previously reported numbers in it, so pulling it onto
# pareto_ssl/results_ablation_mech/ cannot overwrite anything already in the paper.
PAIR_TREES="${PAIR_TREES:-results_M3M2 results_M3M2_m3nocolor tri_ablation results_ablation_mech}"
LOCAL_CODE_MIRROR="pareto_ssl/multibench/results/_jeanzay_code_mirror/"

# Weights are kept locally from now on (2026-09-19): every offline analysis -- probes,
# CKA, model PID, the ablation tables -- needs the .pth, and re-pulling per question wasted
# a day. Only the periodic resume snapshots are skipped: `checkpoints/` holds a resume.pth
# written every 10% of training, which is pure duplication of the final weights.
# SKIP_CKPT=1 restores the old metrics-only behaviour if the transfer is ever too big.
EXCLUDES=(--exclude='ckpt/' --exclude='checkpoints/' --exclude='resume.pth')
[ "${SKIP_CKPT:-0}" = "1" ] && EXCLUDES=(--exclude='*.pth' "${EXCLUDES[@]}")
[ "${FULL:-0}" = "1" ] && EXCLUDES=()
# The trifeature / corr-sweep / modality-pair trees are pulled WITH their weights and
# configs by default: they are bounded (~60 MB per run) and every offline analysis --
# probes, CKA, model PID -- needs the .pth plus train_meta.json to run here instead of
# on Jean-Zay. Set KEEP_CKPT=0 to fall back to metrics-only.
# The big $SCRATCH/Output/ tree is NOT included in this: it holds every multibench
# encoder ever trained (tens of GB), so it keeps the exclusions unless FULL=1.
KEEP_CKPT="${KEEP_CKPT:-1}"
CODE_EXCLUDES=("${EXCLUDES[@]}")
[ "$KEEP_CKPT" = "1" ] && CODE_EXCLUDES=()

SSH_OPTS="ssh -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"
mkdir -p "$LOCAL_OUT" "$LOCAL_TRI" "$LOCAL_CORR"
for _t in $PAIR_TREES; do mkdir -p "pareto_ssl/$_t/"; done

_pull() {   # _pull <remote> <local> [extra rsync args...]
    local rem="$1" loc="$2"; shift 2
    rsync -az --partial --timeout=60 "${EXCLUDES[@]}" "$@" \
        -e "$SSH_OPTS" "$JZ:$rem" "$loc"
}

_pull_code() {   # same, but keeps weights + configs (see KEEP_CKPT)
    local rem="$1" loc="$2"; shift 2
    rsync -az --partial --timeout=60 "${CODE_EXCLUDES[@]}" "$@" \
        -e "$SSH_OPTS" "$JZ:$rem" "$loc"
}

_cycle() {
    local ok=1
    # 1. all cluster outputs: multibench + trifeature probes, TB events, slurm logs
    _pull "${JZ_SCRATCH}/Output/" "$LOCAL_OUT" || ok=0

    # 2. trifeature results.json + per-seed _parts (inside the remote code tree)
    _pull_code "${REMOTE_CODE}/pareto_ssl/results_15shapes_jeanzay/" "$LOCAL_TRI" || ok=0
    _pull_code "${REMOTE_CODE}/pareto_ssl/results_corr_sweep/" "$LOCAL_CORR" || ok=0
    for _t in $PAIR_TREES; do
        _pull_code "${REMOTE_CODE}/pareto_ssl/${_t}/" "pareto_ssl/${_t}/" || ok=0
    done

    # 3. opt-in read-only code mirror — NEVER onto pareto_ssl/ itself
    if [ "${CODE:-0}" = "1" ]; then
        mkdir -p "$LOCAL_CODE_MIRROR"
        _pull "${REMOTE_CODE}/pareto_ssl/" "$LOCAL_CODE_MIRROR" \
            --include='*/' --include='*.py' --include='*.sh' --include='*.slurm' \
            --include='*.yaml' --include='*.json' --exclude='*' || ok=0
    fi
    return $((1 - ok))
}

echo "Mirroring from $JZ"
echo "  ${JZ_SCRATCH}/Output/                              -> $LOCAL_OUT"
echo "  ${REMOTE_CODE}/pareto_ssl/results_15shapes_jeanzay/ -> $LOCAL_TRI"
[ "${CODE:-0}" = "1" ] && echo "  ${REMOTE_CODE}/pareto_ssl/ (code, read-only)      -> $LOCAL_CODE_MIRROR"
[ "${FULL:-0}" = "1" ] && echo "  (FULL=1: including *.pth checkpoints)"

if [ "${ONCE:-0}" = "1" ]; then
    if _cycle; then
        echo "[$(date '+%H:%M:%S')] synced"
        echo "  trifeature parts now local: $(ls -d ${LOCAL_TRI}_parts/*/ 2>/dev/null | wc -l)"
    else
        echo "[$(date '+%H:%M:%S')] one or more rsync steps failed"; exit 1
    fi
    exit 0
fi

echo "Polling every ${INTERVAL}s (Ctrl-C to stop)"
while true; do
    if _cycle; then echo "[$(date '+%H:%M:%S')] synced"
    else echo "[$(date '+%H:%M:%S')] rsync failed (network/host); retrying after ${INTERVAL}s"; fi
    sleep "$INTERVAL"
done
