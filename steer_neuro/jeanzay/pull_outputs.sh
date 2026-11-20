#!/bin/bash
# Mirror prism_neuro training outputs from Jean-Zay back to neurospin.
#
# Run FROM a neurospin machine that can SSH to Jean-Zay:
#   bash prism_neuro/jeanzay/pull_outputs.sh          # loop every 120s
#   ONCE=1 bash prism_neuro/jeanzay/pull_outputs.sh   # single pass
#
# PREREQ: SSH key auth to Jean-Zay (no password), otherwise it prompts every cycle:
#   ssh-copy-id jeanzay     # one time (uses the ~/.ssh/config alias, same as everywhere else here)
#
# WHAT IT PULLS
#   1. $CODE_ROOT/Output_prism_neuro/          -> metrics.csv / cka.csv /
#      args.json / embeddings_ukb_grid/ per checkpoint (checkpoints
#      themselves skipped by default -- see FULL=1)
#   2. $CODE_ROOT/prism_neuro/logs/            -> slurm .out/.err (every
#      #SBATCH --output/--error is logs/%x_%j.{out,err} now, not the code dir)
#   3. $CODE_ROOT/prism_neuro/results/         -> per-config eval results
#      (results/per_config/*.csv) and merged tables (results/final_*.csv),
#      excluding results/reference_embeddings/ (that was pushed FROM here in
#      the first place, re-pulling it back would just be redundant)
#   4. $CODE_ROOT/prism_debug/                 -> SAVE_DIR_OVERRIDE debug runs
#      (metrics.csv/cka.csv/tb/ event files AND prism_neuro_final.pt -- unlike
#      #1, checkpoints ARE pulled here by default, since debug runs are meant
#      to be probed post-hoc with scratch_effrank.py etc., not just watched
#      live in TensorBoard)
#
# ── IMPORTANT: never pulls remote code over your local files ──────────────────
# Local is the source of truth: you edit locally and push with sync_to_jeanzay.sh.
# This script only pulls Output_prism_neuro/ and slurm logs, never prism_neuro/*.py.
#
# Flags:
#   ONCE=1     single pass instead of the polling loop
#   FULL=1     include prism_neuro_final.pt checkpoints (slow-ish; ~80-100MB
#              each since state_dict includes the frozen base encoders too;
#              default skips them)
#   INTERVAL=n seconds between cycles (default 120)
set -u

JZ="${JZ:-jeanzay}"  # ~/.ssh/config alias -- encodes user/host/identity/port for you
CODE_ROOT="/lustre/fsn1/projects/rech/miu/ulq59dy"
INTERVAL="${INTERVAL:-120}"

# local destination is anchored to this script's own repo folder (steer_neuro/), NOT the caller's cwd --
# it used to be relative "prism_neuro/results/..." and silently created a stray nested folder when run from inside the repo
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_OUT="$LOCAL_ROOT/results/Output_prism_neuro/"
LOCAL_LOGS="$LOCAL_ROOT/results/slurm_logs/"
LOCAL_RESULTS="$LOCAL_ROOT/results/"
LOCAL_DEBUG="$LOCAL_ROOT/results/prism_debug/"
LOCAL_BASELINES="$LOCAL_ROOT/results/Output_prism_baselines/"

EXCLUDES=(--exclude='*.pt')
[ "${FULL:-0}" = "1" ] && EXCLUDES=()

SSH_OPTS="ssh -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"
mkdir -p "$LOCAL_OUT" "$LOCAL_LOGS" "$LOCAL_RESULTS" "$LOCAL_DEBUG" "$LOCAL_BASELINES"

_pull() {   # _pull <remote> <local> [extra rsync args...]
    local rem="$1" loc="$2"; shift 2
    rsync -az --partial --timeout=60 "${EXCLUDES[@]}" "$@" \
        -e "$SSH_OPTS" "$JZ:$rem" "$loc"
}

_cycle() {
    local ok=1
    _pull "${CODE_ROOT}/Output_prism_neuro/" "$LOCAL_OUT" || ok=0
    _pull "${CODE_ROOT}/prism_neuro/logs/" "$LOCAL_LOGS" || ok=0
    _pull "${CODE_ROOT}/prism_neuro/results/" "$LOCAL_RESULTS" \
        --exclude='reference_embeddings/' --exclude='final_*.csv' || ok=0
    rsync -az --partial --timeout=60 -e "$SSH_OPTS" \
        "$JZ:${CODE_ROOT}/prism_debug/" "$LOCAL_DEBUG" || ok=0
    # baseline_final.pt included by default here too (like prism_debug/'s own
    # checkpoints) -- extract_baseline_embeddings.py needs the actual weights,
    # not just metrics.csv, and these runs are few/one-off enough that the
    # ~80-100MB-each cost isn't the concern FULL=1 exists for on the main
    # Output_prism_neuro/ sweep.
    rsync -az --partial --timeout=60 -e "$SSH_OPTS" \
        "$JZ:${CODE_ROOT}/Output_prism_baselines/" "$LOCAL_BASELINES" || ok=0
    # final_*.csv excluded: it's a LOCALLY-derived artifact (merge_eval_results.py
    # over per_config/*.csv, which IS still pulled/synced above), not a second
    # copy of source-of-truth data. Pulling it unconditionally every cycle meant
    # whichever side (here vs. Jean Zay) last ran merge_eval_results.py won, so a
    # fresh local merge could get clobbered by the next 120s poll if Jean Zay's
    # own copy was stale -- confirmed happening 2026-09-08. Just rerun
    # `python3 merge_eval_results.py --label both` locally whenever per_config/
    # changes instead of relying on this pull for it.
    return $((1 - ok))
}

echo "Mirroring from $JZ"
echo "  ${CODE_ROOT}/Output_prism_neuro/       -> $LOCAL_OUT"
echo "  ${CODE_ROOT}/prism_neuro/logs/         -> $LOCAL_LOGS"
echo "  ${CODE_ROOT}/prism_neuro/results/      -> $LOCAL_RESULTS (per_config/, final_*.csv)"
echo "  ${CODE_ROOT}/prism_debug/              -> $LOCAL_DEBUG (checkpoints included)"
echo "  ${CODE_ROOT}/Output_prism_baselines/   -> $LOCAL_BASELINES (checkpoints included)"
[ "${FULL:-0}" = "1" ] && echo "  (FULL=1: including prism_neuro_final.pt checkpoints)"

if [ "${ONCE:-0}" = "1" ]; then
    if _cycle; then
        echo "[$(date '+%H:%M:%S')] synced"
        echo "  scopes now local: $(ls -d ${LOCAL_OUT}*/ 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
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
