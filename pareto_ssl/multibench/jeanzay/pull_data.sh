#!/bin/bash
# Pull the MultiBench DATASETS from Jean-Zay (pull_outputs.sh pulls results; this
# pulls the inputs). MOSEI and AV-MNIST have no local copy on neurospin and still
# live on lustre -- see CoMM/dataset/catalog.local.json -- so the demo notebook
# cannot run either until this has been done once.
#
# Run FROM a neurospin machine that can SSH to Jean-Zay:
#   bash pareto_ssl/multibench/jeanzay/pull_data.sh               # mosei + avmnist + humor
#   DATASETS="mosei" bash pareto_ssl/multibench/jeanzay/pull_data.sh
#
# PREREQ: SSH KEY auth to Jean-Zay (no password):
#   ssh-copy-id jeanzay     # one time (uses the ~/.ssh/config alias)
#
# Read-only on the cluster: it copies down and never writes up.
set -u

# Anchor on the script's own location, not the caller's cwd -- the same trap that
# made pull_outputs.sh create a nested pareto_ssl/ tree once.
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$_ROOT" || { echo "cannot cd to repo root $_ROOT"; exit 1; }

# ssh alias from ~/.ssh/config (HostName jean-zay.idris.fr, User ulq59dy, ForwardAgent,
# keepalives). Spelling out user@host bypasses those settings -- ssh only matches the
# Host block against the name as typed. Override with JZ=... if needed.
JZ="${JZ:-jeanzay}"
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
REMOTE_DATA="${REMOTE_DATA:-${JZ_SCRATCH}/data/multibench}"
DEST="${DEST:-data/multibench}"
DATASETS="${DATASETS:-mosei avmnist humor}"

SSH_OPTS="ssh -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"

_pull() {   # _pull <remote path> <local dir>
    rsync -az --partial --progress --timeout=60 -e "$SSH_OPTS" "$JZ:$1" "$2"
}

echo "Pulling datasets from $JZ:$REMOTE_DATA -> $DEST"
ok=1
for ds in $DATASETS; do
    case "$ds" in
    mosei)
        mkdir -p "$DEST/mosei"
        _pull "${REMOTE_DATA}/mosei/mosei_senti_data.pkl" "$DEST/mosei/" || ok=0
        ;;
    humor)
        mkdir -p "$DEST/humor"
        # already on neurospin in the CoMM tree; no need to cross the network for it
        if [ -f CoMM/data/humor/humor.pkl ]; then
            echo "  humor: present locally, linking"
            ln -sf "$_ROOT/CoMM/data/humor/humor.pkl" "$DEST/humor/humor.pkl"
        else
            _pull "${REMOTE_DATA}/humor/humor.pkl" "$DEST/humor/" || ok=0
        fi
        ;;
    avmnist)
        # image_backends.py expects exactly this layout; one file per transfer so a
        # remote shell that does not expand braces cannot silently skip any of them.
        mkdir -p "$DEST/avmnist/image" "$DEST/avmnist/audio"
        for f in image/train_data.npy image/test_data.npy \
                 audio/train_data.npy audio/test_data.npy \
                 train_labels.npy test_labels.npy; do
            _pull "${REMOTE_DATA}/avmnist/${f}" "$DEST/avmnist/$(dirname "$f")/" || ok=0
        done
        ;;
    *)
        echo "unknown dataset: $ds" >&2; exit 2;;
    esac
done

echo
echo "verifying against pareto_ssl/multibench/data_catalog.json"
python3 - <<'PY'
import json, os
cat = json.load(open("pareto_ssl/multibench/data_catalog.json"))
need = {"avmnist": ["image/train_data.npy", "image/test_data.npy",
                    "audio/train_data.npy", "audio/test_data.npy",
                    "train_labels.npy", "test_labels.npy"]}
for ds in ("mosei", "humor", "avmnist"):
    p = cat[ds]["path"]
    if ds in need:
        miss = [f for f in need[ds] if not os.path.exists(os.path.join(p, f))]
        print(f"  {ds:<8} {'OK' if not miss else 'MISSING ' + ', '.join(miss)}  {p}")
    else:
        ok = os.path.exists(p)
        print(f"  {ds:<8} "
              f"{'OK %.0f MB' % (os.path.getsize(p)/2**20) if ok else 'MISSING'}  {p}")
PY
[ "$ok" = "1" ] || { echo; echo "one or more transfers failed"; exit 1; }
