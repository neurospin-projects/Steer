#!/bin/bash
# Copy what the STEER pipeline needs from NEUROSPIN to TGCC WORK. Run on neurospin (rosette). One login (password / OTP)
# for the whole transfer via a shared SSH connection. Never deletes anything on TGCC. Never sends the sealed set.
#   cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/tgcc/push_to_tgcc.sh [code] [env] [envpip] [data] [ckpts] [baselines] [synthetic] | all
set -e
P=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
HOST=tgcc                                                  # ~/.ssh/config alias (irene-amd-fr.ccc.cea.fr, user baroudch)
# one login for everything: the shared connection of ~/.ssh/config (Host tgcc: ControlMaster auto, ControlPersist yes)
export RSYNC_RSH="ssh"
# target = the gen13800 project WORK space (the personal $CCCWORKDIR does not exist); override with TGCC_BASE=<dir>
: "${TGCC_BASE:=/ccc/work/cont003/gen13800/baroudch/STEER}"
B="$TGCC_BASE"; echo "TGCC target: $B"
R="rsync -a --info=progress2,stats1 --exclude=__pycache__ --exclude=sealed_final_eval --exclude=*sealed*"
what=" ${*:-all} "            # several parts in one run, e.g.: code env data ckpts
cd "$P"
# create every target directory first (does not rely on rsync --mkpath, which needs rsync >= 3.2.3 on BOTH ends)
timeout 60 ssh "$HOST" true || { echo "CANNOT REACH TGCC. If the shared connection went stale: ssh -O exit tgcc; ssh tgcc (password once), then rerun."; exit 1; }
ssh "$HOST" "mkdir -p $B/repo/steer_v2 $B/v1_snapshot/pareto_ssl/multibench $B/v1_snapshot/pareto_ssl/ablations $B/v1_snapshot/CoMM $B/data/multibench $B/v1_ckpts/multibench $B/icml_outputs/exp31_real_world/checkpoints $B/icml_outputs/exp31_real_world/20261216_probes $B/icml_outputs/exp07_final_benchmark_ssl/dataset $B/icml_outputs/exp14_datascale/dataset && echo connected: \$(hostname) rsync \$(rsync --version | head -1 | cut -d' ' -f3)"
if [[ $what == *" code "* || $what == *" all "* ]]; then
  $R steer_v2/ "$HOST:$B/repo/steer_v2/"
  $R pareto_ssl/__init__.py pareto_ssl/benchmark.py pareto_ssl/datasets.py pareto_ssl/networks.py pareto_ssl/losses.py pareto_ssl/factorcl.py pareto_ssl/pareto_config.yaml "$HOST:$B/v1_snapshot/pareto_ssl/"
  $R pareto_ssl/multibench/*.py pareto_ssl/multibench/multibench_config.yaml "$HOST:$B/v1_snapshot/pareto_ssl/multibench/"
  $R pareto_ssl/ablations/*.py "$HOST:$B/v1_snapshot/pareto_ssl/ablations/"
  $R CoMM/models CoMM/utils.py "$HOST:$B/v1_snapshot/CoMM/"
  # provenance instead of history (.git is 8 GB and stays authoritative on neurospin): commit + uncommitted file list
  { echo "branch $(git -C "$P" rev-parse --abbrev-ref HEAD)"; echo "commit $(git -C "$P" rev-parse HEAD)"; echo "pushed $(date -Is)";
    echo "uncommitted (steer_v2, pareto_ssl/multibench):"; git -C "$P" status --short -- steer_v2 pareto_ssl/multibench; } > /tmp/steer_code_version.txt
  $R /tmp/steer_code_version.txt "$HOST:$B/repo/CODE_VERSION.txt" && rm -f /tmp/steer_code_version.txt
fi
if [[ $what == *" data "* || $what == *" all "* ]]; then         # real-world MultiBench pickles (humor is a symlink -> copy the target)
  $R --copy-links data/multibench/mosei data/multibench/mosei_multitask data/multibench/humor data/multibench/avmnist "$HOST:$B/data/multibench/"
fi
if [[ $what == *" ckpts "* || $what == *" all "* ]]; then
  $R icml_outputs/jeanzay/exp31_real_world/checkpoints/ "$HOST:$B/icml_outputs/exp31_real_world/checkpoints/"
  $R icml_outputs/jeanzay/exp31_real_world/20261216_probes/ "$HOST:$B/icml_outputs/exp31_real_world/20261216_probes/"      # reference curves
  (cd jeanzay_backup/Output/multibench && LIST=$(mktemp) && while read -r d; do [ -n "$d" ] || continue
     ls "$d"/*.pth "$d"/train_meta.json >> "$LIST"; ls "$d"/readout_dim/probe_validation.json "$d"/readout_dim/fixedlam_*/probe_validation.json >> "$LIST" 2>/dev/null || true
   done < "$P/steer_v2/jeanzay/exp33_v1_dirs.txt" && rsync -a --info=stats1 --files-from="$LIST" ./ "$HOST:$B/v1_ckpts/multibench/" && rm -f "$LIST")
fi
if [[ $what == *" baselines "* || $what == *" all "* ]]; then     # original competing methods (approach 2), for the matched-protocol re-probe
  (cd jeanzay_backup/Output/multibench && ls -d */approach2/{gmc_filmnone_base,comm_filmnone_base,factorcl_filmnone_base,clip_filmnone_pd32_base,factorcl_filmnone_official_base,factorcl_filmnone_pd7_official_base}_seed4? 2>/dev/null \
     | while read -r d; do ls "$d"/*.pth "$d"/train_meta.json 2>/dev/null; done > /tmp/steer_baselines.txt && rsync -a --info=stats1 --files-from=/tmp/steer_baselines.txt ./ "$HOST:$B/v1_ckpts/multibench/" && rm -f /tmp/steer_baselines.txt)
fi
if [[ $what == *" env "* || $what == *" all "* ]]; then           # Python 3.11 wheels (TGCC has no internet), built by make_wheelhouse.sh
  ssh "$HOST" "mkdir -p $B/wheelhouse"
  $R icml_outputs/tgcc_wheelhouse_py311/ "$HOST:$B/wheelhouse/"
fi
if [[ $what == *" envpip "* || $what == *" all "* ]]; then   # plan B: pip torch 2.6.0 + cu124 wheels (3.0 GB)
  ssh "$HOST" "mkdir -p $B/wheelhouse_torch26"
  $R icml_outputs/tgcc_wheelhouse_torch26_py311/ "$HOST:$B/wheelhouse_torch26/"
fi
if [[ $what == *" synthetic "* || $what == *" all "* ]]; then    # training data only; the sealed final-evaluation set is excluded twice
  $R icml_outputs/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C "$HOST:$B/icml_outputs/exp07_final_benchmark_ssl/dataset/"
  $R icml_outputs/exp14_datascale/dataset/ "$HOST:$B/icml_outputs/exp14_datascale/dataset/"
fi
echo "push ($what) done  (the SSH connection stays open 8 h: later pushes, scp and ssh tgcc reuse it without a password)"
