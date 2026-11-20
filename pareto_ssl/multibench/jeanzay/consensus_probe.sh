#!/bin/bash
# Two-round consensus probe, chained so the lambda is never pasted by hand.
#
#   round 1  probe every seed over all 15 preferences   (validation curves)
#   round 2  consensus_pick.py reads those curves, picks ONE lambda, and every
#            seed is re-probed at it                     (the reported numbers)
#
# Round 2 is submitted with --dependency=afterok on round 1, so it only starts if
# every curve probe succeeded. The lambda is computed inside that job, not here --
# picking it before the probes finish is how a 3-seed pick got baked in on AV-MNIST
# and then moved at n=5.
#
# Usage:
#   DATASET=humor LC=lc10 SEEDS="42 43 44 45 46" bash consensus_probe.sh
#   DATASET=avmnist LC=lc05 READOUT=dim bash consensus_probe.sh
#   DATASET=mosi LC=lc025 PROBE_FIT=train bash consensus_probe.sh   # standard linear eval
#   OUT_ROOT=$SCRATCH/Output/reprobe_<date>_<what> DATASET=humor ... bash consensus_probe.sh
#       ^ writes the whole study outside the checkpoint tree (both rounds)
set -e

DATASET=${DATASET:-humor}
APPROACH=${APPROACH:-5}
FILM=${FILM:-simplex_enc_decomp_R}
LC=${LC:-lc025}
READOUT=${READOUT:-dim}
# valid | train | trainval. Every seed AND the consensus read-back use the same mode;
# non-valid modes write under readout_<r>/probefit_<mode>/ so nothing is overwritten.
PROBE_FIT=${PROBE_FIT:-valid}
PF_SUB=$([ "$PROBE_FIT" = "valid" ] || echo "probefit_${PROBE_FIT}")
PF_TAG=$([ "$PROBE_FIT" = "valid" ] || echo "_pf${PROBE_FIT}")
SEEDS=${SEEDS:-"42 43 44 45 46"}
# Multitask datasets need ONE CONSENSUS PER TASK: probe.py writes each task under
# .../task_<name>/, and the question is whether tasks pick DIFFERENT lambdas. A single
# pick at readout level would find no curves there and, worse, re-probe every task at one
# shared lambda. Defaults cover the two known multitask datasets; empty = single-label.
case "$DATASET" in
    chsims)          TASKS=${TASKS:-"M T V"} ;;
    mosei_multitask) TASKS=${TASKS:-"sentiment happy sad anger disgust"} ;;
    *)               TASKS=${TASKS:-} ;;
esac
PROJ_DIM=${PROJ_DIM:-64}
ENC_DIM=${ENC_DIM:-40}
METHOD=${METHOD:-simclr_single_per_batch}
ARCH=${ARCH:-loralinear}

ROOT=$SCRATCH/pareto_ssl_multibench
RUNROOT=$SCRATCH/Output/multibench/${DATASET}/approach${APPROACH}
# EXTRA_TAG picks up suffixes the launcher adds after the CLUB weight, e.g. _m3 / _m5 /
# _annlinear for the M-preference arms. Without it this globs the all-15 runs instead and
# silently probes the wrong checkpoints.
EXTRA_TAG=${EXTRA_TAG:-}
NAME=${METHOD}_film${FILM}_${ARCH}_${LC}${EXTRA_TAG}_base_seed
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Optional output isolation. Empty (the default) keeps the historical behaviour: probe
# results land INSIDE each checkpoint dir, which is where every reported curve lives and
# where consensus_pick.py has always read them from. Set OUT_ROOT to send a NEW study
# somewhere else -- results go to $OUT_ROOT/<run name>/readout_<r>/... with the same
# layout, so consensus_pick.py works unchanged and the checkpoint tree is not written to.
#   OUT_ROOT=$SCRATCH/Output/reprobe_2026-11-09_urfunny_probefit DATASET=humor ...
OUT_ROOT=${OUT_ROOT:-}
# What consensus_pick.py globs, and what the per-seed probes write into: the same tree
# in both rounds, whichever it is.
PICKROOT=${OUT_ROOT:-$RUNROOT}

# ── round 1 ──────────────────────────────────────────────────────────────────
IDS=""
for S in $SEEDS; do
    D="$RUNROOT/${NAME}${S}"
    if [ ! -f "$D/train_meta.json" ]; then
        echo "ERROR: $D has no train_meta.json (training unfinished) — aborting"
        exit 1
    fi
    JID=$(ENC_DIR="$D" DATASET="$DATASET" APPROACH="$APPROACH" FILM="$FILM" \
          PROJ_DIM="$PROJ_DIM" ENC_DIM="$ENC_DIM" READOUT="$READOUT" PROBE_FIT="$PROBE_FIT" \
          OUT_DIR="${OUT_ROOT:+$OUT_ROOT/${NAME}${S}}" \
          sbatch --parsable --job-name="c1_${LC}${PF_TAG}_s${S}" "$SCRIPT_DIR/probe_ckpt.slurm")
    echo "  round1 seed$S -> job $JID"
    IDS="${IDS}${IDS:+:}$JID"
done

# ── round 2: pick the consensus, then re-probe every seed at it ──────────────
CHAIN=$(mktemp /tmp/consensus_round2_XXXXXX.slurm)
cat > "$CHAIN" <<EOF
#!/bin/bash
#SBATCH --job-name=c2_${LC}${PF_TAG}
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH -A miu@h100
#SBATCH --output=$SCRATCH/Output/logs/%x_%j.out
#SBATCH --error=$SCRATCH/Output/logs/%x_%j.err
set -e
set -x
module purge
cd "$ROOT"
source "\$SCRATCH/env_jeanzay/bin/activate"

TASKS="$TASKS"
# Empty = write into the checkpoint tree (historical). Set = this study's own root.
OUT_ROOT="$OUT_ROOT"
if [ -z "\$TASKS" ]; then
    LAM=\$(python pareto_ssl/multibench/consensus_pick.py \
            "$PICKROOT/${NAME}*" --readout "$READOUT" ${PF_SUB:+--sub "$PF_SUB"})
    echo "consensus lambda = \$LAM"
    for S in $SEEDS; do
        ENC_DIR="$RUNROOT/${NAME}\${S}" DATASET="$DATASET" APPROACH="$APPROACH" \
        FILM="$FILM" PROJ_DIM="$PROJ_DIM" ENC_DIM="$ENC_DIM" READOUT="$READOUT" \
        FIXED_LAM="\$LAM" PROBE_FIT="$PROBE_FIT" \
        OUT_DIR="\${OUT_ROOT:+\$OUT_ROOT/${NAME}\$S}" \
          sbatch --job-name="c3_${LC}${PF_TAG}_s\${S}" "$SCRIPT_DIR/probe_ckpt.slurm"
    done
else
    for T in \$TASKS; do
        SUB="${PF_SUB:+${PF_SUB}/}task_\${T}"
        LAM=\$(python pareto_ssl/multibench/consensus_pick.py \
                "$PICKROOT/${NAME}*" --readout "$READOUT" --sub "\$SUB")
        echo "task \$T consensus lambda = \$LAM" | tee -a "$PICKROOT/consensus_${LC}${EXTRA_TAG}${PF_TAG}.txt"
        for S in $SEEDS; do
            ENC_DIR="$RUNROOT/${NAME}\${S}" DATASET="$DATASET" APPROACH="$APPROACH" \
            FILM="$FILM" PROJ_DIM="$PROJ_DIM" ENC_DIM="$ENC_DIM" READOUT="$READOUT" \
            FIXED_LAM="\$LAM" PROBE_FIT="$PROBE_FIT" TASK="\$T" \
            OUT_DIR="\${OUT_ROOT:+\$OUT_ROOT/${NAME}\$S}" \
              sbatch --job-name="c3_${LC}${PF_TAG}_\${T}_s\${S}" "$SCRIPT_DIR/probe_ckpt.slurm"
        done
    done
fi
EOF

J2=$(sbatch --parsable --dependency=afterok:"$IDS" "$CHAIN")
echo "  round2 (consensus + re-probe) -> job $J2, waits on $IDS"
rm -f "$CHAIN"
echo ""
if [ -n "$TASKS" ]; then
    echo "  per-task consensus -> $PICKROOT/consensus_${LC}${EXTRA_TAG}${PF_TAG}.txt"
    echo "  results land in $PICKROOT/<run>/readout_${READOUT}/${PF_SUB:+${PF_SUB}/}fixedlam_<lambda>/task_<T>/"
else
    echo "  results land in $PICKROOT/<run>/readout_${READOUT}/${PF_SUB:+${PF_SUB}/}fixedlam_<lambda>/"
fi
