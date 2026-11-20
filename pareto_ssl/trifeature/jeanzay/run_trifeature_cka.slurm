#!/bin/bash
# Trifeature — H7: adjacent-lambda / endpoint CKA on ALREADY-TRAINED checkpoints.
#
# NO TRAINING. Loads each method's saved encoder+heads, walks the R->U edge, and
# measures how far the representation actually moves per grid step.
#
# WHY: adjacent-lambda CKA is 0.92-0.97 on every MOSEI arm. Linear CKA is
# invariant to orthogonal maps and isotropic scaling; a linear probe is invariant
# to ALL invertible linear maps, a strictly larger class -- so probe-blindness
# CONTAINS CKA-blindness, and 0.95 means the probe sees nothing between
# neighbours. The open question is whether trifeature, where lambda demonstrably
# works, sits in the same band:
#   trifeature also ~0.95 -> H7 dies as the discriminator; the difference is in
#                            the DATA (no vision-unique info on MOSEI), not the
#                            measurement.
#   trifeature 0.6-0.8    -> H7 is the primary mechanism and the rest follows.
#
# The grid and the per-modality averaging are byte-matched to multibench
# run_cka_matrix (pareto_ssl/multibench/probe.py:1466). Do not change one side
# without the other or the two numbers stop being comparable.
#
# WALLTIME: the first attempt died at 1 h partway through method 3. Each method
# re-decoded ~53k PNGs from lustre five times (once per grid point). The encoder
# is preference-BLIND for every method here, so benchmark.py now decodes once and
# re-applies only the heads -- roughly 5x faster. 4 h is generous even so.
#
# RESUME: a method whose lambda_cka.json already holds its entry is skipped, so
# re-submitting only does the work that is missing. RESUME=0 forces a full redo.
#
# Submit:   sbatch run_trifeature_cka.slurm
# Override: METHODS="simclr_simplex6h" SEED=42 sbatch run_trifeature_cka.slurm
#SBATCH --job-name=tf15_cka
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_cka_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/tf15_cka_%j.err

set -e
set -x
module purge

SEED=${SEED:-42}
METHODS=${METHODS:-"simclr_simplex4h simclr_simplex6h simclr_simplex4h_norm simclr_lora_simplex simclr_single_per_batch"}

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
PARTS="pareto_ssl/results_15shapes_jeanzay/_parts"

mkdir -p "$SCRATCH/Output/logs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH_ROOT"

# Fail loudly if the synced code predates the CKA mode -- a stale cluster copy
# has silently wasted at least five runs on this project.
grep -q "CKA_MATRIX_GRID" pareto_ssl/benchmark.py \
  || { echo "STALE CODE: --lambda_cka missing from benchmark.py. Re-run sync_to_jeanzay.sh."; exit 1; }

for METHOD in $METHODS; do
    # Checkpoints live at _parts/<METHOD>/<METHOD>/*.pth, so out_dir is the
    # per-method _parts directory -- benchmark.py appends the method name itself.
    OUT_DIR="$PARTS/$METHOD"
    [ "$SEED" != "42" ] && OUT_DIR="$PARTS/${METHOD}_s${SEED}"
    if [ ! -d "$OUT_DIR/$METHOD" ]; then
        echo "SKIP $METHOD — no checkpoint dir at $OUT_DIR/$METHOD"
        continue
    fi
    # Resume: skip a method already present in its lambda_cka.json.
    if [ "${RESUME:-1}" = "1" ] && [ -f "$OUT_DIR/lambda_cka.json" ] \
       && grep -q "\"$METHOD\"" "$OUT_DIR/lambda_cka.json"; then
        echo "SKIP $METHOD — already in $OUT_DIR/lambda_cka.json"
        continue
    fi
    echo "=== CKA: $METHOD  ($OUT_DIR) ==="
    # Do NOT let one method's failure abort the rest (set -e is on).
    python pareto_ssl/benchmark.py \
        --data_dir CoMM/data/trifeatures_15shapes_corr00 \
        --out_dir  "$OUT_DIR" \
        --latent_dim 512 \
        --proj_dim   256 \
        --batch_size 128 \
        --device cuda \
        --methods $METHOD \
        --lambda_cka || echo "FAILED $METHOD — continuing"
done

echo "=== SUMMARY ==="
python - <<'PY'
import json, os, glob
PARTS = "pareto_ssl/results_15shapes_jeanzay/_parts"
rows, merged = [], {}
for f in sorted(glob.glob(os.path.join(PARTS, "*", "lambda_cka.json"))):
    for m, r in json.load(open(f)).items():
        if r.get("mode") != "cka":
            continue
        merged[m] = r
        rows.append((m, r["adjacent_cka_mean"], r["endpoint_cka"],
                     r["adjacent_cka_m1"], r["adjacent_cka_m2"],
                     r["endpoint_cka_m1"], r["endpoint_cka_m2"]))
if not rows:
    print("  no lambda_cka.json found")
else:
    print(f"{'method':26s}{'adj mean':>10s}{'endpoint':>10s}{'adj m1':>9s}{'adj m2':>9s}"
          f"{'end m1':>9s}{'end m2':>9s}")
    print("-" * 82)
    for m, a, e, a1, a2, e1, e2 in sorted(rows, key=lambda x: x[1]):
        print(f"{m:26s}{a:10.4f}{e:10.4f}"
              f"{sum(a1)/len(a1):9.4f}{sum(a2)/len(a2):9.4f}{e1:9.4f}{e2:9.4f}")
    print("-" * 82)
    print("  MOSEI reference (same grid, same formula): adjacent 0.92-0.97, endpoint 0.38-0.71")
    print("  -> trifeature in that band  : H7 REFUTED as the discriminator (data, not metric)")
    print("  -> trifeature clearly below : H7 SUPPORTED as the primary mechanism")
    out = os.path.join("pareto_ssl/results_15shapes_jeanzay", "lambda_cka_all.json")
    json.dump(merged, open(out, "w"), indent=2)
    print(f"  wrote {out}")
PY
echo "CKA DONE"
