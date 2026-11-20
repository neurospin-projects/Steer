"""
Ablation Study — Pareto SSL Lambda Methods
==========================================
Three methods under study: simclr_single_per_batch, factorcl_warmup, simclr_grid_per_batch
(hyper_lambda is the full proposed method used as the reference)

Ablations
---------
A1  Grid vs single-λ sampling          — simclr_grid_per_batch vs simclr_single_per_batch
A2  CLUB disentanglement               — hyper_lambda  vs simclr_grid_per_batch
A3  L_smooth regularisation            — simclr_grid_per_batch  vs simclr_grid_per_batch --no_smooth
A4  L_diversity regularisation         — simclr_grid_per_batch  vs simclr_grid_per_batch --no_diversity
A5  HyperNetEncoder vs plain encoder   — simclr_grid_per_batch --encoder_param encoder
                                         vs simclr_grid_per_batch --encoder_param projection
A6  Lambda-warmup curriculum           — factorcl_warmup [lam_dist=warmup]
                                         vs simclr_single_per_batch [lam_dist=uniform]

Each ablation variant is a new result key stored in the same results.json.
Run with:
  python pareto_ssl/ablation_study.py [OPTIONS]
  # or use benchmark.py directly with the appropriate --methods and flags

Usage
-----
cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
python pareto_ssl/ablation_study.py \\
    --data_dir data/trifeatures_corr00 \\
    --out_dir  pareto_ssl/results_ablation \\
    --epochs   100 --device cuda

# To run a single ablation:
python pareto_ssl/ablation_study.py --ablations A1 A2 --epochs 100 --device cuda
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "CoMM"))

# ── Ablation definitions ──────────────────────────────────────────────────────
# Each ablation is a dict:
#   key        : result key in results.json
#   method     : method name passed to benchmark.py --methods
#   description: human-readable description
#   flags      : extra CLI flags appended to the benchmark.py call
#   reference  : the key this ablation is compared against (for reporting)

ABLATIONS = {
    # -- disabled for now: all of A1-A5 depend on the grid methods
    # (simclr_grid_per_batch, hyper_lambda), which are commented out of
    # pareto_config.yaml's methods/lambda_methods lists. Re-enable both
    # together if the grid family comes back into scope.
    #
    # "A1_grid": {
    #     "key":         "simclr_grid_per_batch",
    #     "method":      "simclr_grid_per_batch",
    #     "description": "A1-ref: SimCLR-Hyper (full grid, L_smooth, L_diversity)",
    #     "flags":       [],
    # },
    # "A1_single": {
    #     "key":         "simclr_single_per_batch",
    #     "method":      "simclr_single_per_batch",
    #     "description": "A1-ablated: SimCLR-Lambda (single-λ sampling, no grid, no L_reg)",
    #     "flags":       [],
    # },
    # "A2_club": {
    #     "key":         "hyper_lambda",
    #     "method":      "hyper_lambda",
    #     "description": "A2-ref: Hyper-Lambda (grid + CLUB + L_smooth + L_diversity)",
    #     "flags":       [],
    # },
    # "A2_no_club": {
    #     "key":         "simclr_grid_per_batch",
    #     "method":      "simclr_grid_per_batch",
    #     "description": "A2-ablated: SimCLR-Hyper (grid + L_smooth + L_diversity, NO CLUB)",
    #     "flags":       [],
    # },
    # "A3_smooth": {
    #     "key":         "simclr_grid_per_batch",
    #     "method":      "simclr_grid_per_batch",
    #     "description": "A3-ref: SimCLR-Hyper (with L_smooth)",
    #     "flags":       [],
    # },
    # "A3_no_smooth": {
    #     "key":         "simclr_hyper_no_smooth",
    #     "method":      "simclr_grid_per_batch",
    #     "description": "A3-ablated: SimCLR-Hyper without L_smooth (alpha_smooth=0)",
    #     "flags":       ["--alpha_smooth", "0.0"],
    # },
    # "A4_diversity": {
    #     "key":         "simclr_grid_per_batch",
    #     "method":      "simclr_grid_per_batch",
    #     "description": "A4-ref: SimCLR-Hyper (with L_diversity)",
    #     "flags":       [],
    # },
    # "A4_no_diversity": {
    #     "key":         "simclr_hyper_no_div",
    #     "method":      "simclr_grid_per_batch",
    #     "description": "A4-ablated: SimCLR-Hyper without L_diversity (beta_div=0)",
    #     "flags":       ["--beta_div", "0.0"],
    # },
    # "A5_hyper_enc": {
    #     "key":         "simclr_hyper_hypenc",
    #     "method":      "simclr_grid_per_batch",
    #     "description": "A5-ref: SimCLR-Hyper with HyperNetEncoder (FiLM in conv blocks)",
    #     "flags":       ["--encoder_param", "encoder"],
    # },
    # "A5_proj_only": {
    #     "key":         "simclr_hyper_proj",
    #     "method":      "simclr_grid_per_batch",
    #     "description": "A5-ablated: SimCLR-Hyper with plain encoder (heads-only conditioning)",
    #     "flags":       ["--encoder_param", "projection"],
    # },

    # A6 — Lambda-warmup curriculum (still single-λ-per-batch, no grid — kept)
    # factorcl_warmup uses a phased curriculum (Beta(5,1) → Uniform → Beta(0.5,0.5))
    # that biases early training toward shared-first. Both arms now use the SAME
    # method (factorcl_warmup, i.e. CLUB stays on in both) so only lam_dist varies —
    # a cleaner pairing than the old A6_uniform, which compared against a
    # different method (simclr_single_per_batch, no CLUB) and confounded the two.
    "A6_warmup": {
        "key":         "factorcl_warmup",
        "method":      "factorcl_warmup",
        "description": "A6-ref: FactorCL-Warmup (phased λ curriculum, lam_dist=warmup)",
        "flags":       ["--lam_dist", "warmup"],
    },
    "A6_uniform": {
        "key":         "factorcl_uniform",
        "method":      "factorcl_warmup",
        "description": "A6-ablated: FactorCL (CLUB kept, uniform λ sampling — no warmup curriculum)",
        "flags":       ["--lam_dist", "uniform"],
    },
}

# Pairs of (ref_key, ablated_key) for the summary table
# A1-A5 disabled along with the grid methods above — see ABLATIONS.
ABLATION_PAIRS = [
    ("A6_warmup",    "A6_uniform",     "Warmup curriculum"),
]


def _get_best_metrics(result: dict):
    """Extract (share_best, U1_best, U2_best, U_avg_best) from a results.json entry."""
    if "curve" in result:
        c = result["curve"]
        share  = max(c.get("share",   [0]))
        u1     = max(c.get("unique1", [0]))
        u2     = max(c.get("unique2", [0]))
    else:
        p = result.get("probes", {})
        share = p.get("share",   0)
        u1    = p.get("unique1", 0)
        u2    = p.get("unique2", 0)
    return share, u1, u2, (u1 + u2) / 2


def print_ablation_table(all_results: dict):
    """Print a delta table comparing each ablation pair."""
    W = 92
    print(f"\n{'─'*W}")
    print(f"  Ablation Study — delta = ablated − reference  (positive = ablation HURTS)")
    print(f"{'─'*W}")
    print(f"  {'Ablation':<28} {'Δshare':>8} {'ΔU1':>8} {'ΔU2':>8} {'ΔU_avg':>8}  ref→ablated")
    print(f"  {'-'*W}")

    for ref_id, abl_id, label in ABLATION_PAIRS:
        ref_key = ABLATIONS[ref_id]["key"]
        abl_key = ABLATIONS[abl_id]["key"]
        if ref_key not in all_results or abl_key not in all_results:
            print(f"  {label:<28}  {'(missing data)':>40}")
            continue
        rs, ru1, ru2, ru = _get_best_metrics(all_results[ref_key])
        as_, au1, au2, au = _get_best_metrics(all_results[abl_key])
        ds  = as_  - rs
        du1 = au1  - ru1
        du2 = au2  - ru2
        du  = au   - ru
        pair_str = f"{ref_key} → {abl_key}"
        print(f"  {label:<28} {ds:>+8.4f} {du1:>+8.4f} {du2:>+8.4f} {du:>+8.4f}  {pair_str}")

    print(f"{'─'*W}\n")


def _build_command(ablation_id: str, args) -> list:
    """Build the benchmark.py command for a given ablation variant."""
    abl = ABLATIONS[ablation_id]
    method = abl["method"]
    result_key = abl["key"]
    extra_flags = abl["flags"]

    cmd = [
        sys.executable, "pareto_ssl/benchmark.py",
        "--methods",    method,
        "--result_key", result_key,
        "--data_dir",   args.data_dir,
        "--out_dir",    args.out_dir,
        "--epochs",     str(args.epochs),
        "--device",     args.device,
        "--batch_size", str(args.batch_size),
        "--latent_dim", str(args.latent_dim),
        "--proj_dim",   str(args.proj_dim),
        "--probe_shots",str(args.probe_shots),
    ] + extra_flags

    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="Run Pareto SSL ablation study",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--data_dir",    default="data/trifeatures_corr00")
    parser.add_argument("--out_dir",     default="pareto_ssl/results_ablation")
    parser.add_argument("--epochs",      type=int, default=100)
    parser.add_argument("--device",      default="cuda")
    parser.add_argument("--batch_size",  type=int, default=128)
    parser.add_argument("--latent_dim",  type=int, default=512)
    parser.add_argument("--proj_dim",    type=int, default=256)
    parser.add_argument("--probe_shots", type=int, default=1)
    parser.add_argument("--ablations",   nargs="+",
                        default=list(ABLATIONS.keys()),
                        choices=list(ABLATIONS.keys()),
                        help="Which ablation IDs to run (default: all)")
    parser.add_argument("--report_only", action="store_true",
                        help="Only print the delta table from existing results.json, no training")
    args = parser.parse_args()

    results_path = os.path.join(args.out_dir, "results.json")

    if args.report_only:
        if not os.path.exists(results_path):
            print(f"No results.json at {results_path}. Run training first.")
            return
        with open(results_path) as f:
            all_results = json.load(f)
        print_ablation_table(all_results)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    all_results = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            all_results = json.load(f)

    import subprocess

    # Deduplicate: if multiple ablation IDs share the same result key, train once
    trained_keys = set()
    for abl_id in args.ablations:
        abl = ABLATIONS[abl_id]
        result_key = abl["key"]

        print(f"\n{'='*70}")
        print(f"  Ablation {abl_id}: {abl['description']}")
        print(f"  result_key = {result_key}")
        print(f"{'='*70}")

        if result_key in trained_keys:
            print(f"  Already trained in this session — skipping duplicate")
            continue

        if result_key in all_results:
            print(f"  Found existing results for '{result_key}' — skipping training")
            trained_keys.add(result_key)
            continue

        cmd = _build_command(abl_id, args)
        print(f"  Running: {' '.join(cmd)}\n")
        ret = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent))
        if ret.returncode != 0:
            print(f"  WARNING: benchmark.py exited with code {ret.returncode}")

        # Reload results after each run
        if os.path.exists(results_path):
            with open(results_path) as f:
                all_results = json.load(f)

        trained_keys.add(result_key)

    print_ablation_table(all_results)

    # Save ablation metadata alongside results
    meta_path = os.path.join(args.out_dir, "ablation_meta.json")
    meta = {abl_id: {k: v for k, v in abl.items() if k != "flags"}
            for abl_id, abl in ABLATIONS.items()}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nAblation metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
