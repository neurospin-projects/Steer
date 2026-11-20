"""
Single-λ-per-batch Ablations — CLUB, Warmup, LS vs EPO
=========================================================
Three ablations, all within the single-λ-per-batch regime (no grid, so FLOPs
stay in the same ballpark as the plain baselines — see cost_analysis.py).
All runs use --encoder_param encoder (the normal/full-encoder-FiLM case).

B1  CLUB disentanglement   — factorcl_warmup [lam_dist=uniform, CLUB on]
                              vs simclr_single_per_batch [no CLUB]
B2  Warmup curriculum      — factorcl_warmup [lam_dist=warmup]
                              vs factorcl_warmup [lam_dist=uniform]
B3  LS vs EPO solver       — simclr_single_per_batch [pareto_solver=ls]
                              vs simclr_single_per_batch [pareto_solver=epo]

Note: factorcl_warmup[lam_dist=uniform] is shared between B1 (as the CLUB-on
reference) and B2 (as the no-warmup ablated arm) — trained once, reused in
both comparisons. Same for simclr_single_per_batch[ls], shared between B1's
ablated arm and B3's reference arm.

Usage
-----
cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
python pareto_ssl/single_lambda_ablations.py \\
    --data_dir data/trifeatures_corr00 \\
    --out_dir  pareto_ssl/results_single_lambda_ablations \\
    --epochs   100 --device cuda

# Single ablation only:
python pareto_ssl/single_lambda_ablations.py --ablations club_ref club_ablated --epochs 100 --device cuda

# Just print the delta table from existing results:
python pareto_ssl/single_lambda_ablations.py --out_dir pareto_ssl/results_single_lambda_ablations --report_only
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "CoMM"))

ABLATIONS = {
    "club_ref": {
        "key":         "factorcl_uniform",
        "method":      "factorcl_warmup",
        "description": "CLUB-ref: FactorCL single-λ (CLUB on, uniform sampling, full encoder FiLM)",
        "flags":       ["--lam_dist", "uniform", "--encoder_param", "encoder"],
    },
    "club_ablated": {
        "key":         "simclr_uniform",
        "method":      "simclr_single_per_batch",
        "description": "CLUB-ablated: SimCLR single-λ (no CLUB, uniform sampling, full encoder FiLM)",
        "flags":       ["--encoder_param", "encoder"],
    },

    "warmup_ref": {
        "key":         "factorcl_warmup_curr",
        "method":      "factorcl_warmup",
        "description": "Warmup-ref: FactorCL single-λ with phased λ curriculum (CLUB on)",
        "flags":       ["--lam_dist", "warmup", "--encoder_param", "encoder"],
    },
    "warmup_ablated": {
        "key":         "factorcl_uniform",        # same run as club_ref — dedup reuses it
        "method":      "factorcl_warmup",
        "description": "Warmup-ablated: FactorCL single-λ, plain uniform sampling (CLUB on)",
        "flags":       ["--lam_dist", "uniform", "--encoder_param", "encoder"],
    },

    "solver_ref": {
        "key":         "simclr_uniform",           # same run as club_ablated — dedup reuses it
        "method":      "simclr_single_per_batch",
        "description": "Solver-ref: SimCLR single-λ, linear scalarisation (ls)",
        "flags":       ["--pareto_solver", "ls", "--encoder_param", "encoder"],
    },
    "solver_ablated": {
        "key":         "simclr_epo",
        "method":      "simclr_single_per_batch",
        "description": "Solver-ablated: SimCLR single-λ, EPO gradient projection",
        "flags":       ["--pareto_solver", "epo", "--encoder_param", "encoder"],
    },
}

ABLATION_PAIRS = [
    ("club_ref",   "club_ablated",   "CLUB disentanglement"),
    ("warmup_ref", "warmup_ablated", "Warmup curriculum"),
    ("solver_ref", "solver_ablated", "LS vs EPO solver"),
]


def _get_best_metrics(result: dict):
    if "curve" in result:
        c = result["curve"]
        share = max(c.get("share",   [0]))
        u1    = max(c.get("unique1", [0]))
        u2    = max(c.get("unique2", [0]))
    else:
        p = result.get("probes", {})
        share, u1, u2 = p.get("share", 0), p.get("unique1", 0), p.get("unique2", 0)
    return share, u1, u2, (u1 + u2) / 2


def print_ablation_table(all_results: dict):
    W = 92
    print(f"\n{'─'*W}")
    print(f"  Single-λ Ablations — delta = ablated − reference  (positive = ablation HURTS)")
    print(f"{'─'*W}")
    print(f"  {'Ablation':<24} {'Δshare':>8} {'ΔU1':>8} {'ΔU2':>8} {'ΔU_avg':>8}  ref→ablated")
    print(f"  {'-'*W}")
    for ref_id, abl_id, label in ABLATION_PAIRS:
        ref_key, abl_key = ABLATIONS[ref_id]["key"], ABLATIONS[abl_id]["key"]
        if ref_key not in all_results or abl_key not in all_results:
            print(f"  {label:<24}  {'(missing data)':>40}")
            continue
        rs, ru1, ru2, ru = _get_best_metrics(all_results[ref_key])
        as_, au1, au2, au = _get_best_metrics(all_results[abl_key])
        print(f"  {label:<24} {as_-rs:>+8.4f} {au1-ru1:>+8.4f} {au2-ru2:>+8.4f} {au-ru:>+8.4f}  "
              f"{ref_key} → {abl_key}")
    print(f"{'─'*W}\n")


def _build_command(ablation_id: str, args) -> list:
    abl = ABLATIONS[ablation_id]
    return [
        sys.executable, "pareto_ssl/benchmark.py",
        "--methods",     abl["method"],
        "--result_key",  abl["key"],
        "--data_dir",    args.data_dir,
        "--out_dir",     args.out_dir,
        "--epochs",      str(args.epochs),
        "--device",      args.device,
        "--batch_size",  str(args.batch_size),
        "--latent_dim",  str(args.latent_dim),
        "--proj_dim",    str(args.proj_dim),
        "--probe_shots", str(args.probe_shots),
    ] + abl["flags"]


def main():
    parser = argparse.ArgumentParser(
        description="Run single-λ-per-batch ablations (CLUB, warmup, LS vs EPO)",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__,
    )
    parser.add_argument("--data_dir",    default="data/trifeatures_corr00")
    parser.add_argument("--out_dir",     default="pareto_ssl/results_single_lambda_ablations")
    parser.add_argument("--epochs",      type=int, default=100)
    parser.add_argument("--device",      default="cuda")
    parser.add_argument("--batch_size",  type=int, default=128)
    parser.add_argument("--latent_dim",  type=int, default=512)
    parser.add_argument("--proj_dim",    type=int, default=256)
    parser.add_argument("--probe_shots", type=int, default=1)
    parser.add_argument("--ablations",   nargs="+", default=list(ABLATIONS.keys()),
                         choices=list(ABLATIONS.keys()))
    parser.add_argument("--report_only", action="store_true")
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
    trained_keys = set()
    for abl_id in args.ablations:
        abl = ABLATIONS[abl_id]
        result_key = abl["key"]

        print(f"\n{'='*70}\n  Ablation {abl_id}: {abl['description']}\n  result_key = {result_key}\n{'='*70}")

        if result_key in trained_keys:
            print("  Already trained in this session — skipping duplicate")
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

        if os.path.exists(results_path):
            with open(results_path) as f:
                all_results = json.load(f)
        trained_keys.add(result_key)

    print_ablation_table(all_results)


if __name__ == "__main__":
    main()
