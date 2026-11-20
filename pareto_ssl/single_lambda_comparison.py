"""
Single-λ-per-batch vs Baselines — Pareto SSL
==============================================
Deliberately EXCLUDES every grid-based method (simclr_grid_per_batch,
hyper_lambda, and their no_smooth/no_div/hypenc/proj ablation variants —
anything that evaluates the 5-point LAMBDA_GRID + L_smooth/L_diversity per
batch). What's left, and what this compares:

  - simclr_single_per_batch, factorcl_warmup   (the two methods that sample
    exactly ONE lambda per batch — see benchmark.py:446-514, :527-635)
  - simclr_both, clip, gmc, comm, factorcl, factorcl_heads   (plain, non-λ
    baselines — fixed objective, no lambda at all)

Baselines were trained in an earlier, separate benchmark run and live in
results_alexnet/results.json (single fixed-point "probes", no lambda curve);
the single-λ methods live in results_ablation/results.json (curve + lambda
sweep). This script reads both and reports them side by side.

Usage
-----
cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
python pareto_ssl/single_lambda_comparison.py
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "CoMM"))

from pareto_ssl.cost_analysis import profile_method

# (results.json path, key) for every method in scope — explicitly excludes
# every grid-based method.
_METHODS = [
    ("baseline",   "simclr_both",              "pareto_ssl/results_alexnet/results.json"),
    ("baseline",   "clip",                     "pareto_ssl/results_alexnet/results.json"),
    ("baseline",   "gmc",                      "pareto_ssl/results_alexnet/results.json"),
    ("baseline",   "comm",                     "pareto_ssl/results_alexnet/results.json"),
    ("baseline",   "factorcl",                 "pareto_ssl/results_alexnet/results.json"),
    ("baseline",   "factorcl_heads",           "pareto_ssl/results_alexnet/results.json"),
    ("single-λ",   "simclr_single_per_batch",  "pareto_ssl/results_ablation/results.json"),
    ("single-λ",   "factorcl_warmup",          "pareto_ssl/results_ablation/results.json"),
]


def _metrics(result: dict) -> tuple:
    """(share, U_avg, dominance) — dominance is nondominated_ratio for λ-curve
    methods, or 1.0/0.0 (not-dominated/dominated) for fixed-point baselines."""
    pm = result.get("pareto_metrics", {})
    if "curve" in result:
        c = result["curve"]
        share = max(c.get("share", [0]))
        u1, u2 = max(c.get("unique1", [0])), max(c.get("unique2", [0]))
        dominance = pm.get("nondominated_ratio")
    else:
        p = result.get("probes", {})
        share, u1, u2 = p.get("share", 0), p.get("unique1", 0), p.get("unique2", 0)
        dominance = None if "is_dominated" not in pm else float(not pm["is_dominated"])
    return share, (u1 + u2) / 2, dominance


def main():
    parser = argparse.ArgumentParser(description="Compare single-lambda-per-batch methods against baselines.")
    parser.add_argument("--data_dir",   default="data/trifeatures_corr00")
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=512)
    parser.add_argument("--proj_dim",   type=int, default=256)
    parser.add_argument("--lr",         type=float, default=3e-4)
    parser.add_argument("--skip_flops", action="store_true")
    parser.add_argument("--out_file",   default="pareto_ssl/single_lambda_vs_baselines.md")
    args = parser.parse_args()

    _cache = {}
    rows = []
    for group, key, path in _METHODS:
        if path not in _cache:
            with open(path) as f:
                _cache[path] = json.load(f)
        if key not in _cache[path]:
            rows.append({"group": group, "key": key, "missing": True})
            continue
        share, u_avg, dominance = _metrics(_cache[path][key])
        rows.append({"group": group, "key": key, "share": share, "u_avg": u_avg, "dominance": dominance})

    if not args.skip_flops:
        for r in rows:
            if r.get("missing"):
                continue
            print(f"  measuring FLOPs for '{r['key']}' ...")
            prof = profile_method(r["key"], args.data_dir, args.device, args.batch_size,
                                   args.latent_dim, args.proj_dim, args.lr)
            r["flops"] = prof.get("flops_per_batch")

    lines = [
        "# Single-λ-per-batch methods vs plain baselines",
        "",
        "(Grid-based methods — simclr_grid_per_batch, hyper_lambda, and all their",
        "no_smooth/no_div/hypenc/proj variants — deliberately excluded.)",
        "",
        "| Group | Method | share | U_avg | dominance | FLOPs/step |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: (r["group"], -r.get("u_avg", 0))):
        if r.get("missing"):
            lines.append(f"| {r['group']} | {r['key']} | — | — | — | — |")
            continue
        flops_str = f"{r['flops']/1e12:.2f} T" if r.get("flops") else "—"
        dom_str = f"{r['dominance']:.2f}" if r["dominance"] is not None else "—"
        lines.append(f"| {r['group']} | {r['key']} | {r['share']:.3f} | {r['u_avg']:.3f} | {dom_str} | {flops_str} |")

    Path(args.out_file).write_text("\n".join(lines) + "\n")
    print(f"\nWritten to {args.out_file}\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
