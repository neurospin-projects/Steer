"""
Paper-Ready Ablation Summary — Pareto SSL
==========================================
Collapses results_ablation/results.json into the small set of numbers that
actually belong in a paper table: share (shared-info ceiling), U_avg (mean
best unique-info captured), and training cost in FLOPs/step (measured, not
estimated — see cost_analysis.py). Pareto/uniformity diagnostics, raw
11-point curves, etc. are left out on purpose; they're useful for debugging,
not for a results table.

Usage
-----
cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
python pareto_ssl/paper_table.py --out_dir pareto_ssl/results_ablation
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "CoMM"))

from pareto_ssl.ablation_study import ABLATION_PAIRS, ABLATIONS
from pareto_ssl.cost_analysis import profile_method

# result_key -> (method passed to train_encoders, encoder_param override or None)
# Only encoder_param changes FLOPs (alpha_smooth/beta_div=0 just zero a loss
# weight; the same ops still run either way), so that's the only override needed.
_KEY_TO_RUN_CONFIG = {
    "simclr_grid_per_batch":    ("simclr_grid_per_batch",    None),
    "simclr_single_per_batch":  ("simclr_single_per_batch",  None),
    "factorcl_warmup":          ("factorcl_warmup",          None),
    "hyper_lambda":             ("hyper_lambda",              None),
    "simclr_hyper_no_smooth":   ("simclr_grid_per_batch",    None),
    "simclr_hyper_no_div":      ("simclr_grid_per_batch",    None),
    "simclr_hyper_hypenc":      ("simclr_grid_per_batch",    "encoder"),
    "simclr_hyper_proj":        ("simclr_grid_per_batch",    "projection"),
}


def _metrics(result: dict) -> tuple:
    """(share, U_avg, nondominated_ratio, uniformity_score)."""
    if "curve" in result:
        c = result["curve"]
        share = max(c.get("share", [0]))
        u1, u2 = max(c.get("unique1", [0])), max(c.get("unique2", [0]))
    else:
        p = result.get("probes", {})
        share, u1, u2 = p.get("share", 0), p.get("unique1", 0), p.get("unique2", 0)
    pm = result.get("pareto_metrics", {})
    return share, (u1 + u2) / 2, pm.get("nondominated_ratio"), pm.get("uniformity_score")


def main():
    parser = argparse.ArgumentParser(description="Build a paper-ready ablation summary table.")
    parser.add_argument("--out_dir",    default="pareto_ssl/results_ablation")
    parser.add_argument("--data_dir",   default="data/trifeatures_corr00")
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=512)
    parser.add_argument("--proj_dim",   type=int, default=256)
    parser.add_argument("--lr",         type=float, default=3e-4)
    parser.add_argument("--skip_flops", action="store_true",
                         help="Skip the FLOPs measurement pass (re-uses '--' if results.json lacks it).")
    args = parser.parse_args()

    with open(Path(args.out_dir) / "results.json") as f:
        results = json.load(f)

    # One row per ablation arm (ref + ablated), in ABLATION_PAIRS order.
    rows = []
    seen_keys = set()
    for ref_id, abl_id, label in ABLATION_PAIRS:
        for abl_role, abl_lookup_id in (("Reference", ref_id), ("Ablated", abl_id)):
            key = ABLATIONS[abl_lookup_id]["key"]
            if key not in results:
                rows.append({"group": label, "role": abl_role, "key": key, "missing": True})
                continue
            share, u_avg, nd_ratio, uniformity = _metrics(results[key])
            rows.append({"group": label, "role": abl_role, "key": key,
                         "share": share, "u_avg": u_avg,
                         "nd_ratio": nd_ratio, "uniformity": uniformity})
            seen_keys.add(key)

    flops_cache = {}
    if not args.skip_flops:
        for r in rows:
            key = r["key"]
            if key in flops_cache or r.get("missing"):
                continue
            method, enc_param = _KEY_TO_RUN_CONFIG.get(key, (key, None))
            print(f"  measuring FLOPs for '{key}' (method={method}, encoder_param={enc_param}) ...")
            prof = profile_method(method, args.data_dir, args.device, args.batch_size,
                                   args.latent_dim, args.proj_dim, args.lr, encoder_param=enc_param)
            flops_cache[key] = prof.get("flops_per_batch")

    for r in rows:
        r["flops"] = flops_cache.get(r["key"])

    # ── Render markdown table ────────────────────────────────────────────────
    lines = [
        "# Pareto SSL — Ablation Summary",
        "",
        "| Ablation | Variant | share | U_avg | dominance | uniformity | FLOPs/step |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.get("missing"):
            lines.append(f"| {r['group']} | {r['role']} ({r['key']}) | — | — | — | — | — |")
            continue
        flops_str = f"{r['flops']/1e12:.2f} T" if r["flops"] else "—"
        nd_str = f"{r['nd_ratio']:.2f}" if r["nd_ratio"] is not None else "—"
        unif_str = f"{r['uniformity']:.3f}" if r["uniformity"] is not None else "—"
        lines.append(f"| {r['group']} | {r['role']} ({r['key']}) | {r['share']:.3f} | {r['u_avg']:.3f} | "
                      f"{nd_str} | {unif_str} | {flops_str} |")

    out_path = Path(args.out_dir) / "paper_table.md"
    out_path.write_text("\n".join(lines) + "\n")
    print(f"\nWritten to {out_path}\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
