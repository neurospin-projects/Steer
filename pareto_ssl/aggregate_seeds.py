"""
Aggregate benchmark results across multiple seeds.

Reads  results_seeds/seed_*/results.json
Prints mean ± std table for every method / metric.
Saves  results_seeds/summary.json  with full per-method stats.

Usage (on Jean Zay or locally after copying the results back):
  python pareto_ssl/aggregate_seeds.py \
      --seeds_dir pareto_ssl/results_seeds
"""

import argparse
import json
import os
import numpy as np


TASKS = ["share", "unique1", "unique2"]


def _collect(seeds_dir):
    """Return list of (seed_label, results_dict) for every completed seed."""
    runs = []
    for name in sorted(os.listdir(seeds_dir)):
        rpath = os.path.join(seeds_dir, name, "results.json")
        if not os.path.isfile(rpath):
            print(f"  [skip] {name}/results.json not found")
            continue
        with open(rpath) as f:
            data = json.load(f)
        runs.append((name, data))
        print(f"  loaded {name}  ({len(data)} methods)")
    return runs


def _auc(xs, ys):
    xs, ys = list(xs), list(ys)
    xs_fill = [0] + xs
    ys_fill = [ys[0]] + ys
    return sum(0.5 * (ys_fill[i] + ys_fill[i+1]) * (xs_fill[i+1] - xs_fill[i])
               for i in range(len(xs_fill) - 1))


def aggregate(runs):
    """
    Returns a dict keyed by method name.
    For baseline (fixed) methods:
      {share: {mean, std}, unique1: {mean, std}, unique2: {mean, std}, u_avg: {mean, std}}
    For lambda methods (curve):
      per-lambda {share, unique1, unique2} mean/std +
      best-per-task mean/std +
      auc mean/std
    """
    # Collect all method keys across all seeds
    all_methods = set()
    for _, d in runs:
        all_methods.update(d.keys())

    summary = {}

    for method in sorted(all_methods):
        seed_data = [d[method] for _, d in runs if method in d]
        if not seed_data:
            continue

        n = len(seed_data)
        is_lambda = "curve" in seed_data[0]

        if not is_lambda:
            # baseline: single probe dict per seed
            per_task = {t: [sd["probes"][t] for sd in seed_data if t in sd.get("probes", {})]
                        for t in TASKS}
            stats = {}
            for t in TASKS:
                vals = per_task[t]
                stats[t] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)),
                             "n": len(vals), "values": [round(v, 4) for v in vals]}
            u_avg = [(sd["probes"]["unique1"] + sd["probes"]["unique2"]) / 2
                     for sd in seed_data if "unique1" in sd.get("probes", {}) and "unique2" in sd.get("probes", {})]
            stats["u_avg"] = {"mean": float(np.mean(u_avg)), "std": float(np.std(u_avg, ddof=0)),
                              "n": len(u_avg), "values": [round(v, 4) for v in u_avg]}
            summary[method] = {"type": "fixed", "n_seeds": n, "stats": stats}

        else:
            # lambda method: align by lambda index (assume same 11-point grid each seed)
            lambdas = seed_data[0]["curve"]["lambdas"]
            per_lam = {}
            for i, lam in enumerate(lambdas):
                lam_stats = {}
                for t in TASKS:
                    vals = [sd["curve"][t][i] for sd in seed_data if len(sd["curve"].get(t, [])) > i]
                    lam_stats[t] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)),
                                    "values": [round(v, 4) for v in vals]}
                per_lam[round(lam, 2)] = lam_stats

            # best per task across the lambda sweep (oracle-best)
            best_stats = {}
            for t in TASKS:
                best_per_seed = [max(sd["curve"][t]) for sd in seed_data]
                best_stats[t] = {"mean": float(np.mean(best_per_seed)),
                                 "std": float(np.std(best_per_seed, ddof=0)),
                                 "values": [round(v, 4) for v in best_per_seed]}

            # AUC (share vs u_avg, extended to x=0)
            aucs = []
            for sd in seed_data:
                xs = sd["curve"]["share"]
                ys = [(sd["curve"]["unique1"][i] + sd["curve"]["unique2"][i]) / 2
                      for i in range(len(xs))]
                aucs.append(_auc(xs, ys))
            auc_stats = {"mean": float(np.mean(aucs)), "std": float(np.std(aucs, ddof=0)),
                         "values": [round(v, 4) for v in aucs]}

            summary[method] = {
                "type": "lambda",
                "n_seeds": n,
                "lambdas": lambdas,
                "per_lambda": per_lam,
                "best": best_stats,
                "auc": auc_stats,
            }

    return summary


def print_table(summary):
    sep = "─" * 72

    # ── Fixed baselines ────────────────────────────────────────────────────
    print(f"\n{'FIXED BASELINES':^72}")
    print(sep)
    print(f"{'method':<26} {'share':>14} {'unique1':>14} {'unique2':>14}")
    print(sep)
    for method, info in summary.items():
        if info["type"] != "fixed":
            continue
        s = info["stats"]
        def fmt(t):
            return f"{s[t]['mean']:.4f} ± {s[t]['std']:.4f}"
        print(f"{method:<26} {fmt('share'):>14} {fmt('unique1'):>14} {fmt('unique2'):>14}")
    print(sep)

    # ── Lambda methods ─────────────────────────────────────────────────────
    print(f"\n{'LAMBDA METHODS — oracle-best per task':^72}")
    print(sep)
    print(f"{'method':<26} {'best share':>14} {'best U1':>14} {'best U2':>14} {'AUC':>12}")
    print(sep)
    for method, info in summary.items():
        if info["type"] != "lambda":
            continue
        b = info["best"]
        a = info["auc"]
        def fmt(t):
            return f"{b[t]['mean']:.4f} ± {b[t]['std']:.4f}"
        auc_str = f"{a['mean']:.4f} ± {a['std']:.4f}"
        print(f"{method:<26} {fmt('share'):>14} {fmt('unique1'):>14} {fmt('unique2'):>14} {auc_str:>12}")
    print(sep)

    # ── Lambda curves (per-lambda mean) ───────────────────────────────────
    for method, info in summary.items():
        if info["type"] != "lambda":
            continue
        print(f"\n{method} — per-λ probe (mean ± std over {info['n_seeds']} seeds)")
        print(f"  {'λ':>5}  {'share':>14}  {'unique1':>14}  {'unique2':>14}")
        print(f"  {'─'*5}  {'─'*14}  {'─'*14}  {'─'*14}")
        for lam, lam_stats in info["per_lambda"].items():
            def fmt(t):
                return f"{lam_stats[t]['mean']:.4f} ± {lam_stats[t]['std']:.4f}"
            print(f"  {lam:>5.2f}  {fmt('share'):>14}  {fmt('unique1'):>14}  {fmt('unique2'):>14}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds_dir", required=True,
                        help="Directory containing seed_N/ subdirectories")
    parser.add_argument("--out", default=None,
                        help="Path to write summary JSON (default: <seeds_dir>/summary.json)")
    args = parser.parse_args()

    print(f"\nLoading results from: {args.seeds_dir}")
    runs = _collect(args.seeds_dir)

    if not runs:
        print("No completed runs found. Make sure seed_*/results.json files exist.")
        return

    print(f"\n{len(runs)} seeds loaded: {[r[0] for r in runs]}")
    summary = aggregate(runs)
    print_table(summary)

    out_path = args.out or os.path.join(args.seeds_dir, "summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {out_path}")


if __name__ == "__main__":
    main()
