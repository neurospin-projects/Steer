#!/usr/bin/env python
"""
Seed-aware merge for the trifeature _parts/ layout. Never deletes anything.

Folder naming in _parts/ is either
    <method>            -> treated as seed 42 (legacy single-seed runs)
    <method>_s<seed>    -> explicit seed
Both are recognised, so old and new runs coexist without renaming or removal.

Two modes:

  DEFAULT (no --seeds)  — behaves like merge_results.py: merges the SEED-42 run of
  every method into <out_dir>/results.json, recomputes Pareto metrics jointly and
  regenerates the plot. Backwards compatible.

  --seeds / --all_seeds — aggregates ACROSS seeds. Writes <out_dir>/results_seeds.json
  with, per method: the per-seed curves, the mean curve, the std curve and n_seeds.
  results.json is left untouched so the single-seed pipeline keeps working.

Usage:
  python pareto_ssl/trifeature/merge_seeds.py --out_dir pareto_ssl/results_15shapes_jeanzay
  python pareto_ssl/trifeature/merge_seeds.py --out_dir ... --seeds 42 43 44 45 46
  python pareto_ssl/trifeature/merge_seeds.py --out_dir ... --all_seeds
"""
import argparse
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

TASKS = ("share", "unique1", "unique2")


def scan(parts_dir):
    """-> {method: {seed: (folder, entry_dict)}}, plus a list of problems."""
    found, bad = defaultdict(dict), []
    if not os.path.isdir(parts_dir):
        return found, [(parts_dir, "no _parts directory")]
    for folder in sorted(os.listdir(parts_dir)):
        p = os.path.join(parts_dir, folder, "results.json")
        if not os.path.exists(p):
            bad.append((folder, "no results.json — job running, crashed, or never started"))
            continue
        try:
            with open(p) as f:
                d = json.load(f)
        except json.JSONDecodeError as e:
            bad.append((folder, f"corrupt JSON ({e})"))
            continue
        if folder not in d:
            bad.append((folder, f"key mismatch — folder '{folder}' vs keys {list(d.keys())}"))
            continue
        m = re.sub(r"_s(\d+)$", "", folder)
        s = (re.search(r"_s(\d+)$", folder) or [None, "42"])[1]
        if s in found[m]:
            bad.append((folder, f"duplicate seed {s} for '{m}' (also {found[m][s][0]}) — keeping this one"))
        found[m][s] = (folder, d[folder])
    return found, bad


def merge_single(found, out_dir, seed="42"):
    from pareto_ssl.benchmark import compute_all_pareto_metrics
    from pareto_ssl.plot_pareto import plot_pareto
    results_path = os.path.join(out_dir, "results.json")
    all_results = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            all_results = json.load(f)
        print(f"Loaded {len(all_results)} previously-merged method(s)")
    merged = []
    for m, by_seed in sorted(found.items()):
        if seed not in by_seed:
            continue
        entry = dict(by_seed[seed][1])
        entry.pop("pareto_metrics", None)     # stale; recomputed jointly below
        all_results[m] = entry
        merged.append(m)
    if merged:
        for m, mt in compute_all_pareto_metrics(all_results, out_dir).items():
            all_results[m]["pareto_metrics"] = mt
        os.makedirs(out_dir, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)
        plot_pareto(all_results, out_dir)
    print(f"\nMerged {len(merged)} method(s) at seed {seed} -> {results_path}")
    for m in merged:
        print(f"  OK      {m}")
    return merged


def aggregate(found, out_dir, seeds):
    out, path = {}, os.path.join(out_dir, "results_seeds.json")
    for m, by_seed in sorted(found.items()):
        use = [s for s in sorted(by_seed) if seeds is None or s in seeds]
        curves = {s: (by_seed[s][1].get("curve") or {}) for s in use}
        curves = {s: c for s, c in curves.items() if all(t in c for t in TASKS)}
        if not curves:
            continue
        ref = next(iter(curves.values()))
        key = "preferences" if "preferences" in ref else "lambdas"
        n = len(ref[TASKS[0]])
        ok = {s: c for s, c in curves.items() if len(c[TASKS[0]]) == n}
        if len(ok) < len(curves):
            print(f"  [warn] {m}: dropped {len(curves)-len(ok)} seed(s) with a different grid length")
        if not ok:
            continue
        agg = {"n_seeds": len(ok), "seeds": sorted(ok), key: ref[key], "per_seed": {}, "mean": {}, "std": {}}
        for s, c in ok.items():
            agg["per_seed"][s] = {t: c[t] for t in TASKS}
        for t in TASKS:
            cols = [[ok[s][t][i] for s in ok] for i in range(n)]
            agg["mean"][t] = [st.mean(c) for c in cols]
            agg["std"][t] = [st.pstdev(c) if len(c) > 1 else 0.0 for c in cols]
        out[m] = agg
        print(f"  {m:34s} n_seeds={len(ok)}  seeds={','.join(sorted(ok))}  grid={n}")
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nAggregated {len(out)} method(s) -> {path}")
    print("results.json left untouched.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="pareto_ssl/results_15shapes_jeanzay")
    ap.add_argument("--seeds", nargs="+", default=None,
                    help="aggregate across these seeds (default: merge seed 42 only)")
    ap.add_argument("--all_seeds", action="store_true", help="aggregate across every seed found")
    ap.add_argument("--seed", default="42", help="which seed the default single-seed merge uses")
    args = ap.parse_args()

    parts = os.path.join(args.out_dir, "_parts")
    found, bad = scan(parts)
    print(f"Scanned {parts}: {len(found)} method(s), "
          f"{sum(len(v) for v in found.values())} run(s)\n")
    for m, by_seed in sorted(found.items()):
        print(f"  {m:34s} seeds: {', '.join(sorted(by_seed))}")
    if bad:
        print(f"\n{len(bad)} folder(s) skipped:")
        for f, why in bad:
            print(f"  SKIP    {f} — {why}")
    print()

    if args.all_seeds or args.seeds:
        aggregate(found, args.out_dir, set(args.seeds) if args.seeds else None)
    else:
        merge_single(found, args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
