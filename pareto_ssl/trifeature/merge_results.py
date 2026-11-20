#!/usr/bin/env python
"""
Merge per-method results from launch_benchmark_15shapes.sh's one-job-per-method
runs into a Jean-Zay-only results.json.

IMPORTANT: this writes to pareto_ssl/results_15shapes_jeanzay/results.json — a
SEPARATE file from the rosette reference (pareto_ssl/results_15shapes/results.json).
Jean-Zay runs are never merged into or allowed to overwrite the rosette numbers;
they accumulate in their own file so you can diff the two side by side.

Each SLURM job trains exactly one method into its own private folder
(pareto_ssl/results_15shapes_jeanzay/_parts/<method>/results.json) — so
concurrent jobs never write the same file. This script:
  1. Loads the existing Jean-Zay results.json (if any) — previously merged
     methods are kept, so each new launch_benchmark_15shapes.sh call just adds
     its methods on top (incremental accumulation).
  2. Reads every _parts/<method>/results.json it can find and merges the
     description + probes/curve into the combined dict (dropping any stale
     per-part pareto_metrics — those were computed in isolation against a
     single method and are meaningless).
  3. Recomputes pareto_metrics (HV, PCG, dominance, ...) JOINTLY across every
     merged method, via pareto_ssl.benchmark.compute_all_pareto_metrics —
     these are relative metrics, so this step matters, it's not just bookkeeping.
  4. Regenerates pareto_frontier.png via pareto_ssl.plot_pareto.plot_pareto.
  5. Prints a clean, aligned summary table of every method now in the file, plus
     a per-part OK / FAILED report (job still running, crashed, or truncated) —
     the FAILED lines are your "what failed" answer, no log-digging needed.

Usage:
  python pareto_ssl/trifeature/merge_results.py
  python pareto_ssl/trifeature/merge_results.py --out_dir pareto_ssl/results_15shapes_jeanzay

Exit code: 0 if every folder under _parts/ merged successfully, 1 otherwise.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "CoMM"))

from pareto_ssl.benchmark import compute_all_pareto_metrics
from pareto_ssl.plot_pareto import plot_pareto


def _summary_row(method, data):
    """Return (share, unique1, unique2, note) for one method entry."""
    if "curve" in data:
        curve = data["curve"]
        s  = max(curve.get("share",   [0]))
        u1 = max(curve.get("unique1", [0]))
        u2 = max(curve.get("unique2", [0]))
        return s, u1, u2, "oracle-best (lambda)"
    p = data.get("probes", {})
    return p.get("share", 0), p.get("unique1", 0), p.get("unique2", 0), "fixed"


def print_summary_table(all_results):
    """Aligned table — method-name column sized to the longest name present,
    so numbers always line up under their headers regardless of name length."""
    if not all_results:
        return
    mw = max(len("method"), max(len(m) for m in all_results))
    header = (f"  {'method':<{mw}}  {'share':>8}  {'unique1':>8}  "
              f"{'unique2':>8}  notes")
    rule = "  " + "-" * (len(header) - 2)
    print("\n" + rule)
    print(header)
    print(rule)
    # fixed methods first, then lambda — stable, readable grouping
    def _sortkey(item):
        return (0 if "curve" not in item[1] else 1, item[0])
    for method, data in sorted(all_results.items(), key=_sortkey):
        s, u1, u2, note = _summary_row(method, data)
        print(f"  {method:<{mw}}  {s:>8.4f}  {u1:>8.4f}  {u2:>8.4f}  {note}")
    print(rule)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="pareto_ssl/results_15shapes_jeanzay",
                    help="Jean-Zay results dir (contains _parts/ and the Jean-Zay-only results.json)")
    args = p.parse_args()

    out_dir = args.out_dir
    parts_dir = os.path.join(out_dir, "_parts")
    results_path = os.path.join(out_dir, "results.json")

    all_results = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            all_results = json.load(f)
        print(f"Loaded {len(all_results)} previously-merged method(s) from {results_path}")

    if not os.path.isdir(parts_dir):
        print(f"No {parts_dir}/ found — nothing to merge.")
        sys.exit(0)

    merged, failed = [], []
    for method in sorted(os.listdir(parts_dir)):
        part_json = os.path.join(parts_dir, method, "results.json")
        if not os.path.exists(part_json):
            failed.append((method, "no results.json — job still running, crashed, or never started"))
            continue
        try:
            with open(part_json) as f:
                part = json.load(f)
        except json.JSONDecodeError as e:
            failed.append((method, f"corrupt/truncated JSON ({e})"))
            continue
        if method not in part:
            failed.append((method, f"results.json exists but has no '{method}' key — got {list(part.keys())}"))
            continue

        entry = dict(part[method])
        entry.pop("pareto_metrics", None)  # stale, computed in isolation — recomputed below
        all_results[method] = entry
        merged.append(method)

    if merged:
        pareto_metrics = compute_all_pareto_metrics(all_results, out_dir)
        for method, mt in pareto_metrics.items():
            all_results[method]["pareto_metrics"] = mt

        os.makedirs(out_dir, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)
        plot_pareto(all_results, out_dir)

    print(f"\n{'='*60}")
    print(f"Merged {len(merged)} method(s) into {results_path}:")
    for m in merged:
        print(f"  OK      {m}")
    if failed:
        print(f"\n{len(failed)} method(s) NOT merged:")
        for m, reason in failed:
            log_glob = f"Output/logs/tf15_{m}_s*.err"
            print(f"  FAILED  {m} — {reason}")
            print(f"          check: {log_glob}")

    print(f"\nresults.json now has {len(all_results)} total method(s).")
    print_summary_table(all_results)

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
