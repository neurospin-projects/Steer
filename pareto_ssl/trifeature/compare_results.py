#!/usr/bin/env python
"""
Compare two pareto_ssl/benchmark.py results.json files (e.g. the rosette
reference vs. a Jean-Zay run) and report per-method / per-metric deltas.

Usage:
  python pareto_ssl/trifeature/compare_results.py \\
      pareto_ssl/results_15shapes/results.json \\
      /path/to/jeanzay/results_15shapes/results.json \\
      [--threshold 0.05]

Fixed methods (simclr_both, clip, gmc, comm, factorcl_heads, factorcl):
  compares probes.share / unique1 / unique2.

Lambda methods (simclr_single_per_batch, factorcl_warmup, simclr_lora_*):
  compares the curve.share / unique1 / unique2 arrays point-by-point (mean +
  max abs diff) and the summary pareto_metrics (best_U1, best_U2, best_U,
  HV_lambda, PCG).

Exit code: 0 if every method is within --threshold, 1 otherwise (so this can
be used as a CI-style gate, not just eyeballed).
"""
import argparse
import json
import sys


def _fmt(x):
    return f"{x:+.4f}" if isinstance(x, (int, float)) else str(x)


def compare_fixed(name, a, b, threshold):
    pa, pb = a["probes"], b["probes"]
    ok = True
    print(f"  {'metric':<10} {'ref':>8} {'other':>8} {'delta':>8}")
    for key in ("share", "unique1", "unique2"):
        va, vb = pa.get(key), pb.get(key)
        if va is None or vb is None:
            print(f"  {key:<10} {'--':>8} {'--':>8}   MISSING")
            ok = False
            continue
        d = vb - va
        flag = "" if abs(d) <= threshold else "  <-- OVER THRESHOLD"
        ok &= abs(d) <= threshold
        print(f"  {key:<10} {va:>8.4f} {vb:>8.4f} {_fmt(d):>8}{flag}")
    return ok


def compare_lambda(name, a, b, threshold):
    ca, cb = a["curve"], b["curve"]
    ok = True

    la, lb = ca.get("lambdas", []), cb.get("lambdas", [])
    if la != lb:
        print(f"  WARNING: lambda grids differ (ref={la} other={lb}) — "
              "comparing by matching lambda value only")

    map_b = {lam: i for i, lam in enumerate(lb)}
    print(f"  {'lambda':<8} {'metric':<10} {'ref':>8} {'other':>8} {'delta':>8}")
    for key in ("share", "unique1", "unique2"):
        seq_a = ca.get(key, [])
        seq_b = cb.get(key, [])
        diffs = []
        for lam, va in zip(la, seq_a):
            if lam not in map_b:
                continue
            vb = seq_b[map_b[lam]]
            d = vb - va
            diffs.append(abs(d))
            flag = "" if abs(d) <= threshold else "  <-- OVER THRESHOLD"
            ok &= abs(d) <= threshold
            print(f"  {lam:<8.2f} {key:<10} {va:>8.4f} {vb:>8.4f} {_fmt(d):>8}{flag}")
        if diffs:
            print(f"           {key} summary: mean|Δ|={sum(diffs)/len(diffs):.4f}  max|Δ|={max(diffs):.4f}")

    print()
    pa, pb = a["pareto_metrics"], b["pareto_metrics"]
    print(f"  {'pareto_metric':<18} {'ref':>10} {'other':>10} {'delta':>8}")
    for key in ("best_U1", "best_U2", "best_U", "HV_lambda", "PCG"):
        va, vb = pa.get(key), pb.get(key)
        if va is None or vb is None:
            continue
        d = vb - va
        flag = "" if abs(d) <= threshold else "  <-- OVER THRESHOLD"
        ok &= abs(d) <= threshold
        print(f"  {key:<18} {va:>10.4f} {vb:>10.4f} {_fmt(d):>8}{flag}")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ref_json", help="Reference results.json (e.g. rosette pareto_ssl/results_15shapes/results.json)")
    p.add_argument("other_json", help="Results to check (e.g. downloaded from Jean-Zay)")
    p.add_argument("--threshold", type=float, default=0.05,
                   help="Max acceptable abs delta per metric before flagging (default 0.05)")
    args = p.parse_args()

    with open(args.ref_json) as f:
        ref = json.load(f)
    with open(args.other_json) as f:
        other = json.load(f)

    all_methods = sorted(set(ref) | set(other))
    overall_ok = True

    for method in all_methods:
        print(f"\n{'='*60}\n{method}\n{'='*60}")
        if method not in ref:
            print(f"  MISSING in {args.ref_json} — skipping (only in other)")
            continue
        if method not in other:
            print(f"  MISSING in {args.other_json} — not yet run there")
            overall_ok = False
            continue

        a, b = ref[method], other[method]
        is_lambda = "curve" in a or "curve" in b
        if is_lambda:
            ok = compare_lambda(method, a, b, args.threshold)
        else:
            ok = compare_fixed(method, a, b, args.threshold)
        overall_ok &= ok
        print(f"  --> {'OK' if ok else 'MISMATCH'} (threshold={args.threshold})")

    print(f"\n{'='*60}")
    print("OVERALL:", "PASS — all methods within threshold" if overall_ok else "FAIL — see MISMATCH/MISSING above")
    print(f"{'='*60}")
    sys.exit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
