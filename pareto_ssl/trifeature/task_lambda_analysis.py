#!/usr/bin/env python
"""
Trifeature: does each TASK select a different λ (or simplex preference)?

This is the core claim of the λ-conditioned SSL work. The script produces the two
pieces of evidence a reviewer will ask for:

  1. CROSS-TASK MATRIX — accuracy of task t when using the preference chosen for
     task s. Diagonal dominance = each task genuinely needs its own operating
     point; the off-diagonal drop is the cost of using the wrong one.

  2. BETWEEN- vs WITHIN-task VARIANCE of the selected preference, across seeds.
     The claim only holds if tasks differ MORE than seeds do (ratio >> 1). This is
     the same test that FAILED on the affect datasets (ratio 0.33), so passing it
     here is what makes the trifeature result meaningful.

Handles both parameterisations transparently:
  * 1-D λ methods  -> "lambdas" (11 points), preference = scalar λ
  * LoRA-Simplex   -> "preferences" (side-5 grid, 15 points), preference = (λ_R, λ_U1, λ_U2)

Usage:
  # merged results.json (after merge_results.py)
  python pareto_ssl/trifeature/task_lambda_analysis.py --results pareto_ssl/results_15shapes/results.json

  # or scan the per-method parts (no merge needed); seeds inferred from "<method>_s<seed>"
  python pareto_ssl/trifeature/task_lambda_analysis.py --parts pareto_ssl/results_15shapes_jeanzay/_parts

  # restrict to some methods
  python pareto_ssl/trifeature/task_lambda_analysis.py --parts ... --methods simclr_lora_simplex simclr_lora_linear
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

TASKS = ("share", "unique1", "unique2")

# Which SIMPLEX coordinates each task can actually see. The probe routes
# share/unique1 through head m1 -> (λ_R, λ_U1) and unique2 through head m2 ->
# (λ_R, λ_U2). The remaining coordinate has NO effect on that task's
# representation, so its "chosen" value is unconstrained noise and must not be
# reported as a preference or fed into the variance test.
SEEN = {"share": (0, 1), "unique1": (0, 1), "unique2": (0, 2)}
COORD_NAME = ("λ_R", "λ_U1", "λ_U2")
TIE_TOL = 1e-4                      # accuracies within this are treated as tied


def _points(curve):
    """Return (list_of_preferences, label_fn). A preference is a tuple."""
    if "preferences" in curve:                      # LoRA-Simplex
        pts = [tuple(round(float(c), 3) for c in p) for p in curve["preferences"]]
        return pts, lambda p: "(" + ",".join(f"{c:.2f}" for c in p) + ")"
    lams = curve.get("lambdas") or []               # 1-D λ
    return [(round(float(l), 3),) for l in lams], lambda p: f"{p[0]:.1f}"


def _load(args):
    """-> {method: {seed: curve_dict}}"""
    runs = defaultdict(dict)
    if getattr(args, "seeds_json", None):
        with open(args.seeds_json) as f:
            d = json.load(f)
        for m, a in d.items():
            key = "preferences" if "preferences" in a else "lambdas"
            for s, c in a.get("per_seed", {}).items():
                runs[m][s] = {key: a[key], **c}
        return {m: v for m, v in runs.items() if not args.methods or m in args.methods}
    if args.results:
        with open(args.results) as f:
            d = json.load(f)
        for k, v in d.items():
            c = v.get("curve") or {}
            if "share" not in c:
                continue
            m = re.sub(r"_s(\d+)$", "", k)
            s = (re.search(r"_s(\d+)$", k) or [None, "42"])[1]
            runs[m][s] = c
    else:
        for p in sorted(glob.glob(os.path.join(args.parts, "*", "results.json"))):
            try:
                with open(p) as f:
                    d = json.load(f)
            except Exception:
                continue
            for k, v in d.items():
                c = v.get("curve") or {}
                if "share" not in c:
                    continue
                m = re.sub(r"_s(\d+)$", "", k)
                s = (re.search(r"_s(\d+)$", k) or [None, "42"])[1]
                runs[m][s] = c
    if args.methods:
        runs = {m: v for m, v in runs.items() if m in args.methods}
    return runs


def _effective(pref, task):
    """Sub-tuple of `pref` that `task` actually sees, renormalised to sum 1.

    1-D λ (len-1 preference) is returned unchanged — every task sees it.
    """
    if len(pref) < 3:
        return pref
    idx = SEEN[task]
    sub = [pref[i] for i in idx]
    tot = sum(sub)
    return tuple(round(v / tot, 4) if tot > 0 else 0.0 for v in sub)


def _eff_label(pref, task):
    if len(pref) < 3:
        return f"{pref[0]:.1f}"
    idx = SEEN[task]
    eff = _effective(pref, task)
    return "(" + ", ".join(f"{COORD_NAME[i]}={v:.2f}" for i, v in zip(idx, eff)) + ")"


def _star(curve, pts, task):
    """Preference maximising `task`. Ties are resolved to the candidate whose
    EFFECTIVE coordinates are most extreme (furthest from uniform), and the tie
    count is returned so an ambiguous argmax can be flagged rather than trusted."""
    acc = curve[task]
    best = max(acc)
    tied = [j for j, v in enumerate(acc) if best - v <= TIE_TOL]
    if len(tied) > 1:
        def spread(j):
            e = _effective(pts[j], task)
            return max(e) - min(e) if len(e) > 1 else abs(e[0] - 0.5)
        tied.sort(key=spread, reverse=True)
    i = tied[0]
    return pts[i], i, acc, len(tied)


def cross_task_matrix(curve, label):
    pts, fmt = _points(curve)
    if not all(t in curve and len(curve[t]) == len(pts) for t in TASKS):
        return None
    star, idx, ties = {}, {}, {}
    for t in TASKS:
        star[t], idx[t], _, ties[t] = _star(curve, pts, t)
    simplex = len(pts[0]) >= 3
    print(f"\n  EFFECTIVE preference per task (only the coordinates that task sees):")
    for t in TASKS:
        tie = f"   [{ties[t]} tied — argmax ambiguous]" if ties[t] > 1 else ""
        full = f"   full={fmt(star[t])}" if simplex else ""
        print(f"    {t:9s} {_eff_label(star[t], t)}{full}{tie}")
    print(f"\n  {'task':9s} " + " ".join(f"{'pref*_'+t[:7]:>14s}" for t in TASKS) + "    own-vs-worst")
    ok = 0
    for t in TASKS:
        vals = {s: curve[t][idx[s]] for s in TASKS}
        own, worst = vals[t], min(vals.values())
        best_other = max(v for s, v in vals.items() if s != t)
        ok += own >= best_other - 1e-9
        row = " ".join(f"{vals[s]:14.4f}" for s in TASKS)
        gain = f"+{own - worst:.4f}  ({own/worst:.2f}x)" if worst > 0 else "—"
        print(f"  {t:9s} {row}    {gain}")
    print(f"  diagonal dominance: {ok}/{len(TASKS)} tasks best under their OWN preference")
    return star


def variance_test(per_seed_stars):
    """between- vs within-task variance of the selected preference.

    For the SIMPLEX the tasks live in different coordinate sub-spaces, so the test
    is run on λ_R — the one coordinate every task sees, and the axis the claim is
    really about (shared tasks should want more R than unique tasks). Each task's
    own-component weight is reported alongside for interpretation.
    """
    dims = len(next(iter(per_seed_stars.values()))[0])
    if dims >= 3:
        means, sds = {}, {}
        for t, lst in per_seed_stars.items():
            vals = [_effective(p, t)[0] for p in lst]      # renormalised λ_R
            means[t] = st.mean(vals)
            sds[t] = st.pstdev(vals) if len(vals) > 1 else 0.0
        print(f"\n  comparing on λ_R (renormalised over the coords each task sees):")
        for t in TASKS:
            print(f"    {t:9s} λ_R = {means[t]:.3f} ± {sds[t]:.3f}")
        B, W = st.pstdev(list(means.values())), st.mean(list(sds.values()))
    else:
        means, sds = {}, {}
        for t, lst in per_seed_stars.items():
            vals = [p[0] for p in lst]
            means[t] = st.mean(vals)
            sds[t] = st.pstdev(vals) if len(vals) > 1 else 0.0
        B, W = st.pstdev(list(means.values())), st.mean(list(sds.values()))
    print(f"\n  BETWEEN-task sd of selected preference = {B:.3f}")
    print(f"  WITHIN-task  sd across seeds           = {W:.3f}")
    if W > 0:
        r = B / W
        print(f"  ratio = {r:.2f}   -> {'CLAIM HOLDS (tasks differ more than seeds)' if r > 1 else 'NOT SUPPORTED (seed noise dominates)'}")
    else:
        print(f"  ratio = inf (zero seed variance) -> CLAIM HOLDS trivially; needs >1 seed to be meaningful")
    return B, W


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--results", help="merged results.json")
    g.add_argument("--parts", help="_parts directory to scan")
    g.add_argument("--seeds_json", help="results_seeds.json from merge_seeds.py --all_seeds")
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--save_json", default=None)
    args = ap.parse_args()

    runs = _load(args)
    if not runs:
        print("No trifeature curves found (need per-task 'share'/'unique1'/'unique2').")
        return
    out = {}
    for m, seeds in sorted(runs.items()):
        print(f"\n{'='*88}\n=== {m}   ({len(seeds)} seed(s): {', '.join(sorted(seeds))})\n{'='*88}")
        stars = defaultdict(list)
        for s in sorted(seeds):
            print(f"\n--- seed {s} ---")
            st_ = cross_task_matrix(seeds[s], m)
            if st_:
                for t, p in st_.items():
                    stars[t].append(p)
        if stars and len(next(iter(stars.values()))) >= 2:
            print(f"\n--- across {len(next(iter(stars.values())))} seeds ---")
            for t in TASKS:
                print(f"  {t:9s} effective: {[_effective(p, t) for p in stars[t]]}")
            B, W = variance_test(stars)
            out[m] = {"between": B, "within": W,
                      "stars": {t: [list(p) for p in v] for t, v in stars.items()}}
        elif stars:
            print("\n  (single seed — run more seeds for the variance test)")
            out[m] = {"stars": {t: [list(p) for p in v] for t, v in stars.items()}}
    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nsaved -> {args.save_json}")


if __name__ == "__main__":
    main()
