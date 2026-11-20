#!/usr/bin/env python
"""
MultiBench analogue of trifeature's task_lambda_analysis.py.

Question it answers: does each READOUT (both / vision-only / text-only) select a
different preference, reproducibly across seeds — or is the choice seed noise?

On trifeature the equivalent test gives ratio 15.3 (1-D) because share/unique1/
unique2 are genuinely different LABELS. On the affect datasets there is a single
label and the readouts are only different views of it, so the earlier ad-hoc run
gave 0.33 (seed noise dominates). This script makes that comparison repeatable and
extends it to the simplex, where vision and text finally get INDEPENDENT unique
coordinates — the one thing a 1-D λ structurally cannot express.

Reports, per run:
  1. per-seed selected preference for each readout (+ tie flag)
  2. cross-readout matrix — accuracy of readout t at readout s's preference
  3. BETWEEN- vs WITHIN-readout variance; ratio >> 1 = the choice is real
  4. for the simplex: the vision-vs-text separation on their own U coordinates,
     which is the specific thing the simplex was added to enable

Preference handling mirrors the training routing: the VISION readout only ever
sees (λ_R, λ_U_vision) and TEXT only (λ_R, λ_U_text), so the coordinate a readout
cannot see is dropped rather than reported as a choice.

Usage:
  python pareto_ssl/multibench/readout_lambda_analysis.py \
      --results_dir pareto_ssl/multibench/results/Output/probe/multibench --dataset mosei
  # restrict to one architecture
  ... --match filmsimplex
"""
import argparse
import glob
import json
import os
import random
import re
import statistics as st
from collections import defaultdict

READOUTS = ("both", "vision", "text")
SEEN = {"both": (0, 1, 2), "vision": (0, 1), "text": (0, 2)}
CNAME = ("λ_R", "λ_U_vis", "λ_U_txt")
TIE_TOL = 1e-4


def _pref_list(d):
    lams = d.get("lambdas") or []
    if lams and isinstance(lams[0], (list, tuple)):
        return [tuple(round(float(c), 3) for c in p) for p in lams]
    return [(round(float(l), 3),) for l in lams]


def _curve(d):
    """The curve λ* was actually selected on.

    Skewed labels select on balanced accuracy (plain accuracy on those is
    maximised by mimicking the majority class), so the analysis must read the same
    curve the probe used or it will re-derive a different λ* than the one the run
    committed to.
    """
    if d.get("selection_metric") == "balanced_acc" and d.get("val_bacc_pct"):
        return d["val_bacc_pct"]
    return d.get("val_acc_mean_pct") or d.get("val_acc_pct") or []


def load(results_dir, dataset, match=None):
    runs = defaultdict(dict)
    for d in sorted(glob.glob(f"{results_dir}/{dataset}/approach*/*validation*")):
        # The run directory BASENAME is identical for approach 4 and approach 5
        # (both are ..._filmsimplex_loralinear_base_validation_seedNN), so keying
        # runs by basename alone made ap5 silently overwrite ap4 in runs[base][seed]
        # and only one architecture ever reached the report. Prefix the approach.
        ap = os.path.basename(os.path.dirname(d))
        name = os.path.basename(d)
        if match and match not in name:
            continue
        m = re.search(r"_seed(\d+)", name)
        if not m:
            continue
        base, seed = f"{ap}/" + name[:m.start()] + name[m.end():], m.group(1)
        got = {}
        for r in READOUTS:
            f = os.path.join(d, "probe_validation.json" if r == "both"
                             else f"probe_validation_{r}.json")
            if os.path.exists(f):
                try:
                    j = json.load(open(f))
                except Exception:
                    continue
                if _curve(j) and _pref_list(j):
                    got[r] = j
        if len(got) == len(READOUTS):
            runs[base][seed] = got
    return runs


def _effective(p, r):
    if len(p) < 3:
        return p
    sub = [p[i] for i in SEEN[r]]
    tot = sum(sub)
    return tuple(round(v / tot, 4) if tot > 0 else 0.0 for v in sub)


def _star(j, r):
    pts, acc = _pref_list(j), _curve(j)
    best = max(acc)
    tied = [i for i, v in enumerate(acc) if best - v <= TIE_TOL]
    if len(tied) > 1:
        tied.sort(key=lambda i: (max(_effective(pts[i], r)) - min(_effective(pts[i], r))
                                 if len(pts[i]) > 1 else abs(pts[i][0] - 0.5)), reverse=True)
    return pts[tied[0]], tied[0], acc, len(tied)


def _value(p, r, dims):
    """The scalar this readout's choice is summarised by (λ_R for the simplex)."""
    return _effective(p, r)[0] if dims >= 3 else p[0]


def _bw(stars, readouts, dims):
    means = {r: st.mean([_value(p, r, dims) for p in stars[r]]) for r in readouts}
    sds = {r: st.pstdev([_value(p, r, dims) for p in stars[r]]) for r in readouts}
    B, W = st.pstdev(list(means.values())), st.mean(list(sds.values()))
    return B, W, (B / W if W else float("inf")), means, sds


def _perm_p(stars, readouts, dims, obs, n_perm=2000, seed=0):
    """Permutation p-value for "readouts select different preferences".

    ratio > 1 is NOT evidence on its own. Under the null where readout identity
    carries no information and only seed noise moves the argmax, the between- and
    within-readout spreads estimate the SAME quantity, so the ratio sits at ~1 and
    clears a "> 1" test roughly half the time — a synthetic all-noise control put
    through this statistic scored 1.05.

    The null is exchangeability of the readout->preference assignment within each
    seed, so we shuffle which readout got which selected preference (re-deriving
    the effective coordinates for the readout it is reassigned to) and count how
    often chance reaches the observed ratio.
    """
    rng = random.Random(seed)
    n = len(stars[readouts[0]])
    hits = 0
    for _ in range(n_perm):
        perm = {r: [] for r in readouts}
        for i in range(n):
            shuf = list(readouts)
            rng.shuffle(shuf)
            for r, src in zip(readouts, shuf):
                perm[r].append(stars[src][i])
        if _bw(perm, readouts, dims)[2] >= obs:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def analyse(base, seeds):
    print(f"\n{'='*94}\n=== {base}   ({len(seeds)} seed(s): {', '.join(sorted(seeds))})\n{'='*94}")
    stars = defaultdict(list)
    for s in sorted(seeds):
        got = seeds[s]
        star, idx, ties = {}, {}, {}
        for r in READOUTS:
            star[r], idx[r], _, ties[r] = _star(got[r], r)
            stars[r].append(star[r])
        simplex = len(star["both"]) >= 3
        print(f"\n--- seed {s} ---")
        for r in READOUTS:
            eff = _effective(star[r], r)
            lbl = ("(" + ", ".join(f"{CNAME[i]}={v:.2f}" for i, v in zip(SEEN[r], eff)) + ")"
                   if simplex else f"{star[r][0]:.1f}")
            tie = f"   [{ties[r]} tied]" if ties[r] > 1 else ""
            print(f"    {r:7s} {lbl}{tie}")
        print(f"\n    {'readout':8s} " + " ".join(f"{'pref*_'+r:>13s}" for r in READOUTS) + "   own-vs-worst")
        ok = 0
        for r in READOUTS:
            vals = {q: _curve(got[r])[idx[q]] for q in READOUTS}
            own, worst = vals[r], min(vals.values())
            ok += own >= max(v for q, v in vals.items() if q != r) - 1e-9
            g = f"+{own-worst:.2f}p ({own/worst:.2f}x)" if worst > 0 else "—"
            print(f"    {r:8s} " + " ".join(f"{vals[q]:13.2f}" for q in READOUTS) + f"   {g}")
        print(f"    diagonal dominance: {ok}/{len(READOUTS)}")

    if len(next(iter(stars.values()))) < 2:
        print("\n  (single seed — no variance test)")
        return None

    dims = len(stars["both"][0])
    print(f"\n--- across {len(stars['both'])} seeds ---")
    B, W, ratio, means, sds = _bw(stars, READOUTS, dims)
    if dims >= 3:
        for r in READOUTS:
            print(f"    {r:7s} λ_R = {means[r]:.3f} ± {sds[r]:.3f}")
        # the simplex-specific question: do vision and text pick their OWN unique?
        uv = [_effective(p, "vision")[1] for p in stars["vision"]]
        ut = [_effective(p, "text")[1] for p in stars["text"]]
        gap = abs(st.mean(uv) - st.mean(ut))
        noise = (st.pstdev(uv) + st.pstdev(ut)) / 2
        print(f"\n    vision λ_U_vis = {st.mean(uv):.2f}±{st.pstdev(uv):.3f}   "
              f"text λ_U_txt = {st.mean(ut):.2f}±{st.pstdev(ut):.3f}")
        print(f"    own-unique separation: gap={gap:.3f} noise={noise:.3f} -> "
              f"{(gap/noise if noise else float('inf')):.2f}x  "
              f"{'SEPARATED' if gap > 2 * noise and gap > 0 else 'not separated'}")
    else:
        for r in READOUTS:
            print(f"    {r:7s} λ = {means[r]:.3f} ± {sds[r]:.3f}   per-seed {[p[0] for p in stars[r]]}")
    pval = _perm_p(stars, READOUTS, dims, ratio)
    print(f"\n    BETWEEN-readout sd = {B:.3f}   WITHIN-readout (seed) sd = {W:.3f}")
    print(f"    ratio = {ratio:.2f}   permutation p = {pval:.4f}")
    print(f"    -> {'READOUTS PICK DIFFERENT PREFERENCES (p < 0.05)' if pval < 0.05 else 'NOT DISTINGUISHABLE FROM SEED NOISE'}")
    print(f"    NB: ratio > 1 alone means nothing — an all-noise control scores ~1.0.")
    print(f"    (uniform-random λ over an 11-pt grid has sd ~0.316)")
    return {"base": base, "n_seeds": len(stars["both"]), "between": B, "within": W,
            "ratio": ratio, "perm_p": pval}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--match", default=None, help="substring filter on the run name")
    ap.add_argument("--min_seeds", type=int, default=1)
    ap.add_argument("--save_json", default=None)
    args = ap.parse_args()

    runs = load(args.results_dir, args.dataset, args.match)
    if not runs:
        print("No runs with all three readout probes found.")
        return
    out = []
    for base, seeds in sorted(runs.items()):
        if len(seeds) < args.min_seeds:
            continue
        r = analyse(base, seeds)
        if r:
            out.append(r)
    if out:
        print(f"\n{'='*94}\n  SUMMARY — is the preference choice real or noise?\n{'='*94}")
        print(f"  {'run':52s} {'N':>2s} {'between':>8s} {'within':>7s} {'ratio':>7s} {'perm p':>8s}")
        for r in sorted(out, key=lambda x: x["perm_p"]):
            star = " *" if r["perm_p"] < 0.05 else ""
            print(f"  {r['base'][:52]:52s} {r['n_seeds']:2d} {r['between']:8.3f} "
                  f"{r['within']:7.3f} {r['ratio']:7.2f} {r['perm_p']:8.4f}{star}")
    if args.save_json and out:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        json.dump(out, open(args.save_json, "w"), indent=2)
        print(f"\nsaved -> {args.save_json}")


if __name__ == "__main__":
    main()
