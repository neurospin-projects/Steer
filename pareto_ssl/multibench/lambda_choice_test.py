#!/usr/bin/env python
"""
Is the selected preference REAL, or is argmax fitting noise?

This asks a narrower and more basic question than readout_lambda_analysis.py.
That script compares readouts against each other; this one takes a SINGLE readout
(default: `both`) and asks whether its λ* means anything at all.

The operational definition of "arbitrary": if choosing λ per run gives you nothing
over a single fixed λ chosen once, then the per-run choice is not a choice — it is
the argmax tracking whichever grid point noise happened to favour that seed.

Four reference points, all computed on the same validation curves:

  ORACLE     max of each seed's own curve. Biased upward by construction — it is
             the maximum of N noisy numbers, so it beats everything even when the
             curve is pure noise. Never quote it as a result.
  LOSO       leave-one-seed-out: pick λ on the OTHER seeds, evaluate on the held-out
             one. This is the honest version of "select λ per run".
  FIXED      the single λ with the best mean across all seeds, scored by that mean.
             What you would ship if you never tuned λ per run.
  RANDOM     mean over the whole grid = expected accuracy of picking λ blindly.

Readings:
  ORACLE >> LOSO ≈ RANDOM   -> the choice is ARBITRARY (pure selection bias)
  LOSO  >  RANDOM           -> a genuinely better REGION exists
  LOSO  ≈  FIXED            -> the region is real but per-run tuning buys nothing
  amplitude < seed noise    -> the curve is flat; argmax is meaningless regardless

Reported alongside:
  amplitude   mean over seeds of (max - min) within a curve — the range λ can move
  seed noise  mean over grid points of the sd across seeds at THAT SAME λ
              If amplitude does not clearly exceed this, there is no signal to find.
  p(LOSO>RND) paired permutation test over seeds on the LOSO-minus-RANDOM difference

Usage:
  python pareto_ssl/multibench/lambda_choice_test.py \
      --results_dir pareto_ssl/multibench/results/Output/probe/multibench --dataset mosei
  ... --match filmsimplex --readout vision
"""
import argparse
import glob
import itertools
import json
import os
import random
import re
import statistics as st
from collections import defaultdict

# Expected range (max-min) of G i.i.d. standard normals — the d2 control-chart
# constant. Needed because comparing a curve's amplitude to the per-point sd is
# meaningless on its own: 15 pure-noise points span ~3.47 sd by construction, so a
# naive "amplitude > noise" check calls every flat curve structured.
_D2 = {2:1.128, 3:1.693, 4:2.059, 5:2.326, 6:2.534, 7:2.704, 8:2.847, 9:2.970,
       10:3.078, 11:3.173, 12:3.258, 13:3.336, 14:3.407, 15:3.472, 16:3.532,
       17:3.588, 18:3.640, 19:3.689, 20:3.735, 25:3.931, 30:4.086, 50:4.498}


def _d2(g):
    if g in _D2:
        return _D2[g]
    ks = sorted(_D2)
    if g < ks[0]:
        return _D2[ks[0]]
    if g > ks[-1]:
        return _D2[ks[-1]]
    lo = max(k for k in ks if k <= g); hi = min(k for k in ks if k >= g)
    return _D2[lo] + (_D2[hi] - _D2[lo]) * (g - lo) / (hi - lo)


FILES = {"both": "probe_validation.json",
         "vision": "probe_validation_vision.json",
         "text": "probe_validation_text.json"}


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


def _prefs(d):
    lams = d.get("lambdas") or []
    if lams and isinstance(lams[0], (list, tuple)):
        return [tuple(round(float(c), 3) for c in p) for p in lams]
    return [(round(float(l), 3),) for l in lams]


def _lamstr(p):
    return "(" + ",".join(f"{c:.2f}" for c in p) + ")" if len(p) > 1 else f"{p[0]:.2f}"


def load(results_dir, dataset, readout, match=None, task=None):
    runs = defaultdict(dict)
    for d in sorted(glob.glob(f"{results_dir}/{dataset}/approach*/*validation*")):
        name = os.path.basename(d)
        if match and match not in name:
            continue
        m = re.search(r"_seed(\d+)", name)
        if not m:
            continue
        ap = os.path.basename(os.path.dirname(d))
        base = f"{ap}/" + name[:m.start()] + name[m.end():]
        # mosei_multitask writes one sub-directory per label, each holding the
        # standard filenames, so a task just adds one path component.
        f = (os.path.join(d, f"task_{task}", FILES[readout]) if task
             else os.path.join(d, FILES[readout]))
        if not os.path.exists(f):
            continue
        try:
            j = json.load(open(f))
        except Exception:
            continue
        if _curve(j) and _prefs(j):
            runs[base][m.group(1)] = j
    return runs


def _perm_p(diffs, n_perm=20000, seed=0):
    """Paired sign-flip test: is mean(diffs) > 0 beyond chance?

    Under the null, LOSO selection is no better than a blind pick, so each seed's
    (LOSO - RANDOM) difference is equally likely to have come out negative. Flipping
    signs at random generates that null exactly.
    """
    rng = random.Random(seed)
    obs = st.mean(diffs)
    hits = sum(1 for _ in range(n_perm)
               if st.mean([d if rng.random() < 0.5 else -d for d in diffs]) >= obs)
    return (hits + 1) / (n_perm + 1)


def analyse(base, seeds, readout):
    ss = sorted(seeds)
    curves = [_curve(seeds[s]) for s in ss]
    prefs = _prefs(seeds[ss[0]])
    n, G = len(ss), len(prefs)
    if n < 2 or any(len(c) != G for c in curves):
        print(f"\n=== {base}: need >=2 seeds with a common grid — skipped")
        return None

    print(f"\n{'='*96}\n=== {base}   readout={readout}   ({n} seeds: {', '.join(ss)}, grid={G})\n{'='*96}")

    # per-seed argmax + how flat the curve is around it
    print(f"  {'seed':6s} {'λ*':>18s} {'best':>7s} {'median':>7s} {'min':>7s} {'ampl':>7s}  ties")
    stars = []
    for s, c in zip(ss, curves):
        b = max(c)
        i = c.index(b)
        stars.append(i)
        ties = sum(1 for v in c if b - v <= 1e-4)
        print(f"  {s:6s} {_lamstr(prefs[i]):>18s} {b:7.2f} {st.median(c):7.2f} {min(c):7.2f} "
              f"{b-min(c):7.2f}  {ties if ties > 1 else ''}")

    # amplitude within a curve vs noise at a FIXED λ across seeds
    amplitude = st.mean([max(c) - min(c) for c in curves])
    seed_noise = st.mean([st.pstdev([c[g] for c in curves]) for g in range(G)])

    # four reference points
    oracle = st.mean([max(c) for c in curves])
    randm = st.mean([st.mean(c) for c in curves])
    mean_by_g = [st.mean([c[g] for c in curves]) for g in range(G)]
    g_fixed = max(range(G), key=lambda g: mean_by_g[g])
    fixed = mean_by_g[g_fixed]

    loso, loso_pick = [], []
    for k in range(n):
        others = [curves[j] for j in range(n) if j != k]
        avg = [st.mean([c[g] for c in others]) for g in range(G)]
        gk = max(range(G), key=lambda g: avg[g])
        loso.append(curves[k][gk])
        loso_pick.append(gk)
    loso_m = st.mean(loso)

    diffs = [curves[k][loso_pick[k]] - st.mean(curves[k]) for k in range(n)]
    p = _perm_p(diffs)

    expected = _d2(G) * seed_noise          # amplitude a pure-noise curve would show
    excess = amplitude / expected if expected else float("inf")
    print(f"\n  curve amplitude (max-min, within seed) : {amplitude:6.2f}")
    print(f"  seed noise at a FIXED λ (sd across seeds): {seed_noise:6.2f}")
    print(f"  amplitude expected from noise alone      : {expected:6.2f}"
          f"   (d2({G})={_d2(G):.2f} x noise)")
    flat = excess < 1.5
    print(f"  -> excess = {excess:.2f}x  "
          f"{'CURVE IS FLAT — its range is what pure noise would produce'
             if flat else 'curve genuinely exceeds the noise range'}")

    print(f"\n  {'ORACLE (own argmax, biased)':34s} {oracle:7.2f}")
    print(f"  {'LOSO   (λ from other seeds)':34s} {loso_m:7.2f}   picks "
          f"{[_lamstr(prefs[g]) for g in sorted(set(loso_pick))]}")
    print(f"  {'FIXED  (best single λ, all seeds)':34s} {fixed:7.2f}   at {_lamstr(prefs[g_fixed])}")
    print(f"  {'RANDOM (grid mean)':34s} {randm:7.2f}")
    print(f"\n  ORACLE - LOSO   = {oracle-loso_m:+6.2f}   (selection bias in the oracle)")
    print(f"  LOSO   - RANDOM = {loso_m-randm:+6.2f}   paired permutation p = {p:.4f}")
    print(f"  LOSO   - FIXED  = {loso_m-fixed:+6.2f}   (gain from per-run tuning over one fixed λ)")

    if flat or p >= 0.05:
        verdict = "ARBITRARY — per-run λ selection does not beat a blind pick"
    elif loso_m - fixed <= 0.1:
        verdict = "REAL REGION, but a single fixed λ captures it — per-run tuning adds nothing"
    else:
        verdict = "REAL — per-run λ selection generalises to unseen seeds"
    print(f"\n  VERDICT: {verdict}")

    return {"base": base, "readout": readout, "n_seeds": n, "amplitude": amplitude,
            "seed_noise": seed_noise, "amp_excess": excess, "oracle": oracle, "loso": loso_m,
            "fixed": fixed, "random": randm, "p_loso_gt_random": p, "verdict": verdict}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--readout", default="both", choices=list(FILES))
    ap.add_argument("--match", default=None)
    ap.add_argument("--task", default=None,
                    help="mosei_multitask: probe sub-directory task_<name> to read")
    ap.add_argument("--save_json", default=None)
    args = ap.parse_args()

    runs = load(args.results_dir, args.dataset, args.readout, args.match, args.task)
    if not runs:
        print("No runs found.")
        return
    out = [r for base, seeds in sorted(runs.items())
           if (r := analyse(base, seeds, args.readout))]
    if out:
        print(f"\n{'='*96}\n  SUMMARY — does per-run λ selection beat a blind pick?\n{'='*96}")
        print(f"  {'run':46s} {'N':>2s} {'ampl':>6s} {'noise':>6s} {'ORACLE':>7s} "
              f"{'LOSO':>7s} {'FIXED':>7s} {'RAND':>7s} {'p':>7s}")
        for r in out:
            print(f"  {r['base'][:46]:46s} {r['n_seeds']:2d} {r['amplitude']:6.2f} "
                  f"{r['seed_noise']:6.2f} {r['oracle']:7.2f} {r['loso']:7.2f} "
                  f"{r['fixed']:7.2f} {r['random']:7.2f} {r['p_loso_gt_random']:7.4f}")
        print()
        for r in out:
            print(f"  {r['base'][:46]:46s} {r['verdict']}")
        print()
    if args.save_json and out:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        json.dump(out, open(args.save_json, "w"), indent=2)
        print(f"saved -> {args.save_json}")


if __name__ == "__main__":
    main()
