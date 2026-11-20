#!/usr/bin/env python
"""
mosei_multitask analogue of trifeature's task_lambda_analysis.py.

The question, which is the paper's headline claim: on ONE encoder trained once,
does each of the five labels select a DIFFERENT preference, reproducibly across
seeds — or is the choice seed noise?

Why this dataset and not `mosei`: on single-label MOSEI the only "tasks" available
were readouts (both/vision/text), which are three views of the same label, and the
equivalent test gave ratio 0.33 — seed noise dominated. Here sentiment/happy/sad/
anger/disgust are genuinely different labels over the same inputs, which is the
condition under which trifeature reaches ratio 15.3. This script is what decides
whether that carries over from synthetic shapes to real data.

Reports, per run:
  1. per-seed selected preference for each task (+ tie flag)
  2. cross-task matrix — accuracy of task t at task s's selected preference
  3. BETWEEN- vs WITHIN-task variance; ratio >> 1 = the choice is real
  4. for the simplex, the pairwise separation of tasks in preference space

A NOTE ON ACCURACY LEVELS. The five labels have very different positive rates
(sentiment ~50%, disgust ~13%), so raw accuracies are NOT comparable across tasks
and a low-prevalence task can look strong by predicting the majority class. That
does not affect anything claimed here: every comparison is made WITHIN a task's own
curve (which λ does this task prefer), never between tasks' accuracy levels. The
matrix rows are self-normalised for the same reason — read down a column, not
across a row, only via the printed gap.

Usage:
  python pareto_ssl/multibench/mt_task_lambda_analysis.py \
      --results_dir pareto_ssl/multibench/results/Output/probe/multibench
  # restrict to one architecture
  ... --match simplex
"""
import argparse
import glob
import json
import os
import re
import random
import statistics as st
from collections import defaultdict

try:
    from pareto_ssl.multibench.mosei_multitask import USABLE_TASKS as TASKS
except Exception:                                    # standalone / no PYTHONPATH
    TASKS = ["sentiment", "happy", "sad", "anger", "disgust"]
TASKS = tuple(TASKS)

TIE_TOL = 1e-4
DATASET = "mosei_multitask"


def _pref_list(d):
    lams = d.get("lambdas") or d.get("preferences") or []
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


def load(results_dir, match=None, dataset=DATASET):
    """-> runs[run_name][seed] = {task: probe_json}

    Layout written by probe.py: <run>/task_<name>/probe_validation.json
    """
    runs = defaultdict(dict)
    for d in sorted(glob.glob(f"{results_dir}/{dataset}/approach*/*")):
        # The run directory BASENAME is identical for approach 4 and approach 5
        # (both are ..._filmsimplex_loralinear_base_validation_seedNN), so keying
        # runs by basename alone made ap5 silently overwrite ap4 in runs[base][seed]
        # and only one architecture ever reached the report. Prefix the approach.
        ap = os.path.basename(os.path.dirname(d))
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        if match and match not in name:
            continue
        m = re.search(r"_seed(\d+)", name)
        base, seed = ((f"{ap}/" + name[:m.start()] + name[m.end():], m.group(1))
                      if m else (f"{ap}/{name}", "42"))
        got = {}
        for t in TASKS:
            f = os.path.join(d, f"task_{t}", "probe_validation.json")
            if not os.path.exists(f):
                continue
            try:
                j = json.load(open(f))
            except Exception:
                continue
            if _curve(j) and _pref_list(j):
                got[t] = j
        if len(got) >= 2:
            runs[base][seed] = got
    return runs


def _star(j):
    """Selected preference: argmax over the grid, ties broken toward the extreme.

    A flat curve makes argmax arbitrary; reporting the tie count keeps that
    visible instead of dressing up noise as a decision.
    """
    pts, acc = _pref_list(j), _curve(j)
    best = max(acc)
    tied = [i for i, v in enumerate(acc) if best - v <= TIE_TOL]
    if len(tied) > 1:
        tied.sort(key=lambda i: (max(pts[i]) - min(pts[i]) if len(pts[i]) > 1
                                 else abs(pts[i][0] - 0.5)), reverse=True)
    return pts[tied[0]], tied[0], acc, len(tied)


def _ratio(stars, tasks, dims):
    means = {t: [st.mean([p[j] for p in stars[t]]) for j in range(dims)] for t in tasks}
    sds = {t: [st.pstdev([p[j] for p in stars[t]]) for j in range(dims)] for t in tasks}
    B = st.mean([st.pstdev([means[t][j] for t in tasks]) for j in range(dims)])
    W = st.mean([st.mean(sds[t]) for t in tasks])
    return B, W, (B / W if W else float("inf")), means, sds


def _perm_p(stars, tasks, dims, obs, n_perm=2000, seed=0):
    """Permutation p-value for "tasks pick different preferences".

    WHY THIS IS NEEDED: ratio > 1 is NOT evidence. Under the null where every task
    behaves identically and only seed noise moves the argmax, the between-task and
    within-task spreads both estimate that same noise, so the ratio sits at ~1 and
    clears a "> 1" threshold about half the time. A synthetic all-noise control run
    through this script scored 1.05 and would have been reported as a real effect.

    The null here is exchangeability of the task->preference assignment WITHIN each
    seed: if the task identity carries no information, relabelling the tasks inside
    a seed should be just as likely as what we observed. So we shuffle task labels
    independently per seed, recompute the ratio, and ask how often chance beats the
    observed value.
    """
    rng = random.Random(seed)
    n = len(stars[tasks[0]])
    hits = 0
    for _ in range(n_perm):
        perm = {t: [] for t in tasks}
        for i in range(n):
            shuf = tasks[:]
            rng.shuffle(shuf)
            for t, src in zip(tasks, shuf):
                perm[t].append(stars[src][i])
        if _ratio(perm, tasks, dims)[2] >= obs:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def analyse(base, seeds):
    tasks = [t for t in TASKS if all(t in seeds[s] for s in seeds)]
    if len(tasks) < 2:
        return None
    print(f"\n{'='*100}\n=== {base}   ({len(seeds)} seed(s): {', '.join(sorted(seeds))})"
          f"   tasks: {', '.join(tasks)}\n{'='*100}")

    stars = defaultdict(list)
    for s in sorted(seeds):
        got = seeds[s]
        star, idx, ties = {}, {}, {}
        for t in tasks:
            star[t], idx[t], _, ties[t] = _star(got[t])
            stars[t].append(star[t])
        simplex = len(star[tasks[0]]) >= 2

        print(f"\n--- seed {s} ---")
        for t in tasks:
            lbl = ("(" + ", ".join(f"{v:.2f}" for v in star[t]) + ")" if simplex
                   else f"{star[t][0]:.2f}")
            tie = f"   [{ties[t]} tied — curve is flat here]" if ties[t] > 1 else ""
            print(f"    {t:10s} pref* = {lbl}{tie}")

        # cross-task matrix: row = task being scored, col = preference borrowed
        print(f"\n    {'scored':10s} " + " ".join(f"{'@'+q[:8]:>11s}" for q in tasks)
              + "    own-vs-worst")
        ok = 0
        for t in tasks:
            vals = {q: _curve(got[t])[idx[q]] for q in tasks}
            own, worst = vals[t], min(vals.values())
            ok += own >= max(v for q, v in vals.items() if q != t) - 1e-9
            g = f"+{own-worst:.2f}p" if worst > 0 else "—"
            print(f"    {t:10s} " + " ".join(f"{vals[q]:11.2f}" for q in tasks) + f"    {g}")
        print(f"    diagonal dominance: {ok}/{len(tasks)}"
              f"   (each task best at its OWN preference)")

    if len(stars[tasks[0]]) < 2:
        print("\n  (single seed — no variance test; run more seeds before believing any of this)")
        return None

    dims = len(stars[tasks[0]][0])
    n = len(stars[tasks[0]])
    print(f"\n--- across {n} seeds ---")
    means = {t: [st.mean([p[j] for p in stars[t]]) for j in range(dims)] for t in tasks}
    sds = {t: [st.pstdev([p[j] for p in stars[t]]) for j in range(dims)] for t in tasks}
    for t in tasks:
        mv = ", ".join(f"{means[t][j]:.2f}±{sds[t][j]:.2f}" for j in range(dims))
        print(f"    {t:10s} ({mv})   per-seed {[tuple(round(c,2) for c in p) for p in stars[t]]}")

    B, W, ratio, _, _ = _ratio(stars, tasks, dims)
    pval = _perm_p(stars, tasks, dims, ratio)
    print(f"\n    BETWEEN-task sd = {B:.3f}   WITHIN-task (seed) sd = {W:.3f}")
    print(f"    ratio = {ratio:.2f}   permutation p = {pval:.4f}  ({len(tasks)}! "
          f"relabelings per seed, 2000 draws)")
    verdict = ("TASKS PICK DIFFERENT PREFERENCES (p < 0.05)" if pval < 0.05 else
               "NOT DISTINGUISHABLE FROM SEED NOISE")
    print(f"    -> {verdict}")
    print(f"    NB: ratio > 1 alone means nothing — an all-noise control scores ~1.0.")
    print(f"    (trifeature reference: 15.27 | single-label MOSEI readouts: 0.33)")

    if dims >= 2:
        print(f"\n    pairwise task separation in preference space:")
        for i, a in enumerate(tasks):
            for b in tasks[i+1:]:
                gap = max(abs(means[a][j] - means[b][j]) for j in range(dims))
                noise = (st.mean(sds[a]) + st.mean(sds[b])) / 2
                sep = gap / noise if noise else float("inf")
                print(f"      {a:10s} vs {b:10s} gap={gap:.3f} noise={noise:.3f} -> "
                      f"{sep:6.2f}x  {'SEPARATED' if gap > 2 * noise and gap > 0 else 'not separated'}")

    return {"base": base, "n_seeds": n, "n_tasks": len(tasks),
            "between": B, "within": W, "ratio": ratio, "perm_p": pval}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--match", default=None, help="substring filter on the run name")
    ap.add_argument("--min_seeds", type=int, default=1)
    ap.add_argument("--save_json", default=None)
    args = ap.parse_args()

    runs = load(args.results_dir, args.match, args.dataset)
    if not runs:
        print(f"No runs found under {args.results_dir}/{args.dataset}/approach*/ with\n"
              f"per-task probes (task_<name>/probe_validation.json).\n"
              f"Probe first:  python pareto_ssl/multibench/probe.py --dataset {args.dataset} ...")
        return

    out = []
    for base, seeds in sorted(runs.items()):
        if len(seeds) < args.min_seeds:
            continue
        r = analyse(base, seeds)
        if r:
            out.append(r)

    if out:
        print(f"\n{'='*100}\n  SUMMARY — is the per-task preference real, or seed noise?\n{'='*100}")
        print(f"  {'run':52s} {'seeds':>5s} {'tasks':>5s} {'between':>8s} {'within':>7s} "
              f"{'ratio':>7s} {'perm p':>8s}")
        for r in sorted(out, key=lambda x: x["perm_p"]):
            star = " *" if r["perm_p"] < 0.05 else ""
            print(f"  {r['base'][:52]:52s} {r['n_seeds']:5d} {r['n_tasks']:5d} "
                  f"{r['between']:8.3f} {r['within']:7.3f} {r['ratio']:7.2f} "
                  f"{r['perm_p']:8.4f}{star}")
        print()

    if args.save_json and out:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        json.dump(out, open(args.save_json, "w"), indent=2)
        print(f"saved -> {args.save_json}")


if __name__ == "__main__":
    main()
