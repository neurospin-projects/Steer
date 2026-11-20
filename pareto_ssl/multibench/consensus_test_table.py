#!/usr/bin/env python
"""Consensus-lambda test table for the MOSEI multi-task benchmark.

WHY
---
The multi-task probe selected lambda per (task, TRAINING SEED) by argmax on the
selection split: 25 independent 1-of-15 choices, each scored on the data that made
it. The single-label MOSEI protocol does something different and honest -- pick ONE
lambda per task by consensus across seeds, then report it on held-out test. This
script applies that same protocol to the multi-task dump.

  consensus rule (identical to consensus_lambda.py)
    eps       = mean over lambda of the seed-to-seed sd of selection AUC
    accept(l) = #seeds whose regret  max_l' auc[l'] - auc[l]  is <= eps
    pick      = max acceptance, ties broken by worst rank then mean rank

The dump must come from  task_lambda_probe.py --eval_test --test_all_lam , which
stores the test AUC of EVERY grid preference. Without that curve only the selection
split can be reported, and the script says so instead of guessing.

The per-seed argmax number is kept as an explicitly labelled ORACLE column: it is
an upper bound, not a result, and printing the two side by side is what makes the
selection gap visible rather than hidden.

USAGE
  python pareto_ssl/multibench/consensus_test_table.py DUMP.json
  python pareto_ssl/multibench/consensus_test_table.py DUMP.json --baselines a.json b.json
"""
import argparse
import json
import os
import statistics as st
import sys
from collections import defaultdict

import numpy as np

KNOWN_BASELINES = ("factorcl", "comm", "gmc", "clip", "simclr")


def consensus(seed_curves, lams, seeds):
    """seed_curves[seed][lam] -> selection-split AUC. Returns (lam, eps, accept, ...)."""
    eps = float(np.mean([st.pstdev([seed_curves[s][l] for s in seeds]) for l in lams]))
    accept = {l: sum(max(seed_curves[s].values()) - seed_curves[s][l] <= eps
                     for s in seeds) for l in lams}
    rank = {s: {l: i + 1 for i, l in enumerate(
        sorted(lams, key=lambda l: -seed_curves[s][l]))} for s in seeds}
    mean_rank = {l: float(np.mean([rank[s][l] for s in seeds])) for l in lams}
    worst = {l: max(rank[s][l] for s in seeds) for l in lams}
    top = max(accept.values())
    tied = [l for l in lams if accept[l] == top]
    pick = min(tied, key=lambda l: (worst[l], mean_rank[l]))
    return pick, eps, accept[pick], mean_rank[pick], worst[pick]


def load_curves(path):
    """-> sel[task][seed][lam], tst[task][seed][lam] (tst empty if no auc_test)."""
    d = json.load(open(path))
    sel, tst = defaultdict(dict), defaultdict(dict)
    for k, v in d.get("curves", {}).items():
        seed, task = k.split("/")
        grid = [tuple(g) if isinstance(g, (list, tuple)) else (float(g),)
                for g in v["grid"]]
        sel[task][seed] = dict(zip(grid, v["auc"]))
        if "auc_test" in v:
            tst[task][seed] = dict(zip(grid, v["auc_test"]))
    return d, sel, tst


def baseline_name(path, cfg):
    runs = (cfg.get("runs") or "").lower()
    for m in KNOWN_BASELINES:
        if m in runs:
            return m
    stem = os.path.basename(path).rsplit(".", 1)[0].lower()
    for m in KNOWN_BASELINES:
        if m in stem:
            return m
    return stem


def load_baseline(path):
    d = json.load(open(path))
    per = defaultdict(list)
    for r in d.get("records", []):
        if r.get("auc") == r.get("auc"):            # drop NaN
            per[r["task"]].append(r["auc"])
    return baseline_name(path, d.get("config", {})), per


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", help="task_lambda_probe dump for the lambda-method")
    ap.add_argument("--baselines", nargs="*", default=[],
                    help="task_lambda_probe --baseline dumps to compare against")
    ap.add_argument("--name", default="PRISM", help="row label for the lambda-method")
    args = ap.parse_args()

    d, sel, tst = load_curves(args.dump)
    if not sel:
        sys.exit("no curves in dump -- was it written by task_lambda_probe.py?")
    has_test = bool(tst)

    # ── per-task consensus ────────────────────────────────────────────────────
    picks, cons_auc, oracle_auc = {}, {}, {}
    print(f"\n{'='*96}\n  CONSENSUS LAMBDA PER TASK   "
          f"(selection split: {d.get('config', {}).get('split', '?')})\n{'='*96}")
    head = f"{'task':10s} {'consensus lam':>18s} {'eps':>5s} {'accept':>7s} {'wrstRk':>6s}"
    head += f"  {'valid@cons':>10s}  {'valid@oracle':>12s}"
    print(head + "\n" + "-" * len(head))
    for task in sorted(sel):
        seeds = sorted(sel[task])
        lams = sorted(sel[task][seeds[0]])
        pick, eps, acc, mr, wr = consensus(sel[task], lams, seeds)
        picks[task] = (pick, eps, acc, len(seeds), wr)
        vc = float(np.mean([sel[task][s][pick] for s in seeds]))
        vo = float(np.mean([max(sel[task][s].values()) for s in seeds]))
        ls = "(" + ",".join(f"{c:.2f}" for c in pick) + ")"
        print(f"{task:10s} {ls:>18s} {eps:5.2f} {acc:4d}/{len(seeds):<2d} {wr:6d}"
              f"  {vc:10.2f}  {vo:12.2f}")
        if has_test:
            cons_auc[task] = [tst[task][s][pick] for s in seeds]
            oracle_auc[task] = [tst[task][s][max(sel[task][s], key=sel[task][s].get)]
                                for s in seeds]

    if not has_test:
        print("\n[note] this dump has no auc_test curve. Re-run the probe with "
              "--eval_test --test_all_lam to get held-out numbers.")
        return

    # ── comparison table ──────────────────────────────────────────────────────
    bl = dict(load_baseline(p) for p in args.baselines)
    tasks = sorted(sel)
    metric = (d.get("config", {}).get("metric") or "auc").upper()
    print(f"\n{'='*96}\n  TEST {metric}   (lambda fixed per task by consensus on valid, "
          f"probe fit on valid, scored on test)\n{'='*96}")
    hdr = f"{'method':22s}" + "".join(f"{t:>15s}" for t in tasks)
    print(hdr + "\n" + "-" * len(hdr))

    def row(label, per_task):
        line = f"{label:22s}"
        for t in tasks:
            v = per_task.get(t)
            line += (f"{np.mean(v):9.2f}±{np.std(v):4.2f}" if v else f"{'--':>15s}")
        print(line)

    for m, per in sorted(bl.items()):
        row(m, per)
    row(f"{args.name} (consensus)", cons_auc)
    row(f"{args.name} (oracle UB)", oracle_auc)

    # ── margin vs the best baseline ───────────────────────────────────────────
    if bl:
        print(f"\n{'delta vs best baseline':22s}", end="")
        for t in tasks:
            best = max((np.mean(p[t]) for p in bl.values() if p.get(t)), default=None)
            if best is None:
                print(f"{'--':>15s}", end="")
            else:
                print(f"{np.mean(cons_auc[t]) - best:+15.2f}", end="")
        print()
    # selection inflation: how much the per-seed oracle buys over the fixed lambda
    print(f"\n{'oracle - consensus':22s}", end="")
    for t in tasks:
        print(f"{np.mean(oracle_auc[t]) - np.mean(cons_auc[t]):+15.2f}", end="")
    print("\n")


if __name__ == "__main__":
    main()
