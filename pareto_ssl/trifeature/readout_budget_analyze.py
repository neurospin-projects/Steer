#!/usr/bin/env python3
"""Aggregate E2 (read-out) and E3 (dimension budget) from readout_budget_probe.py.

SELECTION. For every (arm, seed, task) the preference -- and, for E2, the read-out --
is chosen by VALIDATION accuracy and only the chosen cell is read off test. The test
split therefore never enters a choice, which is what lets the arms be compared at all:
taking each arm's best TEST cell would hand the noisiest arm the largest number.

E2 answers "does the mechanism ablation's null survive when each arm is given its own
best read-out?" -- if a lambda-blind arm only matched Full STEER under `dim`, the null
was a property of one read-out.

E3 answers "is a fixed, information-rich representation plus feature selection
equivalent?" by sweeping the dimension budget. `neither` IS that baseline, matched on
everything but conditioning; FactorCL is the same baseline trained outside this
codebase. The contrast of interest is full - neither as the budget shrinks.

    python3 pareto_ssl/trifeature/readout_budget_analyze.py reprobe_<date>_readout_budget
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

TASKS = ("share", "unique1", "unique2")
# The coordinate each task SHOULD want: Shape lives in R, Deformation in U1,
# Texture in U2 by construction of Trifeature.
HOME = {"share": 0, "unique1": 1, "unique2": 2}
NICE = {"share": "Shape (R)", "unique1": "Deform (U1)", "unique2": "Texture (U2)"}
ORDER = ("neither", "loss_only", "lora_only", "full", "factorcl")
LABEL = {"neither": "Neither", "loss_only": "Loss-only", "lora_only": "LoRA-only",
         "full": "Full STEER", "factorcl": "FactorCL"}


def simplex_grid(side=5):
    """benchmark.simplex_grid, re-implemented so the analyzer needs no torch import."""
    n = side - 1
    return [(i / n, j / n, (n - i - j) / n)
            for i in range(n + 1) for j in range(n + 1 - i)]


def load(out_dir):
    runs = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "*_s4?.json"))):
        d = json.load(open(f))
        runs.setdefault(d["arm"], {})[int(d["seed"])] = d
    return runs


def pick(d, task, spec, kk):
    """Test accuracy at the preference chosen on validation, for one read-out."""
    cell = d["acc"][task][spec][kk]
    j = int(np.argmax(cell["val"]))
    return cell["test"][j], cell["val"][j], j


def best_spec(d, task, kk):
    """Read-out AND preference chosen together on validation."""
    sp = max(d["acc"][task], key=lambda s: max(d["acc"][task][s][kk]["val"]))
    t, v, j = pick(d, task, sp, kk)
    return sp, t, v, j


def agg(vals):
    a = np.asarray(vals, float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--kshot", type=int, default=1,
                    help="1 = the reported Trifeature protocol")
    args = ap.parse_args()
    kk = f"k{args.kshot}"

    runs = load(args.out_dir)
    if not runs:
        sys.exit(f"no results in {args.out_dir}")
    arms = [a for a in ORDER if a in runs]
    d0 = runs[arms[0]][sorted(runs[arms[0]])[0]]
    specs = [f"{r}@{b}" if b else r for r, b in d0["specs"]]
    budgets = [b for r, b in d0["specs"] if r == "dim"]
    print(f"{args.out_dir}   metric: test accuracy at the val-selected preference, "
          f"{kk}\nseeds per arm: "
          + ", ".join(f"{LABEL[a]} {len(runs[a])}" for a in arms))

    # ------------------------------------------------------------------ E2
    print(f"\n{'='*84}\nE2  each arm with its OWN best read-out (chosen on val)\n{'='*84}")
    print(f"  {'arm':<12}" + "".join(f"{NICE[t]:>16}" for t in TASKS)
          + f"{'mean':>14}   read-outs chosen")
    e2 = {}
    for a in arms:
        seeds = sorted(runs[a])
        per_task, chosen = {}, {}
        for t in TASKS:
            vals, sps = [], []
            for s in seeds:
                sp, te, _, _ = best_spec(runs[a][s], t, kk)
                vals.append(te); sps.append(sp)
            per_task[t] = vals
            chosen[t] = max(set(sps), key=sps.count)
        means = [np.mean([per_task[t][i] for t in TASKS]) for i in range(len(seeds))]
        e2[a] = {"per_task": per_task, "mean": means, "chosen": chosen}
        row = "".join(f"{agg(per_task[t])[0]:>9.4f}±{agg(per_task[t])[1]:<6.4f}"
                      for t in TASKS)
        print(f"  {LABEL[a]:<12}{row}{agg(means)[0]:>8.4f}±{agg(means)[1]:<6.4f}  "
              + ", ".join(f"{t[:3]}:{chosen[t]}" for t in TASKS))

    print(f"\n  per read-out, task-mean test accuracy (preference chosen on val)")
    print(f"  {'arm':<12}" + "".join(f"{s:>13}" for s in specs))
    for a in arms:
        seeds = sorted(runs[a])
        cells = []
        for sp in specs:
            v = [np.mean([pick(runs[a][s], t, sp, kk)[0] for t in TASKS]) for s in seeds]
            cells.append(f"{np.mean(v):>13.4f}")
        print(f"  {LABEL[a]:<12}" + "".join(cells))

    # ------------------------------------------- which preference gets chosen
    prefs = simplex_grid(5)
    print(f"\n  preference chosen on val (modal over seeds), read-out `amp`")
    print(f"  {'arm':<12}" + "".join(f"{NICE[t]:>26}" for t in TASKS)
          + "   vertex recovery")
    for a in arms:
        seeds = sorted(runs[a])
        row, hits, tot = "", 0, 0
        for t in TASKS:
            js = [pick(runs[a][s], t, "amp", kk)[2] for s in seeds]
            jm = max(set(js), key=js.count)
            lam = prefs[jm]
            # "recovered" = the chosen preference puts ALL its mass on the block
            # that holds this factor. A vertex is the only such point.
            hits += sum(1 for j in js if prefs[j][HOME[t]] == 1.0)
            tot += len(js)
            row += f"{'(' + ', '.join(f'{v:.2f}' for v in lam) + f') x{js.count(jm)}/{len(js)}':>26}"
        print(f"  {LABEL[a]:<12}{row}{hits:>12}/{tot}")
    print("  A vertex read-out makes `amp`, `dim_rand` and `dim@256` the SAME vector")
    print("  (all mass on one block), which is why those columns tie above.")

    # ------------------------------------------------------------------ E3
    print(f"\n{'='*84}\nE3  dimension budget sweep, `dim` read-out "
          f"(task-mean test acc)\n{'='*84}")
    print(f"  {'arm':<12}" + "".join(f"{'B='+str(b):>12}" for b in budgets))
    e3 = {}
    for a in arms:
        seeds = sorted(runs[a])
        e3[a] = {}
        row = []
        for b in budgets:
            sp = f"dim@{b}"
            v = [np.mean([pick(runs[a][s], t, sp, kk)[0] for t in TASKS]) for s in seeds]
            e3[a][b] = v
            row.append(f"{np.mean(v):>7.4f}±{np.std(v, ddof=1):<4.3f}" if len(v) > 1
                       else f"{np.mean(v):>12.4f}")
        print(f"  {LABEL[a]:<12}" + "".join(row))

    for base in ("neither", "factorcl"):
        if "full" not in e3 or base not in e3:
            continue
        seeds = sorted(set(runs["full"]) & set(runs[base]))
        if not seeds:
            continue
        paired = (base == "neither")   # same seeds mean the same init only within family
        print(f"\n  Full STEER - {LABEL[base]}"
              + ("  (paired by seed)" if paired else "  (unpaired: different family)"))
        print(f"    {'budget':<10}{'diff':>10}{'sd':>9}{'seeds >0':>11}")
        for b in budgets:
            x = np.array(e3["full"][b], float)
            y = np.array(e3[base][b], float)
            if paired:
                dd = x - y
                print(f"    B={b:<8}{dd.mean():>+10.4f}{dd.std(ddof=1):>9.4f}"
                      f"{int((dd > 0).sum()):>8}/{len(dd)}")
            else:
                print(f"    B={b:<8}{x.mean()-y.mean():>+10.4f}"
                      f"{np.hypot(x.std(ddof=1), y.std(ddof=1)):>9.4f}{'-':>11}")

    print("\n  Reading E3: the capacity hypothesis predicts full - neither GROWS as B")
    print("  shrinks and is ~0 at B=256. A flat row at every budget means preference")
    print("  conditioning earns nothing at any capacity on this benchmark.")

    dst = os.path.join(args.out_dir, f"summary_{kk}.json")
    json.dump({"kshot": args.kshot, "specs": specs, "budgets": budgets,
               "e2": {a: {"per_task": e2[a]["per_task"], "mean": e2[a]["mean"],
                          "chosen": e2[a]["chosen"]} for a in e2},
               "e3": {a: {str(b): e3[a][b] for b in e3[a]} for a in e3}},
              open(dst, "w"), indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
