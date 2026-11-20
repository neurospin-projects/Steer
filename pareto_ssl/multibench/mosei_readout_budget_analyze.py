#!/usr/bin/env python3
"""Aggregate MOSEI E2 (read-out) and E3 (dimension budget) from mosei_readout_budget.py.

SELECTION. For every (arm, seed, task) the preference -- and, for E2, the read-out --
is chosen on VALID and only the chosen cell is read off TEST. The probe was fitted on
TRAIN, so the three roles are disjoint and test never enters a choice. Giving each arm
its best TEST cell instead would hand the noisiest arm the biggest number.

METRIC. MOSEI's emotion labels are skewed, so plain accuracy is not comparable across
tasks: `balanced_acc` (chance = 50 at any prevalence) is the default and `auc` is what
the paper's per-task preference table reports. Selection and reporting always use the
SAME metric -- selecting on one and reporting another is how a null turns into a
result.

    python3 pareto_ssl/multibench/mosei_readout_budget_analyze.py reprobe_<date>_mosei_readout_budget
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ORDER = ("neither", "loss_only", "lora_only", "full")
LABEL = {"neither": "Neither", "loss_only": "Loss-only", "lora_only": "LoRA-only",
         "full": "Full STEER"}


def load(out_dir):
    runs = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "*_s4?.json"))):
        d = json.load(open(f))
        runs.setdefault(d["arm"], {})[int(d["seed"])] = d
    return runs


def pick(d, task, spec, m):
    """Test metric at the preference chosen on valid, for one read-out."""
    cell = d["acc"][task][spec]
    val = [c[m] for c in cell["val"]]
    j = int(np.argmax(val))
    return cell["test"][j][m], val[j], j


def best_spec(d, task, m):
    """Read-out AND preference chosen together on valid."""
    sp = max(d["acc"][task], key=lambda s: max(c[m] for c in d["acc"][task][s]["val"]))
    t, v, j = pick(d, task, sp, m)
    return sp, t, v, j


def agg(v):
    a = np.asarray(v, float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--metric", default="balanced_acc",
                    choices=["balanced_acc", "auc", "acc"])
    args = ap.parse_args()
    m = args.metric

    runs = load(args.out_dir)
    if not runs:
        sys.exit(f"no results in {args.out_dir}")
    arms = [a for a in ORDER if a in runs]
    d0 = runs[arms[0]][sorted(runs[arms[0]])[0]]
    specs = [f"{r}@{b}" if b else r for r, b in d0["specs"]]
    budgets = [b for r, b in d0["specs"] if r == "dim"]
    tasks = d0["tasks"]
    prefs = d0["preferences"]

    print(f"{args.out_dir}   metric: TEST {m} at the valid-selected cell")
    print("seeds per arm: " + ", ".join(f"{LABEL[a]} {len(runs[a])}" for a in arms))
    drift = {a: [runs[a][s]["block_drift"] for s in sorted(runs[a])] for a in arms}
    print("block_drift (lambda-blind arms MUST be exactly 0):")
    for a in arms:
        print(f"  {LABEL[a]:<12}{min(drift[a]):.3e} .. {max(drift[a]):.3e}")

    # ------------------------------------------------------------------ E2
    print(f"\n{'='*96}\nE2  each arm with its OWN best read-out (chosen on valid)\n{'='*96}")
    print(f"  {'arm':<12}" + "".join(f"{t[:9]:>13}" for t in tasks) + f"{'mean':>15}")
    e2 = {}
    for a in arms:
        seeds = sorted(runs[a])
        per_task, chosen = {}, {}
        for t in tasks:
            vals, sps = [], []
            for s in seeds:
                sp, te, _, _ = best_spec(runs[a][s], t, m)
                vals.append(te); sps.append(sp)
            per_task[t] = vals
            chosen[t] = max(set(sps), key=sps.count)
        means = [float(np.mean([per_task[t][i] for t in tasks])) for i in range(len(seeds))]
        e2[a] = {"per_task": per_task, "mean": means, "chosen": chosen}
        print(f"  {LABEL[a]:<12}"
              + "".join(f"{agg(per_task[t])[0]:>8.2f}±{agg(per_task[t])[1]:<4.2f}"
                        for t in tasks)
              + f"{agg(means)[0]:>9.2f}±{agg(means)[1]:<5.2f}")
    print("  read-outs chosen: "
          + "; ".join(f"{LABEL[a]} [" + ", ".join(f"{t[:3]}:{e2[a]['chosen'][t]}"
                                                  for t in tasks) + "]" for a in arms))

    print(f"\n  per read-out, task-mean TEST {m} (preference chosen on valid)")
    print(f"  {'arm':<12}" + "".join(f"{s:>12}" for s in specs))
    for a in arms:
        seeds = sorted(runs[a])
        row = []
        for sp in specs:
            v = [np.mean([pick(runs[a][s], t, sp, m)[0] for t in tasks]) for s in seeds]
            row.append(f"{np.mean(v):>12.2f}")
        print(f"  {LABEL[a]:<12}" + "".join(row))

    # paired Full - Neither at each arm's own best read-out, per task
    if "full" in e2 and "neither" in e2:
        seeds = sorted(set(runs["full"]) & set(runs["neither"]))
        print(f"\n  Full STEER - Neither at each arm's own best read-out (paired by seed)")
        print(f"    {'task':<12}{'diff':>9}{'sd':>8}{'seeds >0':>11}")
        for t in list(tasks) + ["MEAN"]:
            x = np.array(e2["full"]["per_task"][t] if t != "MEAN" else e2["full"]["mean"])
            y = np.array(e2["neither"]["per_task"][t] if t != "MEAN" else e2["neither"]["mean"])
            dd = x - y
            print(f"    {t:<12}{dd.mean():>+9.2f}{dd.std(ddof=1):>8.2f}"
                  f"{int((dd > 0).sum()):>8}/{len(dd)}")

    # ------------------------------------- the paper's CONSENSUS lambda rule
    # The per-seed argmax above is deliberately NOT what the paper reports: on a
    # 1869-row valid split one sample is 0.05 points, and probe.py documents the
    # argmax losing to a preference that ranks 1st or 2nd in every seed. The paper
    # fixes ONE preference per task -- the consensus -- and evaluates every seed
    # there. Reproduced here as "the lambda with the best MEAN valid metric across
    # seeds", so the arm comparison is tested under the paper's own rule and not
    # only under the noisier one.
    print(f"\n{'='*96}\nE2b  consensus lambda (one preference per task, best MEAN "
          f"valid across seeds)\n{'='*96}")
    print(f"  {'arm':<12}" + "".join(f"{t[:9]:>13}" for t in tasks) + f"{'mean':>15}")
    e2b = {}
    for a in arms:
        seeds = sorted(runs[a])
        per_task, cons = {}, {}
        for t in tasks:
            # read-out fixed to the one the paper reports on MOSEI
            sp = "dim@64"
            nL = len(runs[a][seeds[0]]["acc"][t][sp]["val"])
            mv = [np.mean([runs[a][s]["acc"][t][sp]["val"][j][m] for s in seeds])
                  for j in range(nL)]
            j = int(np.argmax(mv))
            cons[t] = j
            per_task[t] = [runs[a][s]["acc"][t][sp]["test"][j][m] for s in seeds]
        means = [float(np.mean([per_task[t][i] for t in tasks])) for i in range(len(seeds))]
        e2b[a] = {"per_task": per_task, "mean": means,
                  "consensus": {t: prefs[cons[t]] for t in tasks}}
        print(f"  {LABEL[a]:<12}"
              + "".join(f"{agg(per_task[t])[0]:>8.2f}±{agg(per_task[t])[1]:<4.2f}"
                        for t in tasks)
              + f"{agg(means)[0]:>9.2f}±{agg(means)[1]:<5.2f}")
    for a in arms:
        print(f"    {LABEL[a]:<12}consensus lam: "
              + "  ".join(t[:3] + "=(" + ",".join(f"{v:.2f}" for v in e2b[a]["consensus"][t])
                          + ")" for t in tasks))
    if "full" in e2b and "neither" in e2b:
        print(f"\n  Full STEER - Neither under the consensus rule (paired by seed)")
        print(f"    {'task':<12}{'diff':>9}{'sd':>8}{'seeds >0':>11}")
        for t in list(tasks) + ["MEAN"]:
            x = np.array(e2b["full"]["per_task"][t] if t != "MEAN" else e2b["full"]["mean"])
            y = np.array(e2b["neither"]["per_task"][t] if t != "MEAN" else e2b["neither"]["mean"])
            dd = x - y
            print(f"    {t:<12}{dd.mean():>+9.2f}{dd.std(ddof=1):>8.2f}"
                  f"{int((dd > 0).sum()):>8}/{len(dd)}")

    # ----------------------------------------------- which preference wins
    print(f"\n  preference chosen on valid (modal over seeds), read-out `amp`")
    print(f"  {'arm':<12}" + "".join(f"{t[:9]:>22}" for t in tasks))
    for a in arms:
        seeds = sorted(runs[a])
        row = ""
        for t in tasks:
            js = [pick(runs[a][s], t, "amp", m)[2] for s in seeds]
            jm = max(set(js), key=js.count)
            lam = prefs[jm]
            row += f"{'(' + ','.join(f'{v:.2f}' for v in lam) + f') x{js.count(jm)}':>22}"
        print(f"  {LABEL[a]:<12}{row}")
    print("  At a VERTEX, `amp`, `dim_rand` and `dim` at native width are the SAME")
    print("  vector (all mass on one block), so those columns must tie there.")

    # ------------------------------------------------------------------ E3
    print(f"\n{'='*96}\nE3  dimension budget sweep, `dim` read-out "
          f"(task-mean TEST {m})\n{'='*96}")
    print(f"  {'arm':<12}" + "".join(f"{'B='+str(b):>14}" for b in budgets))
    e3 = {}
    for a in arms:
        seeds = sorted(runs[a])
        e3[a], row = {}, []
        for b in budgets:
            sp = f"dim@{b}"
            v = [float(np.mean([pick(runs[a][s], t, sp, m)[0] for t in tasks]))
                 for s in seeds]
            e3[a][b] = v
            row.append(f"{np.mean(v):>8.2f}±{np.std(v, ddof=1):<5.2f}" if len(v) > 1
                       else f"{np.mean(v):>14.2f}")
        print(f"  {LABEL[a]:<12}" + "".join(row))

    if "full" in e3 and "neither" in e3:
        print(f"\n  Full STEER - Neither  (paired by seed)")
        print(f"    {'budget':<10}{'diff':>9}{'sd':>8}{'seeds >0':>11}")
        for b in budgets:
            dd = np.array(e3["full"][b]) - np.array(e3["neither"][b])
            print(f"    B={b:<8}{dd.mean():>+9.2f}{dd.std(ddof=1):>8.2f}"
                  f"{int((dd > 0).sum()):>8}/{len(dd)}")
        print("\n  Reading E3: the capacity hypothesis predicts full - neither GROWS as")
        print("  B shrinks and is ~0 at the native 64. Flat at every budget means")
        print("  preference conditioning earns nothing at any capacity on MOSEI either.")

    dst = os.path.join(args.out_dir, f"summary_{m}.json")
    json.dump({"metric": m, "specs": specs, "budgets": budgets, "tasks": tasks,
               "block_drift": drift,
               "e2": {a: {"per_task": e2[a]["per_task"], "mean": e2[a]["mean"],
                          "chosen": e2[a]["chosen"]} for a in e2},
               "e2b": {a: {"per_task": e2b[a]["per_task"], "mean": e2b[a]["mean"],
                           "consensus": e2b[a]["consensus"]} for a in e2b},
               "e3": {a: {str(b): e3[a][b] for b in e3[a]} for a in e3}},
              open(dst, "w"), indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
