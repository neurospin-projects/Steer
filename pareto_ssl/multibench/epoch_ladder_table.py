#!/usr/bin/env python
"""Consensus-lambda test AUC as a function of training epoch.

Reads the dumps written by launch_epoch_ladder.sh (one per epoch, each carrying the
full test curve) and prints test AUC at the consensus lambda for every task at every
epoch. The question it answers: had PRISM stopped improving by epoch 200, or is the
accuracy gap against the baselines partly an undertraining artefact?

The consensus lambda is recomputed INDEPENDENTLY at each epoch -- refitting the
selection at every checkpoint is the honest thing to do, since an earlier checkpoint
is a different model and there is no reason its best preference should match the
final one. The chosen lambda is printed so drift can be seen.

Usage
  python pareto_ssl/multibench/epoch_ladder_table.py DIR_WITH_testgrid_*_ep*.json
"""
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from consensus_test_table import consensus, load_curves


def main(d):
    files = sorted(glob.glob(os.path.join(d, "*ep[0-9]*.json")))
    if not files:
        sys.exit(f"no *ep<N>.json dumps in {d}")
    per_ep = {}
    for f in files:
        m = re.search(r"ep(\d+)", os.path.basename(f))
        if not m:
            continue
        _, sel, tst = load_curves(f)
        if not tst:
            print(f"  [skip] {os.path.basename(f)}: no auc_test curve "
                  f"(needs --test_all_lam)")
            continue
        per_ep[int(m.group(1))] = (sel, tst)
    if not per_ep:
        sys.exit("no dump carried a test curve")

    eps = sorted(per_ep)
    tasks = sorted(per_ep[eps[0]][0])
    print(f"\nTEST AUC at the consensus lambda, by training epoch\n")
    hdr = f"{'epoch':>6s}" + "".join(f"{t:>15s}" for t in tasks) + f"{'mean':>9s}"
    print(hdr + "\n" + "-" * len(hdr))
    for e in eps:
        sel, tst = per_ep[e]
        line, mus = f"{e:6d}", []
        for t in tasks:
            if t not in sel:
                line += f"{'--':>15s}"
                continue
            seeds = sorted(sel[t])
            pick, *_ = consensus(sel[t], sorted(sel[t][seeds[0]]), seeds)
            v = [tst[t][s][pick] for s in seeds]
            mus.append(np.mean(v))
            line += f"{np.mean(v):9.2f}±{np.std(v):4.2f}"
        print(line + f"{np.mean(mus):9.2f}")

    print(f"\nconsensus lambda by epoch (drift check)\n")
    hdr = f"{'epoch':>6s}" + "".join(f"{t:>20s}" for t in tasks)
    print(hdr + "\n" + "-" * len(hdr))
    for e in eps:
        sel, _ = per_ep[e]
        line = f"{e:6d}"
        for t in tasks:
            if t not in sel:
                line += f"{'--':>20s}"
                continue
            seeds = sorted(sel[t])
            pick, *_ = consensus(sel[t], sorted(sel[t][seeds[0]]), seeds)
            line += f"{'(' + ','.join(f'{c:.2f}' for c in pick) + ')':>20s}"
        print(line)

    # Is the last step still buying anything? Compare the final epoch to the one
    # before it and to the best epoch seen -- a peak in the middle means 200 is past
    # the optimum, not short of it.
    print()
    for t in tasks:
        curve = []
        for e in eps:
            sel, tst = per_ep[e]
            if t not in sel:
                continue
            seeds = sorted(sel[t])
            pick, *_ = consensus(sel[t], sorted(sel[t][seeds[0]]), seeds)
            curve.append((e, float(np.mean([tst[t][s][pick] for s in seeds]))))
        if len(curve) < 2:
            continue
        best_e, best_v = max(curve, key=lambda kv: kv[1])
        last_e, last_v = curve[-1]
        prev_v = curve[-2][1]
        verdict = ("STILL CLIMBING" if last_v >= best_v - 1e-9 and last_v > prev_v
                   else "PLATEAU" if abs(last_v - best_v) < 0.5 else "PAST PEAK")
        print(f"  {t:10s} best ep{best_e} = {best_v:.2f} | final ep{last_e} = {last_v:.2f} "
              f"| last step {last_v - prev_v:+.2f}  -> {verdict}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__))
