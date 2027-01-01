"""Exp87: the three external tasks of V1, with the V1 functions (steer_neuro/probe_external_tasks.py), on the files of extract87.py. Results are added line by line; rerunning skips finished lines.
    python3 eval87.py --run <name>=<folder with hcp.npz and abcd.npz> [--run ...] --out scores.csv [--readout v1|heads4] [--tasks ...] [--lam ...] [--perm 1000]"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.environ.get("STEER_NEURO_CODE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "steer_neuro"))
import probe_external_tasks as V                                    # noqa: E402


def one(task, f, key, j, perm, splits):
    z = np.load(f); d = pd.DataFrame(z[key][:, j], columns=[str(i) for i in range(z[key].shape[2])]); d.insert(0, "subject", z["subject"]); t = time.time()
    r, _ = V._eval_one(task, d, "left", max(perm, 1), 1, splits, perm if task == "cognition" else 0); w = V._row("", task, "left", str(z["lam"][j]), r, ""); return w["metric_mean"], w["metric_std"], w["p_value"] if perm else None, w["n"], round(time.time() - t, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", action="append", required=True); ap.add_argument("--out", required=True); ap.add_argument("--readout", default="v1"); ap.add_argument("--tasks", nargs="+", default=["prematurity", "cognition", "isomap"]); ap.add_argument("--lam", nargs="+", default=None); ap.add_argument("--perm", type=int, default=0); ap.add_argument("--splits", type=int, default=60); ap.add_argument("--jobs", type=int, default=20); a = ap.parse_args()
    done = {tuple(r[:5]) for r in csv.reader(open(a.out))} if os.path.exists(a.out) else set(); new = not done; g = open(a.out, "a", newline=""); w = csv.writer(g)
    if new: w.writerow(["run", "readout", "task", "lam", "perm", "score", "sd", "p", "n", "seconds"])      # noqa: E701
    with ProcessPoolExecutor(a.jobs) as ex:
        F = {}
        for q in a.run:
            n, d = q.split("=", 1)
            for t in a.tasks:
                f = os.path.join(d, V.TASK_COHORT[t] + ".npz"); L = np.load(f)["lam"]
                for j, l_ in enumerate(L):
                    k = (n, a.readout, t, str(l_), str(a.perm))
                    if k not in done and (a.lam is None or l_ in a.lam): F[ex.submit(one, t, f, a.readout, j, a.perm, a.splits)] = k      # noqa: E701
        for f in as_completed(F): w.writerow([*F[f], *f.result()]); g.flush()      # noqa: E701
    print("done", len(F))
