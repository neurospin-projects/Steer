"""Exp87, protocol addition 1 (b): scores at the consensus preference again with 20 draws of noise of 2e-5 added to the 64 values, for 54E and V1 alike.
    python3 noise87.py --pick 54E:prematurity=<lam> ... V1:isomap=<lam> --out noise.csv [--root <folder of the 54E runs>]"""
import argparse
import csv
import glob
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from eval87 import V

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); C = [str(i) for i in range(64)]


def load(method, seed, cohort, lam, root):
    if method == "V1": f, = glob.glob(f"{P}/steer_neuro/results/prism_debug/numprefs/last_stage_alpha0.25_club1.0_M5_ep20_seed{seed}/*/embeddings_{cohort}_grid/*lam-{lam}.csv"); return pd.read_csv(f, dtype={"subject": str})      # noqa: E701,E702
    z = np.load(f"{root}/{method}_m5_s{seed}/{cohort}.npz"); d = pd.DataFrame(z["v1"][:, list(z["lam"]).index(lam)], columns=C); d.insert(0, "subject", z["subject"]); return d


def one(method, seed, task, lam, k, root):
    d = load(method, seed, V.TASK_COHORT[task], lam, root)
    if k: d[C] = d[C] + np.random.default_rng(k).normal(0, 2e-5, (len(d), 64))      # noqa: E701
    r, _ = V._eval_one(task, d, "left", 1, 1, 60, 0); return V._row("", task, "left", lam, r, "")["metric_mean"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pick", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--root", default=f"{P}/icml_outputs/exp87/runs"); ap.add_argument("--draws", type=int, default=20); ap.add_argument("--jobs", type=int, default=20); a = ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex, open(a.out, "w", newline="") as g:
        w = csv.writer(g); w.writerow(["method", "seed", "task", "lam", "draw", "score"]); F = {}
        for p in a.pick:
            (m, t), l_ = p.split("=")[0].split(":"), p.split("=")[1]
            for s in range(42, 47):
                for k in range(a.draws + 1): F[ex.submit(one, m, s, t, l_, k, a.root)] = (m, s, t, l_, k)      # noqa: E701
        for f in as_completed(F): w.writerow([*F[f], f.result()])      # noqa: E701
    print("done", len(F))
