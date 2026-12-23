"""Exp47 exploratory (not prespecified): preference effect in bits under a common noise level.  python3 steer_v2/exp47_noise_sweep/steer47.py"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "jeanzay", "exp47_noise_sweep")
R = defaultdict(list)
for f in sorted(glob.glob(os.path.join(D, "eval", "*.json"))):
    d = json.load(open(f)); R[d["run"].rsplit("_s", 1)[0]].append(d)
CH = {"R": 1 / 15, "U1": .1, "U2": .1}; IX = [0, 2, 4, 5, 6]; rh = d["rhos"]


def g(run, pt, h, f, k, t):
    return np.array([[x[t] for x in d["points"][pt]["acc"][f"{h}|{f}|{k}"]] for d in R[run]])


def best(run, pt, h, f, t):                                        # tighter of the two decoder lower bounds
    return np.maximum(g(run, pt, h, f, "refit_linear", t), g(run, pt, h, f, "refit_mlp", t))


L = ["# EXP47 exploratory: preference effect in bits at a common noise level", "",
     "Bits = larger of the two refitted-probe lower bounds on h, held-out [test]. Mean difference; (min over 3 seeds, held-out).", ""]
fmt = lambda a, b: " | ".join(f"{a.mean(0)[i]:+.2f} ({a.min(0)[i]:+.2f}) [{b.mean(0)[i]:+.2f}]" for i in IX)      # noqa: E731
hd = "| contrast | factor, h | " + " | ".join(f"rho {rh[i]}" for i in IX) + " |\n|---|---|" + "---|" * len(IX)
CON = (("R", "h1", "R", "U1"), ("R", "h2", "R", "U2"), ("U1", "h1", "U1", "R"), ("U2", "h2", "U2", "R"))
for nm, run in (("Exp27 D", "exp27_cond_d9600unifullexcl"), ("uniform weights", "exp29_cond_unifull_uniform")):
    L += [f"## {nm}", "", hd]
    for lab, other in (("own - opposite vertex", None), ("own vertex - centroid", "C")):
        for f, h, own, opp in CON:
            q = [best(run, own, h, f, t) - best(run, other or opp, h, f, t) for t in ("bits_heldout", "bits_test")]
            L.append(f"| {lab} | {f}, {h} | {fmt(*q)} |")
    L.append("")
L += ["## Fixed specialist - fixed centroid (does noise create a trade-off?)", "", hd]
for f, h, own, _ in CON:
    q = [best(f"exp29_off_unifull_{own}", "fixed", h, f, t) - best("exp29_off_unifull_C", "fixed", h, f, t) for t in ("bits_heldout", "bits_test")]
    L.append(f"| specialist - centroid | {f}, {h} | {fmt(*q)} |")
L += ["", "## Absolute bits on h, Exp27 D (held-out)", "", hd.replace("contrast", "vertex")]
for v in ("R", "U1", "U2", "C"):
    for h, u in (("h1", "U1"), ("h2", "U2")):
        for f in ("R", u):
            L.append(f"| {v} | {f}, {h} | " + " | ".join(f"{best('exp27_cond_d9600unifullexcl', v, h, f, 'bits_heldout').mean(0)[i]:.2f}" for i in IX) + " |")
L += ["", "## Gate, u2 of Exp27 D at the centroid: retained shape vs texture per seed (held-out)", "", "| probe | " + " | ".join(f"rho {rh[i]}" for i in IX) + " |", "|---" * (len(IX) + 1) + "|"]
for k in ("refit_linear", "refit_mlp"):
    q = {}
    for f in ("R", "U2"):
        a = g("exp27_cond_d9600unifullexcl", "C", "u2", f, k, "heldout"); q[f] = (a - CH[f]) / (a[:, :1] - CH[f])
    L.append(f"| {k} | " + " | ".join(", ".join(f"{x:.2f}/{y:.2f}" for x, y in zip(q["R"][:, i], q["U2"][:, i])) for i in IX) + " |")
open(os.path.join(D, "EXP47_exploratory_preference_effect_under_noise.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
