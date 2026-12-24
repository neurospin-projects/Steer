"""Exp56 verdict by EXP56_PROTOCOL.md: primary endpoint per seed, then the Exp54 steering rule per seed. Missing seeds are skipped and named.   python3 analyze56.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from strict56 import NT, TASKS, Strict, fa, fd                       # noqa: E402

O = os.path.join(HERE, "..", "..", "icml_outputs"); J = os.path.join(O, "jeanzay"); LOW = (.05, .1); NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; LM = ("linear", "mlp"); out = []; V = {}
md = lambda H, R: "\n".join(["| " + " | ".join(H) + " |", "|" + "---|" * len(H)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in R])      # noqa: E731


def root(c, s): return (os.path.join(O, "exp55_downstream"), c) if s == 42 else (os.path.join(J, "exp56", f"{c}_s{s}"), f"{c}_s{s}")


S, seeds = {}, []
for s in (42, 43, 44):
    q = {c: root(c, s) for c in ("P", "A1", "54E")}
    if all(os.path.exists(os.path.join(r, "cells", f"cvrep_{n}.npz")) for r, n in q.values()):
        S[s] = (Strict({n: r for r, n in q.values()}), {c: n for c, (r, n) in q.items()}); seeds.append(s)
    else:
        print("not complete: seed", s, {c: os.path.exists(os.path.join(r, "cells", f"cvrep_{n}.npz")) for c, (r, n) in q.items()})
D = {}
R1, R2 = [], []
for s in seeds:
    T, n = S[s]; E = {c: T.endpoint(n[c], LOW) for c in n}
    for t in (*TASKS, "mean"):
        d = {b: T.diff(E["54E"][t], E[b][t]) for b in ("P", "A1")}; D[s, t] = d; R1.append([s, t] + [fa(T.acc(E[c][t])) for c in n] + [fd(d["P"]), fd(d["A1"])])
    ch = {c: {t: [x for f in LOW for x in T.pick(n[c], f)[t]["choice"]] for t in TASKS} for c in ("A1", "54E")}; R2.append([s] + [", ".join(f"{k} {v.count(k)}/10" for k in dict.fromkeys(v)) for v in ch["54E"].values()])
out += ["## Primary endpoint (strict budget, mean of 5 and 10 % labels, best single representation)", md(["seed", "task", "P", "A1", "54E", "54E - P", "54E - A1"], R1)]
for b in ("P", "A1"):
    n = [s for s in (43, 44) if s in seeds and D[s, "mean"][b]["present"]]; V[f"54E - {b}"] = "incomplete" if not {43, 44} <= set(seeds) else ("confirmed", "not settled", "not confirmed")[2 - len(n)]
R = []
for t in (*TASKS, "mean"):
    for b in ("P", "A1"):
        x = [D[s, t][b]["heldout"] for s in seeds]; y = [D[s, t][b]["test"] for s in seeds]; R.append([t, f"54E - {b}", f"{np.mean(x):+.1f} [{np.mean(y):+.1f}]", f"{np.std(x, ddof=1):.1f}" if len(x) > 1 else "-", f"{np.mean([D[s, t][b]['subset_sd'] for s in seeds]):.1f}", " / ".join(f"{v:+.1f}" for v in x)])
out += ["## Over seeds", md(["task", "difference", "mean over seeds, held-out [test]", "SD between training seeds", "SD between labelled subsets (mean)", "each seed"], R), "## What 54E chose (5 and 10 %, 10 subsets)", md(["seed", *TASKS], R2)]
R, H, G = [], [], []
for s in seeds:
    f = {c: os.path.join(J, "steer_exp50", "eval", f"steer_exp50_{c}_s{s}.json") for c in ("A1", "54E")}
    if not all(map(os.path.exists, f.values())):
        print("no steering diagnostics for seed", s); continue
    E = {c: json.load(open(p)) for c, p in f.items()}; acc = lambda c, p, r, q, k, t="heldout": 100 * E[c]["refit"][p][f"{r}|{q}|{k}"][t]; val = {}      # noqa: E731
    for c in E:
        for h, u in (("h1", "U1"), ("h2", "U2")):
            for p, off, on in (("R", u, "R"), (u, "R", u)):
                a, b, w = ([acc(c, "C", h, q, k, t) - acc(c, p, h, q, k, t) for k in LM] for q, t in ((off, "heldout"), (off, "test"), (on, "heldout"))); al = E[c]["geometry"][p][h]["erank"] >= .5 * E["A1"]["geometry"][p][h]["erank"]; ok = min(a) >= 10 and min(b) > 0 and max(w) <= 3 and al; val[c, h, p] = ok; R.append([s, c, f"{h} at {p}", f"{NAME[off]} {a[0]:+.1f}/{a[1]:+.1f} [{b[0]:+.1f}/{b[1]:+.1f}]", f"{NAME[on]} {w[0]:+.1f}/{w[1]:+.1f}", "yes" if al else "no", "PASS" if ok else "fail"])
        for h, own in (("u1", "U1"), ("u2", "U2"), ("r1", "R"), ("r2", "R")):
            q = "R" if h[0] == "u" else "U" + h[1]; H.append([s, c, h, NAME[q]] + ["/".join(f"{acc(c, p, h, q, k):.0f}" for k in LM) + " [" + "/".join(f"{acc(c, p, h, q, k, 'test'):.0f}" for k in LM) + "]" for p in ("C", own)] + ["/".join(f"{acc(c, own, h, own, k):.0f}" for k in LM)])
        G.append([s, c] + [f"{E[c]['geometry'][p][h]['erank']:.0f}" for h in ("h1", "h2") for p in ("C", "R", "U" + h[1])] + [f"{E[c]['cka'][h]['C'][p]:.2f}" for h in ("h1", "h2") for p in ("R", "U" + h[1])])
    V[f"steering rule, seed {s}"] = f"{sum(v for (c, _, _), v in val.items() if c == '54E')}/4 vertices pass (54E), {sum(v for (c, _, _), v in val.items() if c == 'A1')}/4 (A1)"
out += ["## Exp54 steering rule (points lost from the centroid to the vertex, linear/MLP)", md(["seed", "run", "encoder", "unwanted factor (at least 10)", "wanted factor (at most 3)", "rank kept", "rule"], R), "## Unwanted factor in the heads, linear/MLP, held-out [test]", md(["seed", "run", "head", "unwanted factor", "at the centroid", "at its own vertex", "wanted factor at its vertex"], H), "## Geometry", md(["seed", "run", "rank h1 C", "R", "U1", "rank h2 C", "R", "U2", "CKA h1 C-R", "C-U1", "CKA h2 C-R", "C-U2"], G)]
out = ["## Verdict", md(["question", "answer"], V.items())] + out; print("\n\n".join(out)); os.makedirs(os.path.join(HERE, "tables"), exist_ok=True); open(os.path.join(HERE, "tables", "exp56_tables.md"), "w").write("\n\n".join(out) + "\n")
