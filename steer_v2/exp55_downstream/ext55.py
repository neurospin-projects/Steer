"""Exp55-ext tables: strict budget, pooled classifiers, search budgets, attribution. Reads cells only. python3 ext55.py --root <exp55 output> --out <tables folder>"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "exp56_confirmation"))
from strict56 import INTENDED, NT, PV, SINGLE, TASKS, Strict, fa, fd, table      # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); M = ["P", "A1", "C1", "54E", "54B"]; S = Strict({m: a.root for m in M + ["S"]}); LOW = (.05, .1); ALL16 = tuple(json.load(open(os.path.join(a.root, "features", "54E", "audit.json")))["preferences"])
md = lambda H, R: "\n".join(["| " + " | ".join(H) + " |", "|" + "---|" * len(H)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in R])      # noqa: E731


def write(n, t):
    open(os.path.join(a.out, n + ".md"), "w").write(t + "\n"); print(f"\n### {n}\n{t}")


write("strict_budget", table(S, M, [("54E", "P"), ("54E", "A1"), ("54E", "C1"), ("54B", "P"), ("A1", "P")], [.05, .1, LOW, .25, 1.]))
mean3 = lambda o: {**o, "mean": np.mean([o[t] for t in TASKS], 0)}      # noqa: E731


def policy(m, fr, how, reps=SINGLE, seed=0):
    """-> correctness per task and number of candidates per task"""
    q = []
    for f in fr:
        if how == "intended":
            o = {t: S.pick(m, f, reps, (INTENDED[t],))[t] for t in TASKS}
        elif how == "random preference":
            p = [ALL16[i] for i in np.random.default_rng(seed).integers(16, size=20)]; o = {t: dict(ok=np.mean([S.pick(m, f, reps, (v,))[t]["ok"] for v in p], 0), candidates=len(reps)) for t in TASKS}
        elif how == "best global":                                     # one preference for the three tasks, chosen by cross-validation
            d, _ = S.cells(m); d = d[(d.frac == f) & d.rep.isin(reps)]; b = d.groupby(["subset", "pref", "task"]).cv.max().groupby(["subset", "pref"]).mean().reset_index(); c = {k: g.sort_values("cv", ascending=False, kind="stable").pref.iloc[0] for k, g in b.groupby("subset")}; o = {t: dict(ok=np.stack([S.pick(m, f, reps, (c[k],))[t]["ok"][k] for k in sorted(c)]), candidates=16 * len(reps)) for t in TASKS}
        elif how == "matched 6":                                       # as many candidates as P: 6 random ones of the 24, 20 draws
            d, P = S.cells(m); o = {}
            for t in TASKS:
                e = d[(d.frac == f) & (d.task == t) & d.rep.isin(reps) & d.pref.isin(PV)]; r = []
                for z in range(20):
                    g_ = np.random.default_rng([z, TASKS.index(t)]).choice([f"{x}@{y}" for x in reps for y in PV], 6, replace=False); u = e[(e.rep + "@" + e.pref).isin(g_)]; r.append(np.stack([(P[int(v.sort_values(["cv", "cv_loss", "C"], ascending=[False, True, True]).i.iloc[0])] == S.y[t]).astype(np.float32) for _, v in u.groupby("subset")]))
                o[t] = dict(ok=np.mean(r, 0), candidates=6)
        else:
            o = {t: S.pick(m, f, reps, {"centroid": ("C",), "vertices": PV[1:], "vertices + centroid": PV, "full grid": ALL16}[how])[t] for t in TASKS}
        q.append(o)
    return mean3({t: np.mean([o[t]["ok"] for o in q], 0) for t in TASKS}), q[0]["shape"]["candidates"]


R = []; ref, _ = policy("P", LOW, "centroid")
for m in M:
    for how in ("centroid",) if m == "P" else ("centroid", "random preference", "intended", "best global", "matched 6", "vertices", "vertices + centroid", "full grid"):
        o, n = policy(m, LOW, how); R.append([m, how, n, 4, n * 4 * 5 + 1] + [fa(S.acc(o[t])) for t in (*TASKS, "mean")] + ["" if m == "P" else fd(S.diff(o["mean"], ref["mean"]))])
write("search_budget", md(["model", "candidates allowed", "candidates per task", "values of C", "probe fits per task and subset", *TASKS, "mean", "mean - P"], R))
R = []
for m in M[1:]:
    for f in LOW:
        q = S.pick(m, f); R.append([m, f"{100 * f:g} %"] + [", ".join(f"{c} {q[t]['choice'].count(c)}/5" for c in dict.fromkeys(q[t]["choice"])) for t in TASKS])
write("chosen_representations", md(["model", "labels", *TASKS], R)); L = np.load(os.path.join(a.root, "labels.npz")); n = len(L["shape|train"])
write("label_counts", md(["labels", "images labelled per task", "used to train the probe", "used to choose C, representation, preference", "extra validation labels", "annotations for three tasks"], [[f"{100 * f:g} %", round(f * n), round(f * n), "the same images (5 folds)", 0, 3 * round(f * n)] for f in (.05, .1, .25, 1.)]))

E = {(m, h): policy(m, LOW, h, r)[0] for m, h, r in [(m, "centroid", SINGLE) for m in M] + [(m, h, SINGLE) for m in M[1:] for h in ("intended", "vertices + centroid")]}; cat = {}
for m in M:                                                       # concatenated encoders and heads, same strict budget (stage cvlow: all preferences)
    try:
        cat[m] = mean3({t: np.mean([S.pick(m, f, ("enc", "heads"), PV if m != "P" else ("C",))[t]["ok"] for f in LOW], 0) for t in TASKS})
    except (KeyError, ValueError) as e:
        print("no concatenated cells for", m, repr(e))
V = "vertices + centroid"; pairs = [("adapters and routing: A1 - P", E["A1", V], E["P", "centroid"]), ("encoder variance removal: 54E - A1", E["54E", V], E["A1", V]), ("encoder instead of head removal: 54E - C1", E["54E", V], E["C1", V]), ("adding head removal: 54B - 54E", E["54B", V], E["54E", V]), ("54E: intended vertex - centroid", E["54E", "intended"], E["54E", "centroid"]), ("54E: selected - intended", E["54E", V], E["54E", "intended"]), ("A1: intended vertex - centroid", E["A1", "intended"], E["A1", "centroid"]), ("54E - P, both at the centroid", E["54E", "centroid"], E["P", "centroid"]), ("total: 54E - P", E["54E", V], E["P", "centroid"])] + [(f"{m}: concatenated - best single", cat[m], E[m, V if m != "P" else "centroid"]) for m in cat] + ([("concatenated: 54E - P", cat["54E"], cat["P"])] if {"54E", "P"} <= set(cat) else [])
R = []
for nm, x, y in pairs:
    d = {t: S.diff(x[t], y[t]) for t in (*TASKS, "mean")}; tot = sum(d[t]["heldout"] for t in TASKS); R.append([nm] + [fd(d[t]) for t in (*TASKS, "mean")] + [", ".join(f"{t} {100 * d[t]['heldout'] / tot:.0f} %" for t in TASKS) if abs(tot) > 1.5 else "-"])
write("attribution", md(["comparison, mean of 5 and 10 % labels", *TASKS, "mean", "origin of the difference"], R))

R, R2 = [], []
for m in M[1:]:
    for f in (5, 10, 100):
        fp = os.path.join(a.root, "cells", f"pooled{f}_{m}.npz")
        if not os.path.exists(fp):
            continue
        q = np.load(fp); rows = json.loads(str(q["rows"])); P = list(json.load(open(os.path.join(a.root, "features", m, "audit.json")))["preferences"]); ok = {p: np.unpackbits(q[f"ok_{p}"], axis=2)[:, :, :3200].astype(np.float32) for p in "ABCD"}; cv = {p: q[f"cv_{p}"] for p in "ABCD"}
        for rep in ("enc", "heads"):
            for t in (*TASKS, "mean"):
                ts = TASKS if t == "mean" else (t,); I = {u: [i for i, r in enumerate(rows) if r["rep"] == rep and r["task"] == u] for u in ts}; H = lambda x: 100 * x[..., NT:].mean()      # noqa: E731
                sel = {p: np.mean([np.stack([ok[p][i, cv[p][i].argmax()] for i in I[u]]) for u in ts], 0) for p in "ABCD"}; row = [m, f"{f} %", rep, t]
                for p in "ABCD":
                    acc = np.mean([[100 * ok[p][i][:, NT:].mean(1) for i in I[u]] for u in ts], 1); c = P.index("C"); row.append(f"{np.mean([ac[c] for ac in acc]):.1f} / {np.mean([ac[P.index(INTENDED[u])] for ac, u in zip(acc, ts)]):.1f} / {H(sel[p]):.1f}; span {np.mean([np.ptp(ac) for ac in acc]):.1f}")
                R.append(row)
                if t == "mean":
                    R2.append([m, f"{f} %", rep] + [fd(S.diff(sel[p], sel["A"])) for p in "BCD"])
write("fixed_or_refitted", md(["model", "labels", "representation", "task", "A refitted: centroid / intended / chosen; span over 16 preferences", "B trained at the centroid", "C pooled", "D one random preference per image"], R)); write("fixed_minus_refitted", md(["model", "labels", "representation", "B - A", "C - A", "D - A"], R2))
