"""Exp56 primary endpoint (EXP56_PROTOCOL.md): strict budget, no validation label. Per task and labelled subset, 5-fold cross-validation inside the labelled images chooses C, the single encoder or head, and the preference. Also used by Exp55-ext for seed 42.
    from strict56 import Strict;  python3 strict56.py --root <folder with cells/ and labels.npz> --models P A1 54E"""
import argparse
import functools
import json
import os

import numpy as np
import pandas as pd

TASKS = ("shape", "deformation", "texture"); SINGLE = ("h1", "h2", "r1", "r2", "u1", "u2"); PV = ("C", "R", "U1", "U2"); NB = 10000; NT = 200; INTENDED = dict(shape="R", deformation="U1", texture="U2")


class Strict:
    def __init__(self, roots):
        """roots: {model: folder}"""
        L = np.load(os.path.join(next(iter(roots.values())), "labels.npz")); self.y = {t: np.concatenate([L[f"{t}|test"], L[f"{t}|heldout"]]) for t in TASKS}; self.roots = roots; self.rng = np.random.default_rng(56)

    @functools.lru_cache(maxsize=None)
    def cells(self, model):
        D, P, n = [], [], 0
        for s in ("cvrep", "cvrepmore", "cvlow", "cv1"):
            f = os.path.join(self.roots[model], "cells", f"{s}_{model}.npz")
            if os.path.exists(f):
                q = np.load(f); d = pd.DataFrame(json.loads(str(q["rows"]))); d["i"] = np.arange(len(d)) + n; n += len(d); D.append(d); P.append(q["pred"])
        return pd.concat(D, ignore_index=True), np.concatenate(P)

    @functools.lru_cache(maxsize=None)
    def pick(self, model, frac, reps=SINGLE, prefs=PV, cs=(.01, .1, 1., 10.), by="cv", tie="cv_loss", draw=None):
        """-> per task: correct answers (test + held-out), averaged over subsets; the choices; one column per subset. draw: random candidate instead of the best (C still chosen)"""
        d, P = self.cells(model); d = d[(d.frac == frac) & d.rep.isin(reps) & d.pref.isin(prefs) & d.C.isin(cs)]; o = {}
        for t in TASKS:
            ok, ch = [], []
            for k, g in d[d.task == t].groupby("subset"):
                g = g.sort_values([by, tie, "C"], ascending=[False, True, True], kind="stable")
                if draw is not None:
                    b = g.drop_duplicates(["rep", "pref"]); b = b.iloc[np.random.default_rng([draw, k, TASKS.index(t)]).integers(len(b))]
                else:
                    b = g.iloc[0]
                ok.append((P[int(b.i)] == self.y[t]).astype(np.float32)); ch.append(f"{b.rep}@{b.pref}")
            o[t] = dict(ok=np.stack(ok), choice=ch, candidates=d[d.task == t].groupby(["rep", "pref"]).ngroups)
        o["mean"] = dict(ok=np.mean([o[t]["ok"] for t in TASKS], 0)); return o

    def endpoint(self, model, fracs=(.05, .1), **k):
        q = [self.pick(model, f, **k) for f in fracs]; return {t: np.mean([x[t]["ok"] for x in q], 0) for t in (*TASKS, "mean")}

    def acc(self, ok):
        return 100 * ok[:, NT:].mean(), 100 * ok[:, :NT].mean(), 100 * ok[:, NT:].mean(1).std(ddof=1) if len(ok) > 1 else 0.

    def diff(self, a, b):
        x = a - b; h = x.mean(0)[NT:]; w = self.rng.integers(len(h), size=(NB, len(h))) if False else None; v, n = np.unique(h.round(6), return_counts=True); s = 100 * self.rng.multinomial(len(h), n / len(h), NB) @ v / len(h); lo, hi = np.quantile(s, [.025, .975]); m, t = 100 * h.mean(), 100 * x[:, :NT].mean(); u = 100 * x[:, NT:].mean(1)
        return dict(heldout=float(m), lo=float(lo), hi=float(hi), test=float(t), subset_sd=float(u.std(ddof=1)) if len(u) > 1 else 0., subset_min=float(u.min()), present=bool(m >= 1 and lo > 0 and t > 0))


fa = lambda x: f"{x[0]:.1f} ± {x[2]:.1f} [{x[1]:.1f}]"      # noqa: E731
fd = lambda d: f"{d['heldout']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f}) [{d['test']:+.1f}]" + (" *" if d["present"] else "")      # noqa: E731


def table(S, models, pairs, fracs, **k):
    L = ["| labels | task | " + " | ".join(models) + " | " + " | ".join(f"{a} - {b}" for a, b in pairs) + " |", "|" + "---|" * (2 + len(models) + len(pairs))]
    for f in fracs:
        f_ = f if isinstance(f, tuple) else (f,); E = {m: S.endpoint(m, f_, **k) for m in models}; n = " and ".join(f"{100 * q:g} %" for q in f_)
        L += [f"| {n} | {t} | " + " | ".join(fa(S.acc(E[m][t])) for m in models) + " | " + " | ".join(fd(S.diff(E[a][t], E[b][t])) for a, b in pairs) + " |" for t in (*TASKS, "mean")]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--models", nargs="+", required=True); a = ap.parse_args(); S = Strict({m: a.root for m in a.models}); b = [m for m in ("54E", "54B", "A1") if m in a.models]
    print(table(S, a.models, [("54E", "P"), ("54E", "A1")] + [(m, "P") for m in b if m != "54E"], [.05, .1, (.05, .1)]))
    for m in a.models:
        print(m, {t: S.pick(m, .1)[t]["choice"] for t in TASKS}, "candidates", S.pick(m, .1)["shape"]["candidates"])
