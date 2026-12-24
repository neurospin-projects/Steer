"""Exp53 / Exp58 downstream tables from the cells of eval58.py. Strict budget: within each labelled subset, cross-validated balanced accuracy chooses C, representation and preference (ties: lower cross-validated loss, then smaller C). Test = official test split; intervals resample videos (MOSEI) or samples (UR-FUNNY).
    python3 analyze58.py --dataset humor"""
import argparse
import functools
import glob
import json
import os

import numpy as np

ROOT = os.environ.get("STEER_V2_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs"); SINGLE = ("h1", "h2", "r1", "r2", "u1", "u2", "m1", "m2", "cat"); PV = ("C", "R", "U1", "U2"); NB = 2000


class Cells:
    def __init__(self, ds):
        self.d = {}; self.ds = ds
        for f in sorted(glob.glob(os.path.join(ROOT, "exp58", "cells", ds, "*.npz"))):
            if f.endswith(".tmp.npz"):
                continue
            q = np.load(f, allow_pickle=True); self.d[os.path.basename(f)[:-4].split("__")[-1]] = {k: q[k] for k in q.files if k != "rows"} | dict(rows=json.loads(str(q["rows"])))
        q = next(iter(self.d.values())); self.tasks = [str(t) for t in q["tasks"]]; self.n = int(q["n"]); self.y = np.unpackbits(q["y"], axis=-1)[:, :self.n].astype(bool); _, self.g = np.unique(q["group"], return_inverse=True); G = self.g.max() + 1; self.W = np.random.default_rng(58).multinomial(G, np.ones(G) / G, NB)[:, self.g].astype(np.float32)

    def bal(self, ok, t, W=None):
        """balanced accuracy of a correctness vector (possibly averaged over subsets)"""
        y = self.y[t]; return (ok[y].mean() + ok[~y].mean()) / 2 if W is None else ((W[:, y] @ ok[y]) / W[:, y].sum(1) + (W[:, ~y] @ ok[~y]) / W[:, ~y].sum(1)) / 2

    @functools.lru_cache(maxsize=None)
    def pick(self, model, frac, reps=SINGLE, prefs=PV, joint=False, draw=None):
        """-> per task (mean over subsets of the correctness vector, choices). joint: one preference and one representation for all tasks (C stays per task)"""
        q = self.d[model]; R = q["rows"]; out = [[] for _ in self.tasks]; ch = [[] for _ in self.tasks]; extra = {k: [[] for _ in self.tasks] for k in ("acc", "f1", "auc")}
        for s in range(5 if frac < 1 else 1):
            ix = [i for i, r in enumerate(R) if r["frac"] == frac and r["subset"] == s and r["rep"] in reps and r["pref"] in prefs]
            if draw is not None:
                ix = [ix[np.random.default_rng([draw, s]).integers(len(ix))]]
            v, ce = q["cv_bal"][ix], q["cv_ce"][ix]
            if joint:
                j = max(range(len(ix)), key=lambda i: (v[i].max(1).mean(), -ce[i].min(1).mean())); ix, v, ce = [ix[j]], v[[j]], ce[[j]]
            for t in range(len(self.tasks)):
                o = np.lexsort((np.tile(np.arange(v.shape[2]), len(ix)), ce[:, t].ravel(), -v[:, t].ravel().round(6)))[0]; i, c = divmod(int(o), v.shape[2]); p = np.unpackbits(q["bits"][ix[i], t, c])[:self.n].astype(bool); out[t].append(p == self.y[t]); ch[t].append(f"{R[ix[i]]['rep']}@{R[ix[i]]['pref']}"); [extra[k][t].append(float(q[f"test_{k}"][ix[i], t, c])) for k in extra]
        return [np.mean(o, 0).astype(np.float32) for o in out], ch, {k: [float(np.mean(x)) for x in v] for k, v in extra.items()}, [np.array([self.bal(x.astype(float), t) for x in o]) for t, o in enumerate(out)]

    def end(self, model, fracs, **k):
        return [np.mean([self.pick(model, f, **k)[0][t] for f in fracs], 0) for t in range(len(self.tasks))]

    def value(self, ok): return 100 * float(np.mean([self.bal(o, t) for t, o in enumerate(ok)]))

    def ci(self, a, b=None):
        x = np.mean([self.bal(o, t, self.W) for t, o in enumerate(a)], 0); x = x - np.mean([self.bal(o, t, self.W) for t, o in enumerate(b)], 0) if b is not None else x; return [100 * float(v) for v in np.quantile(x, [.025, .975])]

    def diff(self, a, b):
        d = self.value(a) - self.value(b); lo, hi = self.ci(a, b); return f"{d:+.1f} ({lo:+.1f}, {hi:+.1f})" + (" *" if d >= 1 and lo > 0 else "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); a = ap.parse_args(); S = Cells(a.dataset); ORDER = ["length", "raw", "untrained", "shared_standard", "shared_controlled", "vision", "text", "joint", "SimCLR", "CoMM", "FactorCL", "P", "A1", "54E"]; M = [m for m in ORDER if m in S.d]
    print("balanced accuracy on the test split, best single representation (and preference), strict budget, mean over", len(S.tasks), "task(s)\n| model | 5 % | 10 % | 5 and 10 % (95 % interval) | 100 % |\n|---|---|---|---|---|")
    for m in M:
        e = S.end(m, (.05, .1)); lo, hi = S.ci(e); print(f"| {m} | {S.value(S.end(m, (.05,))):.1f} | {S.value(S.end(m, (.1,))):.1f} | {S.value(e):.1f} ({lo:.1f}, {hi:.1f}) | {S.value(S.end(m, (1.,))):.1f} |")
    for x, y in (("54E", "P"), ("54E", "A1"), ("A1", "P"), ("54E", "CoMM"), ("54E", "FactorCL"), ("54E", "raw"), ("P", "raw"), ("joint", "shared_standard"), ("vision", "raw"), ("text", "raw")):
        if x in S.d and y in S.d:
            print(f"{x} - {y}: 5 and 10 % {S.diff(S.end(x, (.05, .1)), S.end(y, (.05, .1)))}; 100 % {S.diff(S.end(x, (1.,)), S.end(y, (1.,)))}")
    if len(S.tasks) > 1:
        for m in M:
            print(m, "per task, 5 and 10 % | 100 %:", {t: f"{100 * S.bal(S.end(m, (.05, .1))[i], i):.1f} | {100 * S.bal(S.end(m, (1.,))[i], i):.1f}" for i, t in enumerate(S.tasks)})
    for m in ("P", "A1", "54E"):
        if m in S.d:
            print(m, "choices at 10 %:", dict(zip(S.tasks, S.pick(m, .1)[1])))
