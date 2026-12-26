"""Exp85: runs an existing trainer with M of the 15 grid preferences per update. The trainers are not modified.
    python3 m85.py trifeature_A1 --seed 42 | trifeature_54E --seed 42 | <path/to/train53|64|67|72.py> <its arguments>      M: environment variable (default 5)
    python3 m85.py check      -> the draw: M = 15 is the original schedule, every objective present, vertex frequencies"""
import glob
import json
import os
import runpy
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); M = int(os.environ.get("M", 5)); sys.path[:0] = [os.path.join(H, "..", q) for q in ("steer_exp50", "steer_exp50_lr", "steer_exp54")]
import train50c as X                                               # noqa: E402

BASE, ORIG = [tuple(float(x) for x in v) for v in X.GRID], X.schedule_prefs; assert len(BASE) == 15
CUR = BASE[:M]                                                     # the grid the trainers see: the 5 preferences of the current update (they log GRID[i] and len(GRID))


def draw(seed, step):
    """indices of the update: own random stream, function of (seed, step) only"""
    g = np.random.default_rng([seed, 85, step])
    while True:
        i = np.sort(g.choice(15, M, replace=False))
        if all(any(BASE[j][o] > 0 for j in i) for o in range(3)): return i      # noqa: E701


def install(seed):
    def schedule(kind, grid, step, total):
        i = draw(seed, step); CUR[:] = [BASE[j] for j in i]; full = ORIG(kind, BASE, step, total); return [full[j] for j in i]
    X.GRID, X.schedule_prefs = CUR, schedule


def check():
    n = 0
    for s in (0, 1, 1799, 3599):
        a, b = ORIG("palora", list(X.T.GRID), s, 3600), ORIG("palora", BASE, s, 3600); n = max(n, float(np.abs(np.array(a, float) - np.array(b, float)).max()))
    D = [draw(42, s) for s in range(6000)]; f = np.bincount(np.concatenate(D), minlength=15) / len(D); assert n == 0 and all(len(set(d)) == M for d in D) and abs(f - M / 15).max() < .03 and all((draw(42, s) == D[s]).all() for s in range(50)) and any((draw(43, s) != D[s]).any() for s in range(5)); install(42); q = X.schedule_prefs("palora", None, 7, 3600)
    assert np.allclose(np.array(q, float), np.array(ORIG("palora", BASE, 7, 3600), float)[D[7]]) and CUR == [BASE[j] for j in D[7]]; print("OK draw: M", M, "frequency of a preference", f.min().round(3), f.max().round(3), "| vertices", {BASE[j]: f[j].round(3) for j in range(15) if max(BASE[j]) == 1})


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "check": check(); sys.exit()      # noqa: E701,E702
    a = sys.argv[2:]; seed = int(a[a.index("--seed") + 1]) if "--seed" in a else sys.exit("--seed is required"); install(seed); print(f"Exp85: {M} of 15 preferences per update, seed {seed}", flush=True)
    if w == "trifeature_A1": import train50f as L; assert L.GRID is CUR; sys.argv = ["train50f.py", "--config", "A1"] + a; L.main()      # noqa: E701,E702
    elif w == "trifeature_54E": import train54 as S; assert S.GRID is CUR; sys.argv = ["train54.py", "--config", "54E"] + a; S.main()      # noqa: E701,E702
    else:
        p = os.path.abspath(w); sys.path.insert(0, os.path.dirname(p)); sys.path.insert(1, os.path.join(H, "..", "exp53_realdata")); import train53 as TR; assert TR.S.X is X and TR.S.GRID is CUR      # noqa: E702
        sys.argv = [p] + a
        try: runpy.run_path(p, run_name="__main__")      # noqa: E701
        except SystemExit as e:
            if e.code: raise      # noqa: E701
        for f in glob.glob(os.path.join(TR.OUT, "exp58", "runs", "*", f"{a[a.index('--config') + 1]}_s{seed}", "config.json")):
            c = json.load(open(f))
            if "prefs_per_step" not in c: c["prefs_per_step"] = M; json.dump(c, open(f, "w"), indent=1)      # noqa: E701,E702
