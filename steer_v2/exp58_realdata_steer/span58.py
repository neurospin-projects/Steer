"""Exp58: how much does the balanced accuracy change with the preference? (descriptive, written after the results)
For each representation, task and seed: score at each preference (C by cross-validation inside the labelled rows, mean over subsets). Raw span = max - min over preferences on test (always positive, includes noise).
Reproducible span = best and worst preference chosen on two seeds (test), difference measured on the third, averaged over the three rotations (0 on average if the order of preferences is noise).   python3 span58.py --dataset humor"""
import argparse, os, sys      # noqa: E401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from analyze58 import Cells      # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); a = ap.parse_args(); S = Cells(a.dataset); REPS = ("h1", "h2", "r1", "r2", "u1", "u2"); V = ("R", "U1", "U2"); o = []
def P(*x):
    o.append(" ".join(map(str, x))); print(o[-1])
def cube(m, fr):      # seed x rep x preference x task
    R = []
    for s in (42, 43, 44):
        q = S.d[m if s == 42 else f"{m}@{s}"]; prefs = sorted({r["pref"] for r in q["rows"]}); c = np.argmax(q["cv_bal"].round(6) - 1e-6 * q["cv_ce"], 2); t = 100 * np.take_along_axis(q["test_bal"], c[..., None], 2)[..., 0]
        R.append([[np.mean([t[i] for i, r in enumerate(q["rows"]) if r["rep"] == k and r["pref"] == p and r["frac"] in fr], 0) for p in prefs] for k in REPS])
    return np.array(R), prefs
for name, fr in (("5 and 10 % labels", (.05, .1)), ("100 % labels", (1.,))):
    P(f"\n## Span between preferences, {name}, points of balanced accuracy, mean over tasks\n"); P("| model | rep | raw span, 3 vertices | raw span, all preferences | reproducible, 3 vertices | per rotation | reproducible, all | mean R | U1 | U2 | C |"); P("|" + "---|" * 11)
    for m in ("A1", "54E"):
        X, prefs = cube(m, fr); vi = [prefs.index(p) for p in V]
        for k, rep in enumerate(REPS):
            Y = X[:, k]; raw = lambda ix: (Y[:, ix].max(1) - Y[:, ix].min(1)).mean()      # noqa: E731
            def rot(ix):
                z = []
                for s in range(3):
                    M = np.delete(Y, s, 0).mean(0)[ix]; T = Y[s][ix]; z.append(np.mean([T[M[:, t].argmax(), t] - T[M[:, t].argmin(), t] for t in range(Y.shape[2])]))
                return z
            v = rot(vi); w = rot(list(range(len(prefs)))); P(f"| {m} | {rep} | {raw(vi):.1f} | {raw(list(range(len(prefs)))):.1f} | {np.mean(v):+.1f} | {' / '.join(f'{x:+.1f}' for x in v)} | {np.mean(w):+.1f} | " + " | ".join(f"{Y[:, prefs.index(p)].mean():.1f}" for p in (*V, "C")) + " |")
if len(S.tasks) > 1:
    X, prefs = cube("54E", (.05, .1)); P("\n## 54E per task, 5 and 10 % labels: mean over seeds at R / U1 / U2 / C, and raw span over the 3 vertices (mean over seeds)\n"); P("| task | " + " | ".join(REPS) + " |"); P("|" + "---|" * 7)
    for t, T in enumerate(S.tasks):
        P(f"| {T} | " + " | ".join(" / ".join(f"{X[:, k, prefs.index(p), t].mean():.0f}" for p in (*V, "C")) + f" ({np.ptp(X[:, k][:, [prefs.index(p) for p in V], t], axis=1).mean():.1f})" for k in range(6)) + " |")
    P("\n## Per task, 54E - P and best model, mean over the three seeds (95 % interval, videos resampled)\n"); P("| task | positives in test % | 54E - P, 5 and 10 % | 54E - P, 100 % |"); P("|---|---|---|---|")
    nm = lambda m, s: m if s == 42 else f"{m}@{s}"      # noqa: E731
    for t, T in enumerate(S.tasks):
        c = []
        for f in ((.05, .1), (1.,)):
            x, y = [np.mean([S.end(nm(m, s), f)[t] for s in (42, 43, 44)], 0) for m in ("54E", "P")]; d = 100 * (S.bal(x, t) - S.bal(y, t)); b = 100 * np.quantile(S.bal(x, t, S.W) - S.bal(y, t, S.W), [.025, .975]); c.append(f"{d:+.1f} ({b[0]:+.1f}, {b[1]:+.1f})")
        P(f"| {T} | {100 * S.y[t].mean():.0f} | {c[0]} | {c[1]} |")
open(os.path.join(HERE, "tables", f"span_{a.dataset}.md"), "w").write("\n".join(o).strip() + "\n")
