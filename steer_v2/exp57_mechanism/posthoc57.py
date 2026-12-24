"""Exp57, POST HOC (added after the prespecified whitening test): is shape still suppressed after the regularised whitening? Ridge from 1e-1 (prespecified) to 1e-5 of the mean eigenvalue; accuracy with 5 and 10 % labels, and the share of variance between classes after whitening."""
import argparse, json, os, sys      # noqa: E401
import numpy as np
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import geo57 as G      # noqa: E402,E702
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); C = (.001, .01, .1, 1.)


def job(m, b, u, t, e):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        y = G.labels(a); X = G.load(a, m, "C" if m == "P" else u, b); mu, U, w = G.pca(X); Z = (X - mu) @ U / np.sqrt(w + e * w.mean()); s = [G.strict(Z, y[t], f, k, C, False)[0] for f in (.05, .1) for k in range(5)]; return dict(model=m, rep=b, ridge=e, task=t, heldout=100 * np.mean([q["heldout"] for q in s]), test=100 * np.mean([q["test"] for q in s]), eta={q: 100 * G.eta2(Z[G.EV], y[q][G.EV]) for q in ("shape", t)})


R = Parallel(n_jobs=40)(delayed(job)(m, b, u, t, e) for b, u, t in (("h1", "U1", "deformation"), ("h2", "U2", "texture")) for m in ("P", "A1", "54E") for e in (1e-1, 1e-2, 1e-3, 1e-5)); L = ["| encoder, factor | ridge | " + " | ".join(f"{m}: accuracy; variance between classes, {q}" for m in ("P", "A1", "54E") for q in ("shape / requested",)) + " | 54E - A1 |", "|" + "---|" * 6]; g = {(r["model"], r["rep"], r["ridge"]): r for r in R}
for b, t in (("h1", "deformation"), ("h2", "texture")):
    for e in (1e-1, 1e-2, 1e-3, 1e-5):
        L.append(f"| {b}, {t} | {e:g} | " + " | ".join(f"{g[m, b, e]['heldout']:.1f} [{g[m, b, e]['test']:.1f}]; {g[m, b, e]['eta']['shape']:.1f} / {g[m, b, e]['eta'][t]:.1f} %" for m in ("P", "A1", "54E")) + f" | {g['54E', b, e]['heldout'] - g['A1', b, e]['heldout']:+.1f} [{g['54E', b, e]['test'] - g['A1', b, e]['test']:+.1f}] |")
open(os.path.join(a.out, "posthoc_whitening_ridge.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
