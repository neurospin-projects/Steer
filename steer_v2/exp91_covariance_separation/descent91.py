"""Exp91 section 4, virtual steps on COPIED representations (no model involved): what lowers the overlap when nothing restrains the vectors?   python3 descent91.py [--jobs 16]   -> icml_outputs/exp91/descent.pkl
1,024 held-out images, groups fixed by the reference (projection estimator), unit rows kept. Objectives: overlap (projection); overlap+ (graph, positive part); share B/V. Values measured with the true labels"""
import argparse
import os
import pickle
import time
from multiprocessing import Pool

import cov91 as C
import numpy as np

G, N = C.G, 1024; STEP, T, MARK = .02, 200, (1, 3, 10, 30, 100, 200)


def value(X, b, w, kind):
    """objective and gradient for rows X (not centred), b and w centred projectors"""
    n = len(X); bX, wX = b @ X, w @ X; B, W = X.T @ bX / n, X.T @ wX / n
    if kind == "share": tb, tw = np.trace(B), np.trace(W); return tb / (tb + tw), 2 / n * (bX * tw - wX * tb) / (tb + tw) ** 2      # noqa: E701,E702
    if kind == "overlap+":      # positive part of Sigma_B, differentiated with divided differences
        l_, V = np.linalg.eigh((B + B.T) / 2); r = l_.clip(0); P = (V * r) @ V.T; nb, nw, x = C.ip(P, P), C.ip(W, W), C.ip(P, W); d = np.sqrt(nb * nw); o = x / d; D_ = l_[:, None] - l_[None]; eq = abs(D_) < 1e-14; Fd = np.where(eq, (l_[:, None] > 0) * 1., (r[:, None] - r[None]) / np.where(eq, 1, D_)); cb = V @ (Fd * (V.T @ (W / d - o * P / nb) @ V)) @ V.T; g = 2 / n * (bX @ cb + wX @ (P / d - o * W / nw)); return o, g
    nb, nw, x = C.ip(B, B), C.ip(W, W), C.ip(B, W); d = np.sqrt(nb * nw); o = x / d; return o, 2 / n * (bX @ (W / d - o * B / nb) + wX @ (B / d - o * W / nw))


def measure(X, y, own, b, w):
    n = len(X); q = C.oneway(X, y); r = C.oneway(X, own); V = np.trace(q[0]) + np.trace(q[1]); B = C.pos(q[0]); Z = X - X.mean(0); S = Z.T @ Z / n; est = C.om(Z.T @ b @ Z / n, Z.T @ w @ Z / n)
    return dict(true=C.om(B, q[1]), estimated=est, shape=np.trace(q[0]), own=np.trace(r[0]), rest=V - np.trace(q[0]) - np.trace(r[0]), V=np.trace(S), pr=C.pr(S), pr_B=C.pr(B), pr_W=C.pr(q[1]), fisher_shape=np.trace(q[0]) / np.trace(q[1]), fisher_own=np.trace(r[0]) / np.trace(r[1]), own_overlap=C.om(B, C.pos(r[0])))


def one(j):
    m, s, k, p = j; i = np.random.default_rng([91, s]).permutation(3000)[:N]; fd = G.where(m, s); r = G.load(fd, "C", (f"r{3 - k}",))[C.HE][i]; X0 = G.load(fd, p, (f"h{k}",))[C.HE][i]; y, own = C.YH[i, 0], C.YH[i, k]; ops, _ = C.operators(C.neighbours(r), np.random.default_rng(0), ()); b, w = ops["projection"]; J_ = np.eye(N) - 1 / N; bg, wg = (J_ @ q @ J_ for q in ops["graph"]); o = {}
    g = value(X0, b, w, "overlap")[1]; e = np.random.default_rng(1).normal(size=X0.shape); f = lambda x: value(x, b, w, "overlap")[0]; num = (f(X0 + 1e-5 * e) - f(X0 - 1e-5 * e)) / 2e-5; o["gradient check"] = float(abs(num - (g * e).sum()) / abs(num)); o["start"] = measure(X0, y, own, b, w)      # noqa: E731
    for kind in ("overlap", "overlap+", "share"):
        X, tr, st, M = X0.copy(), [], STEP, (bg, wg) if kind == "overlap+" else (b, w); v, g = value(X, *M, kind); o[kind + " start"] = v
        for t in range(1, T + 1):
            g = g - (g * X).sum(1, keepdims=True) * X; g = g / (np.sqrt((g ** 2).sum(1).mean()) + 1e-300)
            while st > 1e-6:      # only steps that lower the objective
                Y = X - st * g; Y /= np.linalg.norm(Y, axis=1, keepdims=True); v2, g2 = value(Y, *M, kind)
                if v2 < v: break      # noqa: E701
                st /= 2
            if st <= 1e-6 or v2 >= v: tr += [(q, measure(X, y, own, b, w) | dict(moved=float(np.sqrt(((X - X0) ** 2).sum(1).mean())), objective=v)) for q in MARK if q >= t]; break      # noqa: E701,E702
            X, v, g, st = Y, v2, g2, min(st * 1.3, STEP)
            if t in MARK: tr.append((t, measure(X, y, own, b, w) | dict(moved=float(np.sqrt(((X - X0) ** 2).sum(1).mean())), objective=v)))      # noqa: E701
        o[kind] = tr
    return j, o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=16); a = ap.parse_args(); t0 = time.time(); J = [(m, s, k, p) for m in ("A1", "54E") for s in (42, 43, 44) for k in (1, 2) for p in ("C", "R", f"U{k}")]
    with Pool(a.jobs) as p: R = dict(p.map(one, J, chunksize=1))      # noqa: E701
    pickle.dump(R, open(os.path.join(G.IO, "exp91", "descent.pkl"), "wb")); print("DONE", len(R), f"{time.time() - t0:.0f} s, largest gradient error {max(r['gradient check'] for r in R.values()):.1e}")
