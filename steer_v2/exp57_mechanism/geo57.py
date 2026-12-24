"""Exp57 (EXP57_PROTOCOL.md). Stages: spectra | pcs | labels | noise | align.   python3 geo57.py --root <exp55 output> --out <folder> --stage spectra --models P A1 C1 54E 54B"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "exp55_downstream"))
import core55 as K                                                  # noqa: E402

V = ("C", "R", "U1", "U2"); BL = ("h1", "h2", "r1", "r2", "u1", "u2"); TASKS = ("shape", "deformation", "texture"); KS = (4, 8, 16, 32, 64, 128); TR, VA, EV = slice(0, 2400), slice(2400, 2600), slice(2600, 5800); FR = (.01, .05, .1, .25, 1.)
load = lambda a, m, p, b: np.load(os.path.join(a.root, "features", m, f"{p}__{b}.npy")).astype(np.float64)      # noqa: E731
prefs = lambda a, m: list(json.load(open(os.path.join(a.root, "features", m, "audit.json")))["preferences"])      # noqa: E731


def labels(a):
    L = np.load(os.path.join(a.root, "labels.npz")); return {t: np.concatenate([L[f"{t}|{s}"] for s in K.SPLITS]) for t in TASKS}


def pca(X):
    mu = X[TR].mean(0); w, U = np.linalg.eigh(np.cov((X[TR] - mu).T)); return mu, U[:, ::-1], np.maximum(w[::-1], 0)


def score(p, y):
    ok = p == y[EV]; return dict(test=float(ok[:200].mean()), heldout=float(ok[200:].mean())), ok


def linear(X, y, cs=K.CS, scale=True):
    """C from the validation images"""
    s = X[TR].std(0) if scale else 1.0; s = np.where(s > 1e-12, s, 1) if scale else s; Z = (X - X[TR].mean(0)) / s; b = max((LogisticRegression(C=c, max_iter=500).fit(Z[TR], y[TR]) for c in cs), key=lambda q: q.score(Z[VA], y[VA])); return score(b.predict(Z[EV]), y)


def strict(X, y, frac, sub, cs, scale):
    """C by 5-fold cross-validation inside the labelled images"""
    i = K.subset(y[TR], frac, sub, "multiclass"); f = np.random.default_rng(1000 + sub).permutation(len(i)) % 5

    def go(tr, c):
        m = X[tr].mean(0); s = X[tr].std(0) if scale else 1.0; s = np.where(s > 1e-12, s, 1) if scale else s; q = LogisticRegression(C=c, max_iter=500).fit((X[tr] - m) / s, y[tr]); return lambda Z: q.predict((Z - m) / s)
    c = max(cs, key=lambda c: sum((go(i[f != k], c)(X[i[f == k]]) == y[i[f == k]]).sum() for k in range(5))); return score(go(i, c)(X[EV]), y)


def eta2(X, y):
    """share of the total variance that lies between the classes of a factor"""
    X = X - X.mean(0); g = [X[y == c] for c in np.unique(y)]; return float(sum(len(q) * (q.mean(0) ** 2).sum() for q in g) / (X ** 2).sum())


def s_spectra(a, m, p, b, y):
    X = load(a, m, p, b); _, U, w = pca(X); q = w / w.sum(); c = np.cumsum(q); Z = X[EV]; o = dict(total=float(w.sum()), erank=float(np.exp(-(q * np.log(q + 1e-30)).sum())), participation=float(w.sum() ** 2 / (w ** 2).sum()), pc1=float(q[0]), eig=w.tolist(), **{f"d{t}": int(np.searchsorted(c, t / 100) + 1) for t in (90, 95, 99, 99.5)}, **{f"eta_{t}": eta2(Z, y[t][EV]) for t in TASKS})
    P = (X - X[TR].mean(0)) @ U; o["pc_eta"] = {t: [eta2(P[EV][:, [j]], y[t][EV]) for j in range(min(64, P.shape[1]))] for t in TASKS}; return [o]


def s_pcs(a, m, p, b, y):
    X = load(a, m, p, b); out = []
    for basis in ("own", "common") if b[0] == "h" and m != "P" else ("own",):
        if basis == "own":
            mu, U, w = pca(X)
        else:
            S = [load(a, m, q, b) for q in V]; mu = np.mean([s[TR].mean(0) for s in S], 0); C = sum(np.cov(s[TR].T) + np.outer(s[TR].mean(0) - mu, s[TR].mean(0) - mu) for s in S); w, U = np.linalg.eigh(C); U = U[:, ::-1]
        Z = (X - mu) @ U; tot = Z[TR].var(0).sum()
        for part, k in [("first", k) for k in KS if k < Z.shape[1]] + [("first", Z.shape[1])] + [("discarded", k) for k in KS if k < Z.shape[1]]:
            if basis == "common" and k == Z.shape[1]:
                continue
            Q = Z[:, :k] if part == "first" else Z[:, k:]
            for t in TASKS:
                sd = Q[TR].std(0) + 1e-12; W = (Q - Q[TR].mean(0)) / sd; out.append(dict(basis=basis, part=part, k=k, task=t, variance=float(Q[TR].var(0).sum() / tot), linear=linear(Q, y[t])[0], mlp=score(K.mlp(W[TR], y[t][TR], W[VA], y[t][VA]).predict(W[EV]), y[t])[0]))
    return out


def transforms(X):
    mu, U, w = pca(X); Z = (X - mu) @ U; c = np.cumsum(w) / w.sum(); k95, k99 = (int(np.searchsorted(c, t) + 1) for t in (.95, .99)); raw = K.CS_RAW
    return dict(original=(X, raw, False), standardised=(X, K.CS, True), rotation=(Z, raw, False), rotation_standardised=(Z, K.CS, True), whitened=(Z / np.sqrt(w + .1 * w.mean()), K.CS, False), pca95=(Z[:, :k95], K.CS, True), pca99=(Z[:, :k99], K.CS, True))      # whitening: ridge of 0.1 x the mean eigenvalue, fixed in advance


def s_labels(a, m, p, b, y):
    X = load(a, m, p, b) if b != "enc" else None; T = transforms(X); out = []
    for n, (Z, cs, sc) in T.items():
        for t in TASKS:
            for f in FR:
                for s in range(5 if f < 1 else 1):
                    r, ok = strict(Z, y[t], f, s, cs, sc); out.append(dict(transform=n, task=t, frac=f, subset=s, dim=Z.shape[1], ok=np.packbits(ok).tolist() if n in ("original", "standardised", "whitened") and f in (.05, .1) else None, **r))
    return out


def s_noise(a, m, p, b, y):
    X = load(a, m, p, b); g = np.random.default_rng(57).standard_normal(X.shape) / np.sqrt(X.shape[1]); return [dict(noise=r, task=t, **linear(X + r * g, y[t])[0]) for r in (0, .1, .2, .4, .8) for t in TASKS]


def s_align(a, m, p, b, y):
    """probe trained at the centroid, used at p: as it is, after rotating p onto the centroid, pooled, refitted. Plus how much of the change between preferences each kind of map explains (unseen images)"""
    A, B = load(a, m, "C", b), load(a, m, p, b); ma, mb = A[TR].mean(0), B[TR].mean(0); A0, B0 = A - ma, B - mb; U, s, Vt = np.linalg.svd(B0[TR].T @ A0[TR]); R = U @ Vt; k = s.sum() / (B0[TR] ** 2).sum(); L = np.linalg.solve(B0[TR].T @ B0[TR] + 1e-6 * np.trace(B0[TR].T @ B0[TR]) / B.shape[1] * np.eye(B.shape[1]), B0[TR].T @ A0[TR]); res = lambda Q: float(1 - ((A0[EV] - Q) ** 2).sum() / (A0[EV] ** 2).sum())      # noqa: E731
    D = (B - A)[TR]; w = np.linalg.eigvalsh(np.cov(D.T))[::-1]; c = np.cumsum(w) / max(w.sum(), 1e-30); G1, G2 = A0[EV] @ A0[EV].T, B0[EV] @ B0[EV].T; o = dict(explained_identity=res(B0[EV]), explained_rotation=res(B0[EV] @ R), explained_rotation_scale=res(k * B0[EV] @ R), explained_linear=res(B0[EV] @ L), change_dims90=int(np.searchsorted(c, .9) + 1), change_size=float(np.sqrt((D ** 2).sum(1).mean())), scale=float(k), cka=float((G1 * G2).sum() / np.sqrt((G1 ** 2).sum() * (G2 ** 2).sum()))); out = []
    S = [load(a, m, q, b) for q in V]
    for t in TASKS:
        f = max((LogisticRegression(C=c, max_iter=500).fit(A0[TR], y[t][TR]) for c in K.CS_RAW), key=lambda q: q.score(A0[VA], y[t][VA])); ch = lambda Q: score(f.predict(Q[EV]), y[t])[0]      # noqa: E731
        P = max((LogisticRegression(C=c / 4, max_iter=500).fit(np.concatenate([q[TR] for q in S]), np.tile(y[t][TR], 4)) for c in K.CS_RAW), key=lambda q: np.mean([q.score(z[VA], y[t][VA]) for z in S]))
        out.append(dict(task=t, centroid=ch(A0), fixed=ch(B - ma), fixed_centred=ch(B0), aligned=ch(B0 @ R), aligned_scale=ch(k * B0 @ R), linear_map=ch(B0 @ L), pooled=score(P.predict(B[EV]), y[t])[0], refit=linear(B, y[t], K.CS_RAW, False)[0]))
    return [o | q for q in out]


STAGES = dict(spectra=s_spectra, pcs=s_pcs, labels=s_labels, noise=s_noise, align=s_align)


def cell(a, stage, m, p, b):
    warnings.filterwarnings("ignore")
    with threadpool_limits(1):
        return [dict(model=m, pref=p, rep=b) | r for r in STAGES[stage](a, m, p, b, labels(a))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); ap.add_argument("--stage", nargs="+", required=True); ap.add_argument("--models", nargs="+", default=["P", "A1", "C1", "54E", "54B"]); ap.add_argument("--n-jobs", type=int, default=60); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for st in a.stage:
        t0 = time.time(); every = lambda m: ["C"] if m == "P" else prefs(a, m) if st == "spectra" else [v for v in V if st != "align" or v != "C"]      # noqa: E731
        J = [(m, p, b) for b in (("h1", "h2") if st in ("labels", "align") else BL) for m in a.models if not (m == "P" and st == "align") for p in every(m)]; R = Parallel(n_jobs=min(a.n_jobs, len(J)))(delayed(cell)(a, st, *j) for j in J); json.dump([r for q in R for r in q], open(os.path.join(a.out, f"{st}.json"), "w")); print(st, len(J), "cells", f"{time.time() - t0:.0f} s", flush=True)
