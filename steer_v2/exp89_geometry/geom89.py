"""Exp89: geometrical measures of every stored TriFeature output (EXP89_PROTOCOL.md).      python3 geom89.py [--jobs 20] [--only 54E_s42]   -> icml_outputs/exp89/geom/<model>_s<seed>.pkl"""
import argparse
import itertools
import json
import os
import pickle
import sys
import time

[os.environ.setdefault(k, "1") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import numpy as np                                                  # noqa: E402

H = os.path.dirname(os.path.abspath(__file__)); IO = os.path.join(H, "..", "..", "icml_outputs"); E55 = os.path.join(IO, "exp55_downstream"); E56 = os.path.join(IO, "exp89", "exp56"); OUT = os.path.join(IO, "exp89", "geom"); sys.path.insert(0, os.path.join(H, "..", "exp55_downstream"))
FAC = ("shape", "deformation", "texture"); A = (15, 10, 10); EFF = ("S", "D", "T", "SD", "ST", "DT", "SDT"); DF = (14, 9, 9, 126, 126, 81, 1134); K = 9; NP = 20; SP = {"train": slice(0, 2400), "val": slice(2400, 2600), "test": slice(2600, 2800), "heldout": slice(2800, 5800)}
STEER = {"four heads": ("r1", "r2", "u1", "u2"), "h1h2": ("h1", "h2"), "r1r2": ("r1", "r2"), "u1u2": ("u1", "u2"), **{b: (b,) for b in ("h1", "h2", "r1", "r2", "u1", "u2")}}; OTHER = {"cat": ("cat",), "h1h2": ("m1", "m2"), "h1": ("m1",), "h2": ("m2",)}
L = np.load(os.path.join(E55, "labels.npz")); Y = {s: np.stack([np.unique(np.concatenate([L[f"{f}|{q}"] for q in SP]), return_inverse=True)[1][SP[s]] for f in FAC], 1) for s in SP}
CELL = np.ravel_multi_index(Y["heldout"].T, A); assert np.array_equal(np.bincount(CELL, minlength=1500), np.full(1500, 2)); ORDER = np.argsort(CELL, kind="stable")


def where(model, seed):
    """folder with <preference>__<block>.npy"""
    if model in ("P", "A1", "54E"): return os.path.join(E55, "features", model) if seed == 42 else os.path.join(E56, f"{model}_s{seed}", "features", f"{model}_s{seed}")      # noqa: E701
    return os.path.join(E55, "features", f"{model}_s{seed}")


def load(fd, pref, blocks):
    Z = [np.load(os.path.join(fd, f"{pref}__{b}.npy")).astype(np.float64) for b in blocks]; return np.concatenate([z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12) for z in Z], 1) / len(Z) ** .5


def anova(Z):
    """unbiased variance components of the held-out rows, summed over columns: 7 effects, residual"""
    T = Z[ORDER].reshape(*A, 2, -1); m = T.mean(3); e0 = ((T - m[:, :, :, None]) ** 2).sum() / 1500; g = m.mean((0, 1, 2)); M = {"": g}; ax = "SDT"
    for r in (1, 2, 3):
        for c in itertools.combinations(range(3), r):
            k = "".join(ax[i] for i in c); q = m.mean(tuple(i for i in range(3) if i not in c), keepdims=True); M[k] = q - sum(v for n, v in M.items() if set(n) < set(k))
    mult = {k: 3000 / np.prod([A[ax.index(c)] for c in k]) for k in EFF}; return np.array([(mult[k] * (M[k] ** 2).sum() - d * e0) / 3000 for k, d in zip(EFF, DF)] + [e0])


def oneway(Z, y):
    """(between, within) unbiased, any design"""
    n, a = len(y), y.max() + 1; c = np.bincount(y, minlength=a); D = np.zeros((a, n)); D[y, np.arange(n)] = 1; m = D @ Z / c[:, None]; sw = ((Z - m[y]) ** 2).sum() / (n - a); sb = (c[:, None] * (m - Z.mean(0)) ** 2).sum(); return (sb - (a - 1) * sw) / n, sw


def means(Z, y, a): D = np.zeros((a, len(y))); D[y, np.arange(len(y))] = 1; m = D @ Z / D.sum(1, keepdims=True); return m - m.mean(0)      # noqa: E702
def basis(M): return np.linalg.svd(M, full_matrices=False)[2][:K].T      # noqa: E302
def overlap(U, V): return float(((U.T @ V) ** 2).sum() / K)      # noqa: E302


def ledoit(X):
    """Ledoit-Wolf shrinkage of the covariance of centred rows"""
    n, p = X.shape; S = X.T @ X / n; mu = np.trace(S) / p; d2 = ((S - mu * np.eye(p)) ** 2).sum(); b2 = min(d2, (((X ** 2).sum(1) ** 2).sum() / n - (S ** 2).sum()) / n); r = b2 / max(d2, 1e-300); return (1 - r) * S + r * mu * np.eye(p), r


def factor(Z, j, cent):
    """class geometry, subspace and discriminant of factor j. Z: {split: rows}"""
    a, y, yt = A[j], Y["heldout"][:, j], Y["train"][:, j]; X, G = Z["heldout"], Z["train"]; v = anova(X); Vf, Vn = v[j], v.sum() - v[j]; o = dict(V=Vf, Vnot=Vn, J=Vf / Vn)
    m = means(X, y, a); R = X - X.mean(0) - m[y]; nu = 3000 - a; N = R.T @ R / nu; Sf = m.T @ m / a - N * (a - 1) / 3000; c = 2 * a / (a - 1); tr2 = ((N ** 2).sum() - np.trace(N) ** 2 / nu) * nu ** 2 / ((nu - 1) * (nu + 2)); d2 = c * Vf; dnd = c * (N * Sf).sum(); o |= dict(dist2_mean=d2, dNd=dnd, trN2=tr2, noise_dim=np.trace(N) ** 2 / tr2)
    q = ((m[:, None] - m[None]) ** 2).sum(-1) - 2 * np.trace(N) * a / 3000; o["dist2_min"] = q[~np.eye(a, dtype=bool)].min(); o["snr"] = {k: float(max(d2, 0) / (2 * np.sqrt(max((1 + 1 / k) * dnd + (2 / k + 1 / k ** 2) * tr2, 1e-30)))) for k in (1, 4, 8, 12, 16, 24, 160, 240, 10 ** 9)}
    M = means(G, yt, a); U = basis(M); vu = anova(X @ U); o["U"] = dict(parts=vu, psi=vu[j] / Vf, phi=(vu.sum() - vu[j]) / Vn, J=vu[j] / (vu.sum() - vu[j]), dim95=int(np.searchsorted(np.cumsum(s2 := np.linalg.svd(M, compute_uv=False) ** 2) / s2.sum(), .95) + 1))
    for g in range(3):      # how well the projection on U_f tells label g: mean squared canonical correlation, adjusted
        P = X @ U; P = P - P.mean(0); w, E = np.linalg.eigh(P.T @ P); W = P @ E[:, w > 1e-10 * w.max()] / np.sqrt(w[w > 1e-10 * w.max()]); k = W.shape[1]; r = (means_raw(W, Y["heldout"][:, g], A[g]) ** 2).sum() * 3000 / A[g]; o["U"][f"cca_{FAC[g]}"] = (r - k * (A[g] - 1) / 2999) / min(k, A[g] - 1)
    gr = G - G.mean(0) - M[yt]; S, sh = ledoit(gr); w, E = np.linalg.eigh(S); iW = E / np.sqrt(np.maximum(w, 1e-12)); D = iW @ basis(M @ iW); vl = anova(X @ D); o["lda"] = dict(parts=vl, J=vl[j] / (vl.sum() - vl[j]), shrinkage=sh); B = np.linalg.solve(S, M.T)
    for s in ("test", "heldout"): o["lda"][s] = float(((Z[s] - G.mean(0)) @ B - .5 * (M.T * B).sum(0)).argmax(1).__eq__(Y[s][:, j]).mean())      # noqa: E701
    C = X - X.mean(0); Yc = np.eye(a)[y] - 1 / a; o["cka"] = float(((C.T @ Yc) ** 2).sum() / np.sqrt(((C.T @ C) ** 2).sum() * ((Yc.T @ Yc) ** 2).sum())); return o, U


def means_raw(W, y, a): D = np.zeros((a, len(y))); D[y, np.arange(len(y))] = 1; return D @ W / D.sum(1, keepdims=True)      # noqa: E702


def spectrum(X):
    m = X.mean(0); e = np.linalg.eigvalsh(np.cov((X - m).T, bias=True))[::-1].clip(0); s = np.sqrt(e); s = s / s.sum(); n = len(X); return dict(erank=float(np.exp(-(s * np.log(s + 1e-30)).sum())), participation=float(e.sum() ** 2 / (e ** 2).sum()), total=float(e.sum()), mean_norm2=float(m @ m), cosine=float((n * (m @ m) - (X ** 2).sum(1).mean()) / (n - 1)), pc1=float(e[0] / e.sum()), pc5=float(e[:5].sum() / e.sum()), spectrum=(e / e.sum()).astype(np.float32))


def knn(Z):
    o = {}; n = {s: Z[s] / np.linalg.norm(Z[s], axis=1, keepdims=True) for s in ("train", "test", "heldout")}
    for s in ("test", "heldout"):
        q = n[s] @ n["train"].T; ix = np.argpartition(-q, 10, 1)[:, :10]; v = np.take_along_axis(q, ix, 1); ix = np.take_along_axis(ix, np.argsort(-v, 1, kind="stable"), 1)
        for j, f in enumerate(FAC): t = Y["train"][:, j][ix]; c = (t[:, :, None] == np.arange(A[j])).sum(1) + 1e-3 * (t[:, :1] == np.arange(A[j])); o[f, s, 1] = float((t[:, 0] == Y[s][:, j]).mean()); o[f, s, 10] = float((c.argmax(1) == Y[s][:, j]).mean())      # noqa: E701,E702
    return o


def centroid_rule(Z):
    """accuracy of the nearest class mean with m labels per class, 20 draws: test of the few-label formula"""
    o = {}
    for j, f in enumerate(FAC):
        y = Y["train"][:, j]
        for m in (1, 4, 8, 12, 24):
            r, pw = [], []
            for d in range(20):
                g = np.random.default_rng([89, d, m, j]); ix = np.concatenate([g.choice(np.flatnonzero(y == c), m, replace=False) for c in range(A[j])]); M = Z["train"][ix].reshape(A[j], m, -1).mean(1); s = Z["heldout"] @ M.T - .5 * (M ** 2).sum(1); t = Y["heldout"][:, j]; own = s[np.arange(3000), t][:, None]; r.append((s.argmax(1) == t).mean()); pw.append(((own > s).sum(1) / (A[j] - 1)).mean())
            o[f, m] = (float(np.mean(r)), float(np.mean(pw)))      # all classes; average over pairs of classes (what the formula gives)
    return o


def one(job):
    model, seed, pref, rep, blocks, main = job; fd = where(model, seed); X = load(fd, pref, blocks); Z = {s: X[q] for s, q in SP.items()}; o = dict(model=model, seed=seed, pref=pref, rep=rep, dim=X.shape[1], anova=anova(Z["heldout"]), spectrum=spectrum(Z["heldout"]), knn=knn(Z), test200={f: oneway(Z["test"], Y["test"][:, j]) for j, f in enumerate(FAC)}); U = {}; cent = None
    for j, f in enumerate(FAC): o[f], U[f] = factor(Z, j, cent)      # noqa: E701
    ov = {}; g = np.random.default_rng(89); G, yt = Z["train"], Y["train"]; h = g.permutation(2400)
    for f, k in itertools.combinations(FAC, 2): ov[f, k] = overlap(U[f], U[k]); o[f"angles_{f}_{k}"] = np.degrees(np.arccos(np.clip(np.linalg.svd(U[f].T @ U[k], compute_uv=False), 0, 1)))      # noqa: E701,E702
    pm = [basis(means(G, g.permutation(yt[:, 1]), 10)) for _ in range(NP)]; ov["chance"] = float(np.mean([overlap(a, b) for a, b in itertools.combinations(pm, 2)]))
    for j, f in enumerate(FAC): ov[f, "chance"] = float(np.mean([overlap(U[f], q) for q in pm])); ov[f, "split half"] = overlap(*(basis(means(G[q], yt[q, j], A[j])) for q in (h[:1200], h[1200:])))      # noqa: E701,E702
    o["overlap"] = ov
    if main:
        o["centroid_rule"] = centroid_rule(Z); mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-12; c = {"standardised": lambda q: (q - mu) / sd / X.shape[1] ** .5, "centred, unit rows": lambda q: (q - mu) / np.linalg.norm(q - mu, axis=1, keepdims=True)}; o["controls"] = {}
        for n, t in c.items():
            W = {s: t(q) for s, q in Z.items()}; r = dict(anova=anova(W["heldout"]), spectrum={k: v for k, v in spectrum(W["heldout"]).items() if k != "spectrum"}); uu = {}
            for j, f in enumerate(FAC): q, uu[f] = factor(W, j, None); r[f] = {k: q[k] for k in ("V", "Vnot", "J", "snr", "U")}      # noqa: E701,E702
            r["overlap"] = {(f, k): overlap(uu[f], uu[k]) for f, k in itertools.combinations(FAC, 2)}; o["controls"][n] = r
    return o


def jobs():
    J = []
    for m in ("P", "A1", "54E", "FactorCL", "CoMM", "GMC", "CLIP", "SimCLR"):
        for s in (42, 43, 44):
            pf = list(json.load(open(os.path.join(where(m, s), "audit.json")))["preferences"]); rp = STEER if m in ("P", "A1", "54E") else OTHER | (dict(heads=("r1", "u1", "u2")) if m == "FactorCL" else {})
            J += [(m, s, p, r, b, r in ("four heads", "h1h2", "cat", "heads")) for p in pf for r, b in rp.items()]
    return J


def test():
    """estimators on simulated data with known components"""
    g = np.random.default_rng(0); y = Y["heldout"]; est = []; p = 30; eff = {k: g.normal(size=(*[A["SDT".index(c)] for c in k], p)) * s for k, s in zip(("S", "D", "T", "SD"), (.5, .2, .1, .15))}
    for k in eff:
        for ax in range(len(k)): eff[k] = eff[k] - eff[k].mean(ax, keepdims=True)      # noqa: E701
    sig = sum(eff[k][tuple(y[:, "SDT".index(c)] for c in k)] for k in eff); true = [float((eff[k] ** 2).sum(-1).mean()) if k in eff else 0. for k in EFF] + [p * .6 ** 2]
    for _ in range(40): est.append(anova(sig + .6 * g.normal(size=sig.shape)))      # noqa: E701
    m, se = np.mean(est, 0), np.std(est, 0) / 40 ** .5; print("components true", np.round(true, 3), "estimated", m.round(3), "largest error in standard errors", float((abs(m - true) / se).max().round(1))); assert (abs(m - true) < 4 * se + 1e-9).all()
    Z = sig + .6 * g.normal(size=sig.shape); tot = ((Z - Z.mean(0)) ** 2).sum(1).mean(); print("sum of components", anova(Z).sum().round(4), "sample variance", tot.round(4)); b, w = oneway(Z, y[:, 1]); assert abs(b - anova(Z)[1]) < .02 * tot
    m = 8; N = np.diag(np.linspace(.2, 2, 40) ** 2); d = np.zeros(40); d[:8] = 1.2; s = []      # few-label formula: moments by simulation
    for _ in range(40000): a, b, z = (g.normal(size=40) * np.sqrt(np.diag(N)) * f for f in (m ** -.5, m ** -.5, 1)); b = b - d; s.append(((z - b) ** 2).sum() - ((z - a) ** 2).sum())      # noqa: E701,E702
    f = (d @ d) / (2 * np.sqrt((1 + 1 / m) * d @ N @ d + (2 / m + 1 / m ** 2) * (N ** 2).sum())); print("signal-to-noise formula", round(float(f), 4), "simulated", round(float(np.mean(s) / np.std(s)), 4)); assert abs(f - np.mean(s) / np.std(s)) < .02


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=20); ap.add_argument("--only", default=""); ap.add_argument("--test", action="store_true"); a = ap.parse_args(); t0 = time.time()
    if a.test: test(); sys.exit()      # noqa: E701,E702
    from multiprocessing import Pool
    J = [j for j in jobs() if not a.only or f"{j[0]}_s{j[1]}" == a.only]; os.makedirs(OUT, exist_ok=True); print(len(J), "outputs", flush=True)
    with Pool(a.jobs) as p: R = p.map(one, J, chunksize=1)      # noqa: E701
    for k in sorted({(r["model"], r["seed"]) for r in R}): pickle.dump([r for r in R if (r["model"], r["seed"]) == k], open(os.path.join(OUT, f"{k[0]}_s{k[1]}.pkl"), "wb"))      # noqa: E701
    print("DONE", len(R), f"{time.time() - t0:.0f} s")
