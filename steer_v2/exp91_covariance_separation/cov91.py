"""Exp91 sections 1 and 2: covariance overlap of every stored TriFeature output, from the labels and from the neighbours (EXP91_PROTOCOL.md).
python3 cov91.py [--jobs 20] [--only 54E_s42] [--test]   -> icml_outputs/exp91/cov/<model>_s<seed>.pkl"""
import argparse
import os
import pickle
import sys
import time

[os.environ.setdefault(k, "1") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import numpy as np                                                  # noqa: E402

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp89_geometry"))
import geom89 as G                                                  # noqa: E402

OUT = os.path.join(G.IO, "exp91", "cov"); A, EFF, FAC, YH, YT = G.A, G.EFF, G.FAC, G.Y["heldout"], G.Y["test"]; HE, TE = G.SP["heldout"], G.SP["test"]
SIZES, FRACS, LEVELS = (64, 128, 256, 512, 1024, 3000), (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4), (0., .1, .25, .5, .75, 1.); SC = (1., .25, .0625); EST = ("smoother", "graph", "graph+", "projection", "projection corrected", "cross-fitted")
ip = lambda a, b: float((a * b).sum())      # noqa: E731
sym = lambda a: (a + a.T) / 2      # noqa: E731


def pos(S):
    w, V = np.linalg.eigh(sym(S)); return (V * w.clip(0)) @ V.T


def om(B, W, eps=0.):
    d = np.sqrt(max(ip(B, B), 0) * max(ip(W, W), 0)) + eps; return ip(B, W) / d if d > 0 else np.nan


def pr(S): return float(np.trace(S) ** 2 / max(ip(S, S), 1e-300))
def erank(S): s = np.sqrt(np.linalg.eigvalsh(S).clip(0)); s = s / s.sum(); return float(np.exp(-(s * np.log(s + 1e-30)).sum()))      # noqa: E302,E702


# ------------------------------------------------------------------------------------------------- truth
def effects(X):
    """unbiased covariance operator of every effect of the complete design and of the residual: {effect: p x p}"""
    T = X[G.ORDER].reshape(*A, 2, -1); S, ax = {}, "SDT"; F = {"": T.mean((0, 1, 2), keepdims=True)}
    for k in EFF: q = T.mean(tuple(i for i in range(3) if ax[i] not in k), keepdims=True); F[k] = q - sum(v for n, v in F.items() if set(n) < set(k))      # noqa: E701,E702
    for k in EFF: a, b = (F[k][..., j, :].reshape(-1, X.shape[1]) for j in (0, 1)); S[k] = sym(a.T @ b) / len(a)      # noqa: E701,E702
    d = (T[..., 0, :] - T[..., 1, :]).reshape(-1, X.shape[1]); S["0"] = d.T @ d / (2 * len(d)); return S


def groups(y): n, a = len(y), y.max() + 1; D = np.zeros((n, a)); D[np.arange(n), y] = 1; D = D[:, D.sum(0) > 0]; return D @ np.diag(1 / D.sum(0)) @ D.T      # noqa: E302,E702


def oneway(X, y):
    """labels only, any design: (corrected between, within), rows centred"""
    n = len(y); a = len(np.unique(y)); Z = X - X.mean(0); D = np.zeros((a, n)); D[np.unique(y, return_inverse=True)[1], np.arange(n)] = 1; m = D @ Z / D.sum(1, keepdims=True); B = m.T @ (D.sum(1)[:, None] * m) / n; W = Z.T @ Z / n - B; return B - (a - 1) / (n - a) * W, W * n / (n - a)


def truth(X, k, rng):
    """k: 1, 2 or 0 (both modalities)"""
    S = effects(X); B0 = S["S"]; W = sum(v for n, v in S.items() if n != "S"); B = pos(B0); N = ip(B, W); o = dict(trB=float(np.trace(B0)), trW=float(np.trace(W)), omega=om(B, W), abs=N, parts={n: ip(B, v) / N for n, v in S.items() if n != "S"}, traces={n: float(np.trace(v)) for n, v in S.items()})
    p = len(W); lb, lw = (np.linalg.eigvalsh(q)[::-1] for q in (B, W)); o |= dict(pr_B=pr(B), pr_W=pr(W), erank_B=erank(B), erank_W=erank(W), erank=erank(pos(B + W)), pr=pr(B + W), haar=float(np.sqrt(pr(B) * pr(W)) / p), spec_B=lb[:60], spec_W=lw[:200], p=p); Z = X - X.mean(0)
    o["floor"] = float((lb.clip(0) * lw[::-1].clip(0)).sum() / np.linalg.norm(lb) / np.linalg.norm(lw)); o["ceiling"] = float((lb.clip(0) * lw.clip(0)).sum() / np.linalg.norm(lb) / np.linalg.norm(lw)); ran = []
    for _ in range(10): m = np.stack([Z[q].mean(0) for q in np.array_split(rng.permutation(3000), 15)]); ran.append(om(m.T @ m, W))      # noqa: E701,E702
    o["random_labels"] = float(np.mean(ran)); U = np.linalg.eigh(B)[1][:, ::-1][:, :14]; o["phi"] = float(np.trace(U.T @ W @ U) / np.trace(W)); o["with"] = {}
    for n in "DT": v = pos(S[n]); V = np.linalg.eigh(v)[1][:, ::-1][:, :9]; s = np.linalg.svd(U.T @ V, compute_uv=False).clip(0, 1); o["with"][n] = dict(omega=om(B, v), projection=float((s ** 2).sum() / 9), angles=np.degrees(np.arccos(s)), rest=om(v, B + W - v), random=14 / p)      # noqa: E701,E702
    R = pos(S["0"] + S["SD"] + S["ST"] + S["DT"] + S["SDT"]); o["omega_rest"] = om(B, R); y = YH[:, 0]; q = oneway(X, y); o["oneway"] = om(pos(q[0]), q[1]); h = []
    for _ in range(4): i = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:100] for c in range(15)]); q = oneway(X[i], y[i]); h.append(om(pos(q[0]), q[1]))      # noqa: E701,E702
    o["oneway_half"] = float(np.mean(h)); return o


# ------------------------------------------------------------------------------------------------- neighbours
def neighbours(c, frac=1 / 16, iters=40):
    """conditional.neighbours of 54E for one view per image"""
    c = c / np.linalg.norm(c, axis=1, keepdims=True); n = len(c); d = (2 - 2 * c @ c.T).clip(0); np.fill_diagonal(d, np.inf); d = d - d.min(1, keepdims=True); e = d.copy(); np.fill_diagonal(e, 0); d = d / (e.sum(1, keepdims=True) / (n - 1) + 1e-30); lo, hi = np.full((n, 1), -14.), np.full((n, 1), 6.)

    def soft(t): x = -d / (2 * np.exp(t)); x = np.exp(x - x.max(1, keepdims=True)); return x / x.sum(1, keepdims=True)
    for _ in range(iters): t = (lo + hi) / 2; s = 1 / (soft(t) ** 2).sum(1, keepdims=True) < frac * (n - 1); lo, hi = np.where(s, t, lo), np.where(s, hi, t)      # noqa: E701,E702
    return soft((lo + hi) / 2)


def same(y): s = (y[:, None] == y[None]).astype(float); np.fill_diagonal(s, 0); return s      # noqa: E302,E702
def norm(s): return s / np.maximum(s.sum(1, keepdims=True), 1e-300)      # noqa: E302


def corrupt(P, wrong, q, rng):
    """a share q of the weight of every row goes to random images of `wrong` (as many as the effective neighbours of the row)"""
    n = len(P); e = (P ** 2).sum(1); k = np.where(e > 0, np.maximum(1, np.round(1 / np.where(e > 0, e, 1))), 0).astype(int); R = np.where(wrong > 0, rng.random((n, n)), 9.).argsort(1).argsort(1); return (1 - q) * P + q * norm((R < np.minimum(k, wrong.sum(1).astype(int))[:, None]) * (wrong > 0))


def operators(P, rng, est=EST):
    """{estimator: (M_B, M_W)}; the covariance operators are H' M H / n"""
    n = len(P); I, J = np.eye(n), np.eye(n) - 1 / n; S, O = sym(P), (1 - np.eye(n)) / (n - 1); o = {}
    if "smoother" in est: R = I - P; o["smoother"] = (P.T @ J @ P, R.T @ J @ R)      # noqa: E701,E702
    o["graph"] = (S - O, I - S); w, V = np.linalg.eigh(J @ S @ J); V = V[:, w > .5]; q = V.shape[1]; Q = V @ V.T; c = q / max(n - 1 - q, 1); o["projection"] = (Q, J - Q); o["projection corrected"] = (Q - c * (J - Q), (1 + c) * (J - Q))
    if "cross-fitted" in est: m = rng.random((n, n)) < .5; a, b = (norm(P * z) for z in (m, ~m)); B = sym(a.T @ J @ b); o["cross-fitted"] = (B, J - B)      # noqa: E701,E702
    return o, q


def reduce_(X): return np.linalg.qr(X.T, mode="r").T if len(X) < X.shape[1] else X      # same inner products, at most n columns


def overlaps(X, ops, full=False):
    """per estimator: omega, traces, share of negative eigenvalues of B and W; smoother: cross term"""
    X = reduce_(X - X.mean(0)); n = len(X); o = {}
    for k, (b, w) in ops.items():
        B, W = X.T @ b @ X / n, X.T @ w @ X / n; B, W = sym(B), sym(W); o[k] = [np.nan, np.trace(B), np.trace(W)]
        if k in ("smoother", "projection"): o[k][0] = om(B, W)      # noqa: E701
        elif k == "graph": o[k][0] = om(B, W); q, r = pos(B), pos(W); o["graph+"] = [om(q, r), np.trace(q), np.trace(r)]; o["negative"] = [1 - np.trace(B) / max(np.trace(q), 1e-300), (np.trace(r) - np.trace(W)) / max(np.trace(r), 1e-300), 0.]      # noqa: E701,E702
        else: o[k][0] = om(pos(B), W)      # noqa: E701
        if k == "smoother": C = X.T @ X / n; E = C - B - W; o["cross term"] = [np.trace(E) / np.trace(C), np.sqrt(ip(E, E) / ip(C, C)), 0.]      # noqa: E701,E702
    return o


def combo(Z, med):
    p = Z @ Z.T; d = (np.diag(p)[:, None] + np.diag(p)[None] - 2 * p).clip(0); return .5 * p ** 2 + .5 * sum(np.exp(-d / (2 * s * med)) for s in SC) / 3


def om_k(K, b, w):
    """overlap of the operators in the space of the kernel; traces"""
    Kb, Kw = K @ b, K @ w; t = lambda a, c: float((a * c.T).sum()); n = len(K); return [t(Kb, Kw) / np.sqrt(max(t(Kb, Kb), 0) * max(t(Kw, Kw), 0) + 1e-300), np.trace(Kb) / n, np.trace(Kw) / n]      # noqa: E731


def setups(fd, k, seed):
    """operators of every batch, size, bandwidth and corruption: they depend on the reference only. {name: [(rows, ops)]}"""
    r = G.load(fd, "C", (f"r{3 - k}",))[HE]; pm = np.random.default_rng([91, seed]).permutation(3000); D, Q = {}, {}; y, own = YH[:, 0], YH[:, k]

    def add(name, n, f, est=EST, limit=99):
        rng = np.random.default_rng([91, seed, k, n]); L, qs = [], []
        for t in range(min(3000 // n, limit)): i = pm[t * n:(t + 1) * n]; o, q = operators(f(i, rng), rng, est); L.append((i, o)); qs.append(q)      # noqa: E701,E702
        D[name], Q[name] = L, float(np.mean(qs))
    few = ("graph", "graph+", "projection", "projection corrected")
    for n in SIZES: add(("learned", n), n, lambda i, g: neighbours(r[i]), EST if n < 3000 else few); add(("oracle", n), n, lambda i, g: norm(same(y[i])), EST if n < 3000 else few)      # noqa: E701,E702
    for f in FRACS: add(("bandwidth", f), 128, lambda i, g, f=f: neighbours(r[i], f))      # noqa: E701
    def shuf(i, g): P = neighbours(r[i]); j = g.permutation(len(i)); return P[j][:, j]      # noqa: E306,E702
    add(("shuffled", 128), 128, shuf)
    for q in LEVELS:
        for nm, base in (("oracle", lambda i: norm(same(y[i]))), ("learned", lambda i: neighbours(r[i]))):
            add((nm + " random", q), 128, lambda i, g, q=q, b=base: corrupt(b(i), 1 - np.eye(len(i)), q, g), few, 12); add((nm + " private", q), 128, lambda i, g, q=q, b=base: corrupt(b(i), same(own[i]) * (y[i][:, None] != y[i][None]), q, g), few, 12)
    return D, Q


CTX = {}
TR = {"standardised": lambda X: (X - X[G.SP["train"]].mean(0)) / (X[G.SP["train"]].std(0) + 1e-12) / X.shape[1] ** .5, "centred, unit rows": lambda X: (lambda q: q / np.linalg.norm(q, axis=1, keepdims=True))(X - X[G.SP["train"]].mean(0))}


def one(job):
    m, s, pref, rep, blocks = job; fd = G.where(m, s); X0 = G.load(fd, pref, blocks); X = X0[HE]; k = {"1": 1, "2": 2}.get(rep[-1], 0) if len(blocks) == 1 and rep != "cat" else 0; rng = np.random.default_rng([91, s]); o = dict(model=m, seed=s, pref=pref, rep=rep, k=k, truth=truth(X, k, rng)); q = oneway(X0[TE], YT[:, 0]); o["test200"] = om(pos(q[0]), q[1])
    if rep in ("h1", "h2") or rep in ("four heads", "h1h2"):
        o["controls"] = {n: {a: b for a, b in truth(f(X0)[HE], k, rng).items() if not a.startswith("spec")} for n, f in TR.items()}
    if k and m in ("P", "A1", "54E") and (m, s, k) in CTX:
        D, Q = CTX[m, s, k]; o["est"], o["q"] = {}, Q
        for nm, L in D.items():
            if rep[0] != "h" and nm != ("learned", 128): continue      # noqa: E701
            R = [overlaps(X[i], ops) for i, ops in L]; o["est"][nm] = {e: np.array([r[e] for r in R]) for e in R[0]}
        if rep[0] == "h":      # kernel of 54E: median distance at the centroid, as in training
            c = G.load(fd, "C", blocks)[G.SP["train"]]; d = 2 - 2 * c @ c.T; med = float(np.median(d[np.triu_indices(len(c), 1)])); n = 3000; J = np.eye(n) - 1 / n; P = groups(YH[:, 0]) - 1 / n; u = 14 / (n - 15); K = combo(X, med); o["rkhs truth"] = om_k(K, P - u * (J - P), (1 + u) * (J - P)); o["rkhs"] = {}
            for nm in (("learned", 128), ("oracle", 128)):
                R = [{e: om_k(combo(X[i], med), *ops[e]) for e in ("graph", "projection", "projection corrected")} for i, ops in D[nm]]; o["rkhs"][nm] = {e: np.array([r[e] for r in R]) for e in R[0]}
    return o


def test():
    """estimators against known operators, the closed formulas, and the neighbours of the trainer"""
    g = np.random.default_rng(0); p = 40; m = g.normal(size=(15, p)) * np.linspace(1, .05, p); m -= m.mean(0); Dm = g.normal(size=(10, p)) * .4; Dm -= Dm.mean(0); L = g.normal(size=(p, p)) * .15; B, W = m.T @ m / 15, Dm.T @ Dm / 10 + L @ L.T; y = YH; r = []
    for _ in range(30): X = m[y[:, 0]] + Dm[y[:, 1]] + g.normal(size=(3000, p)) @ L.T; S = effects(X); r.append([om(pos(S["S"]), sum(v for n, v in S.items() if n != "S")), np.trace(S["S"]), np.trace(S["D"]), np.trace(S["SD"])])      # noqa: E701,E702
    r = np.array(r); t = [om(B, W), np.trace(B), np.trace(Dm.T @ Dm / 10), 0]; print("truth", np.round(t, 4), "estimated", r.mean(0).round(4), "sd", r.std(0).round(4)); assert (abs(r.mean(0) - t) < 4 * r.std(0) / 30 ** .5 + .004).all()
    B, W = pos(B), pos(W); h = []      # Haar reference
    for _ in range(4000): Q = np.linalg.qr(g.normal(size=(p, p)))[0]; h.append(om(Q @ B @ Q.T, W))      # noqa: E701,E702
    print("random rotation: formula", round(np.sqrt(pr(B) * pr(W)) / p, 4), "simulated", round(np.mean(h), 4)); assert abs(np.mean(h) - np.sqrt(pr(B) * pr(W)) / p) < .004
    X = X[:128]; i = y[:128, 0]; n = 128; P = neighbours(g.normal(size=(n, 8)) + 3 * np.eye(15)[i][:, :8]); print("effective neighbours", (1 / (P ** 2).sum(1)).min().round(3), (1 / (P ** 2).sum(1)).max().round(3), "target", 127 / 16)
    ops, q = operators(P, g); O = overlaps(X, ops); Z = X - X.mean(0); V = (Z ** 2).sum(1).mean() - (Z @ Z.T * (1 - np.eye(n))).sum() / n / (n - 1); w = (Z ** 2).sum(1).mean() - (P * (Z @ Z.T)).sum() / n; print("traces of graph", np.round(O["graph"][1:], 6), "scalar B, W", round(V - w, 6), round(w, 6)); assert abs(O["graph"][2] - w) < 1e-9 and abs(O["graph"][1] - V + w) < 1e-9
    K = X @ X.T
    for e in ("graph", "projection"): assert abs(om_k(K, *[(np.eye(n) - 1 / n) @ b @ (np.eye(n) - 1 / n) for b in ops[e]])[0] - O[e][0]) < 1e-8, e      # noqa: E701
    C = Z.T @ Z / n; assert np.allclose(sum(sym(Z.T @ b @ Z) for b in ops["projection"]) / n, C); print("directions kept by the projector", q, "| sums to V; kernel version equals the linear one. TEST PASSED")


def jobs():
    J = []
    for m in ("P", "A1", "54E", "FactorCL", "CoMM"):
        for s in G_SEEDS:
            fs = set(os.listdir(G.where(m, s))); rp = G.STEER if m in ("P", "A1", "54E") else G.OTHER; pf = sorted({f.split("__")[0] for f in fs if f.endswith(".npy")}); J += [(m, s, p, r, b) for p in pf for r, b in rp.items() if all(f"{p}__{x}.npy" in fs for x in b)]
    return J


G_SEEDS = (42, 43, 44)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=20); ap.add_argument("--only", default=""); ap.add_argument("--test", action="store_true"); a = ap.parse_args(); t0 = time.time()
    if a.test: test(); sys.exit()      # noqa: E701,E702
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True); JB = [j for j in jobs() if not a.only or f"{j[0]}_s{j[1]}" == a.only]; print(len(JB), "outputs", flush=True)
    for m, s in sorted({j[:2] for j in JB}):
        CTX.clear(); J = [j for j in JB if j[:2] == (m, s)]
        if m in ("P", "A1", "54E"):
            with Pool(2) as p: R = p.starmap(setups, [(G.where(m, s), k, s) for k in (1, 2)])      # noqa: E701
            for k in (1, 2): CTX[m, s, k] = R[k - 1]      # noqa: E701
        with Pool(a.jobs) as p: R = p.map(one, J, chunksize=1)      # inherits CTX      # noqa: E701
        pickle.dump(R, open(os.path.join(OUT, f"{m}_s{s}.pkl"), "wb")); q = [r for r in R if r["pref"] == "C" and r["rep"] in ("h1", "h2", "m1")]; print(f"{time.time() - t0:.0f} s", m, s, len(R), "| centroid omega", [(r["rep"], round(r["truth"]["omega"], 3)) for r in q], flush=True)
    print("DONE", f"{time.time() - t0:.0f} s")
