"""Exp89: numerical checks of the propositions and counterexamples of the report.   python3 theory89.py -> icml_outputs/exp89/theory.json"""
import json
import os

[os.environ.setdefault(k, "4") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")]
import numpy as np                                                  # noqa: E402
from scipy.stats import norm                                        # noqa: E402

g = np.random.default_rng(89); o = {}; D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "exp89")
orth = lambda M: np.linalg.qr(M)[0]; ov = lambda A, B: float(((orth(A).T @ orth(B)) ** 2).sum() / min(A.shape[1], B.shape[1]))      # noqa: E731

# Proposition 1: gradient flow of the penalty B/V at a unique vertex, free linear loadings, isotropic codes
p, kS, kU, kE = 60, 9, 9, 40; S, U, E = (g.normal(size=(p, k)) * s / p ** .5 for k, s in ((kS, .33), (kU, .12), (kE, .1))); U = U + .35 * S; A0 = [S.copy(), U.copy(), E.copy()]; q = lambda M: float((M ** 2).sum()); tr = []      # noqa: E731
for t in range(4001):
    b, u, e = q(S), q(U), q(E); V = b + u + e
    if t % 400 == 0: tr.append(dict(t=t, B=b, V_U=u, V_E=e, V=V, overlap=ov(S, U)))      # noqa: E701
    dS, dR = 2 * (V - b) / V ** 2, -2 * b / V ** 2; S, U, E = S - 2e-5 * 20 * dS * S, U - 2e-5 * 20 * dR * U, E - 2e-5 * 20 * dR * E
r = tr[-1]; o["flow"] = tr; fin = [float((M * N).sum() / np.sqrt(q(M) * q(N))) for M, N in zip((S, U, E), A0)]; print("P1  B %.4f -> %.4f | V_U/V_E %.4f -> %.4f | V %.4f -> %.4f | overlap %.5f -> %.5f | cosine with the initial loadings %s" % (tr[0]["B"], r["B"], tr[0]["V_U"] / tr[0]["V_E"], r["V_U"] / r["V_E"], tr[0]["V"], r["V"], tr[0]["overlap"], r["overlap"], np.round(fin, 6)))
assert abs(r["overlap"] - tr[0]["overlap"]) < 1e-6 and abs(r["V"] / tr[0]["V"] - 1) < 5e-3 and min(fin) > 1 - 1e-9 and r["B"] < .5 * tr[0]["B"] and abs(r["V_U"] / r["V_E"] - tr[0]["V_U"] / tr[0]["V_E"]) < 1e-9


def snr(d, N, m): i = 0 if np.isinf(m) else 1 / m; return float(d @ d / (2 * np.sqrt((1 + i) * d @ N @ d + (2 * i + i * i) * (N * N).sum())))      # noqa: E702


def nearest_mean(d, N, m, n=200000):
    """two Gaussian classes, m labels each, new labelled sample for every query"""
    L = np.linalg.cholesky(N + 1e-12 * np.eye(len(d))); z = lambda s: g.normal(size=(n, len(d))) @ L.T * s; x, a = z(1), z(m ** -.5); b = z(m ** -.5) - d; return float((((x - b) ** 2).sum(1) > ((x - a) ** 2).sum(1)).mean())      # noqa: E731,E702


# Propositions 2 and 3: competing factor of amplitude t, orthogonal to the target or not
Q = orth(g.normal(size=(p, p))); R = Q @ np.diag(np.linspace(.02, .06, p)) @ Q.T; d = .9 * Q[:, 0]; o["fewlabel"] = []
for al, nm in ((0., "orthogonal"), (.5, "overlapping")):
    C = Q[:, 1:10].copy(); C[:, 0] = al ** .5 * Q[:, 0] + (1 - al) ** .5 * Q[:, 1]
    for t in (1., .7, .4, 0.):
        N = t * t * .35 * C @ C.T + R; c = dict(case=nm, t=t, fisher=float(d @ np.linalg.solve(N, d)) ** .5)
        for m in (1, 8, 160): c[f"snr{m}"] = snr(d, N, m); c[f"accuracy{m}"] = nearest_mean(d, N, m, 60000); c[f"formula{m}"] = float(norm.cdf(snr(d, N, m)))      # noqa: E701,E702
        o["fewlabel"].append(c)
    T = [c for c in o["fewlabel"] if c["case"] == nm]; print("P2/3", nm, [{k: round(v, 3) for k, v in c.items() if k != "case"} for c in (T[0], T[-1])]); assert all(a["snr8"] < b["snr8"] for a, b in zip(T, T[1:])) and (abs(T[0]["fisher"] - T[-1]["fisher"]) < 1e-9 if al == 0 else T[-1]["fisher"] > 1.02 * T[0]["fisher"]); assert max(abs(c[f"accuracy{m}"] - c[f"formula{m}"]) for c in T for m in (1, 8, 160)) < .03

# Corollary: limit of the gain, residual-limited target
N1 = .35 * Q[:, 1:10] @ Q[:, 1:10].T; o["limit"] = [dict(residual=x, gain=snr(d, x * R, 8) / snr(d, N1 + x * R, 8)) for x in (.1, 1, 10, 100)]; print("limit of the gain of complete suppression, residual x0.1, 1, 10, 100:", [round(c["gain"], 3) for c in o["limit"]])

# Counterexamples
n = 200000; s, u = g.choice([-1., 1.], n), g.choice([-1., 1.], n); ce = {}
def lin(X, y): X = np.c_[X, np.ones(len(X))]; w = np.linalg.lstsq(X[::2], y[::2], rcond=None)[0]; return float((np.sign(X[1::2] @ w) == y[1::2]).mean())      # noqa: E302,E702
def quad(X, y): return lin(np.c_[X, X[:, :1] * X[:, 1:2]], y)      # noqa: E302
e = lambda k, v: v * g.normal(size=(n, k))      # noqa: E731
X = lambda a: np.c_[a * s, s * u] + e(2, .3); ce["interaction: U read through S"] = {f"S amplitude {a}": dict(linear=lin(X(a), u), with_product=quad(X(a), u)) for a in (1., .3, 0.)}      # noqa: E731
v = np.where(g.random(n) < .9, s, -s); ce["dependent factors (agreement 0.9)"] = {f"B removed {a}": dict(linear=lin(np.c_[(1 - a) * np.c_[s, .8 * s] + np.c_[np.zeros(n), v - .8 * s]] + e(2, .5), v)) for a in (0., 1.)}
def proto(X, y, m=4):      # noqa: E302
    r = []
    for _ in range(300): i = [g.choice(np.flatnonzero(y == c)[:50000], m, False) for c in (-1, 1)]; a, b = (X[j].mean(0) for j in i); q = g.integers(0, n, 400); r.append((np.sign(((X[q] - a) ** 2).sum(1) - ((X[q] - b) ** 2).sum(1)) == y[q]).mean())      # noqa: E701,E702
    return float(np.mean(r))


Z = lambda a: np.c_[a * s * 2, .5 * u] + e(2, .1); st = lambda X: X / X.std(0); ce["standardised probe, separate coordinates"] = {f"S amplitude {a}": dict(raw=proto(Z(a), u), standardised=proto(st(Z(a)), u)) for a in (1., .3)}      # noqa: E731
M = orth(g.normal(size=(2, 2))); ce["standardised probe, mixed coordinates"] = {f"S amplitude {a}": dict(raw=proto(Z(a) @ M, u), standardised=proto(st(Z(a) @ M), u)) for a in (1., .3)}
o["counterexamples"] = ce; [print(k, {a: {x: round(y, 3) for x, y in b.items()} for a, b in v.items()}) for k, v in ce.items()]; os.makedirs(D, exist_ok=True); json.dump(o, open(os.path.join(D, "theory.json"), "w"), indent=1); print("DONE")
