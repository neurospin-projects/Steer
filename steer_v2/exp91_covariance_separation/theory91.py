"""Exp91: numerical check of every proposition and counterexample of the report.   python3 theory91.py   -> icml_outputs/exp91/theory.json"""
import json
import os

import cov91 as C
import numpy as np

g = np.random.default_rng(0); ip, om, pr, pos, sym = C.ip, C.om, C.pr, C.pos, C.sym; O = {}


def psd(p, r, s=1.): a = g.normal(size=(p, r)) * np.linspace(1, .1, r); return s * a @ a.T / r      # noqa: E302,E702
def root(S): w, V = np.linalg.eigh(S); return (V * np.sqrt(w.clip(0))) @ V.T      # noqa: E302,E702
def haar(p): q, r = np.linalg.qr(g.normal(size=(p, p))); return q * np.sign(np.diag(r))      # noqa: E302,E702


# 1. range, identity, zero and one
B, W = psd(12, 4), psd(12, 9); O["identity error"] = abs(ip(B, W) - (root(B) @ root(W)).__pow__(2).sum()); O["range"] = [min(om(psd(12, g.integers(1, 12)), psd(12, g.integers(1, 12))) for _ in range(2000)), max(om(psd(12, g.integers(1, 12)), psd(12, g.integers(1, 12))) for _ in range(2000))]
Q = haar(12); a, b = Q[:, :4], Q[:, 4:]; B0, W0 = a @ psd(4, 4) @ a.T, b @ psd(8, 8) @ b.T; O["orthogonal ranges"] = om(B0, W0); O["proportional"] = om(B, 3 * B); assert O["identity error"] < 1e-9 and O["range"][0] >= 0 and O["range"][1] <= 1 and O["orthogonal ranges"] < 1e-12 and abs(O["proportional"] - 1) < 1e-12
# 2. mean squared inner product of independent copies
m, n = g.normal(size=(200000, 12)) @ root(B), g.normal(size=(200000, 12)) @ root(W); O["pairs"] = [float(((m * n).sum(1) ** 2).mean()), ip(B, W)]; assert abs(O["pairs"][0] / O["pairs"][1] - 1) < .03
# 3. floor when W has full rank
e = []
for _ in range(500): B, W = psd(10, 3), psd(10, 10) + .05 * np.eye(10); e.append(om(B, W) - np.linalg.eigvalsh(W)[0] / np.linalg.norm(W) * np.trace(B) / np.linalg.norm(B))      # noqa: E701,E702
O["floor: smallest margin"] = float(min(e)); assert min(e) >= 0
# 4. counterexamples
n = 400000; s, u = g.normal(size=n), g.normal(size=n); sg = g.choice([-1, 1], n); sl = g.integers(1, 4, n).astype(float); H = np.stack([sl, sl * sg], 1); cb = np.cov(np.stack([sl, 0 * sl]), bias=True); cw = np.diag([0, (sl ** 2).mean()]); O["orthogonal, not independent"] = dict(omega=om(cb, cw), corr_abs=float(np.corrcoef(abs(H[:, 1]), sl)[0, 1]))      # second coordinate tells S exactly through its size
t = np.radians(20); A = np.array([[1, np.cos(t)], [0, np.sin(t)]]); B, W = np.outer(A[:, 0], A[:, 0]), np.outer(A[:, 1], A[:, 1]); iA = np.linalg.inv(A); O["independent factors, overlapping"] = dict(omega=om(B, W), after_linear_map=om(iA @ B @ iA.T, iA @ W @ iA.T))      # same linear probes, overlap .88 -> 0
v = np.array([0, 1.]); O["orthogonal, private factor mixed with nuisance"] = dict(omega=om(np.diag([1., 0]), np.diag([0, 1 + 25.])), explained_private=1 / 26)
S = psd(8, 8) + .1 * np.eye(8); Bw = psd(8, 2, .5); L = np.linalg.inv(root(S + Bw)); bb = L @ Bw @ L; ev = np.linalg.eigvalsh(bb).clip(0, 1); O["whitened"] = [om(bb, np.eye(8) - bb), float((ev * (1 - ev)).sum() / np.sqrt((ev ** 2).sum() * ((1 - ev) ** 2).sum()))]; assert abs(np.diff(O["whitened"])[0]) < 1e-9
# 5. cross term: zero for every H exactly when 2 J P J - J is orthogonal on centred vectors
n = 20; J = np.eye(n) - 1 / n


def cross(P):      # largest operator: C(H) = H'[M + M' - 2 M'M] H / n with M = J P J
    M = J @ P @ J; return float(np.linalg.norm(M + M.T - 2 * M.T @ M))


y = np.arange(n) % 4; D = np.eye(4)[y]; G_ = D @ np.diag(1 / D.sum(0)) @ D.T; U = np.linalg.svd(J)[0][:, :n - 1]; R = U @ haar(n - 1) @ U.T; O["cross term"] = dict(projection=cross(G_), rotation=cross((J + R) / 2), neighbours=cross(C.neighbours(g.normal(size=(n, 5)), .3))); assert O["cross term"]["projection"] < 1e-10 and O["cross term"]["rotation"] < 1e-10 and O["cross term"]["neighbours"] > .1
# 6. bias of the projection estimator
p, n, a = 30, 120, 15; W = psd(p, p) / 5; rw = root(W); y = np.arange(n) % a; Q = C.groups(y) - 1 / n; J = np.eye(n) - 1 / n; rows = []
for s in (0., .1, .3, 1.):
    mu = g.normal(size=(a, p)) * s * .3; mu -= mu.mean(0); B = mu.T @ mu / a; N = []
    for _ in range(3000): H = mu[y] + g.normal(size=(n, p)) @ rw; Bh, Wh = H.T @ Q @ H / n, H.T @ (J - Q) @ H / n; N.append([ip(Bh, Wh), np.trace(Bh), om(Bh, Wh), om(pos(Bh - 14 / (n - 15) * Wh), Wh)])      # noqa: E701,E702
    q = 14; f = (n - 1 - q) / n * (ip(B, W) + q / n * ip(W, W)); N = np.mean(N, 0); rows.append(dict(trB=float(np.trace(B)), numerator=[float(N[0]), f], trace=[float(N[1]), float(np.trace(B) + q / n * np.trace(W))], true=om(B, W) if s else None, estimated=float(N[2]), corrected=float(N[3]))); assert abs(N[0] / f - 1) < .03
O["bias"] = rows
# 7. wrong neighbours create overlap: B' = kappa B, W' = W + (1 - kappa) B
p, n = 30, 3000; mu = g.normal(size=(15, p)); mu -= mu.mean(0); mu *= .5; W = psd(p, p); H = mu[np.arange(n) % 15] + g.normal(size=(n, p)) @ root(W); H -= H.mean(0); y = np.arange(n) % 15; P0 = C.norm(C.same(y)); B, W_ = C.oneway(H, y); rows = []
for d in (0., .2, .5, .8):
    P = (1 - d) * P0 + d * (1 - np.eye(n)) / (n - 1); o = C.overlaps(H, C.operators(P, g, ())[0] if False else {"graph": (sym(P) - (1 - np.eye(n)) / (n - 1), np.eye(n) - sym(P))}); k = 1 - d; rows.append(dict(wrong=d, estimated=float(o["graph"][0]), formula=om(k * B, W_ + (1 - k) * B)))
O["wrong neighbours"] = rows; assert max(abs(r["estimated"] - r["formula"]) for r in rows) < .01
# 8. gradient: zero at both ends, bounded by the root of the value; eps makes collapse pay
th = np.linspace(0, np.pi / 2, 91); O["two lines"] = dict(value=[float(np.cos(x) ** 2) for x in th[::15]], slope=[float(abs(np.sin(2 * x))) for x in th[::15]])
B, W = psd(10, 3), psd(10, 6); O["collapse"] = {f"eps {e:g}": [om(c * B, W, e) for c in (1, .1, .01, 1e-4)] for e in (0., 1e-3, 1e-1)}
R = []      # fixed alignment with a random basis, falling rank
for r in (20, 10, 5, 2, 1): R.append((r, float(np.mean([om((lambda q: q[:, :r] @ q[:, :r].T)(haar(40)), (lambda q: q[:, :r] @ q[:, :r].T)(haar(40))) for _ in range(300)])), r / 40))      # noqa: E701
O["rank"] = R; os.makedirs(os.path.join(C.G.IO, "exp91"), exist_ok=True); json.dump(O, open(os.path.join(C.G.IO, "exp91", "theory.json"), "w"), indent=1, default=float); print(json.dumps(O, default=lambda x: round(float(x), 4))[:3500]); print("ALL CHECKS PASSED")
