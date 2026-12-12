"""Exp16 design study: motion trajectories as U1 -- TRAJECTORY-LEVEL simulation only (coordinates, no video, no
training). Used to choose the class definitions and to measure shortcut risks before any dataset is built.

Three class families, 10 classes each, T = 16 frames on a 128 x 128 canvas (object centre coordinates, pixels):
  orig  the spec's initial list: line, circle, ellipse, zigzag, sinusoid, spiral, figure-eight, bounce (one wall
        reflection), square, triangle -- kept to measure the suspected confusions
  path  refined PATH-GEOMETRY classes (where the object goes): line, ping-pong, circle loop, spiral, figure-eight,
        smooth wave, zigzag, square loop, triangle loop, looping drift (prolate cycloid); constant speed along the
        path; scale = trajectory extent
  dyn   DYNAMICS classes (how the object moves): the path is a random gently curved stroke shared by every class; the
        class is the speed profile along it -- constant, accelerating, decelerating, ease in-out, fast-slow-fast,
        stop-and-go, oscillating speed, go-and-return, sudden speed-up, shuttle (two reversals); distance travelled
        per clip matched across classes
Nuisances (every family, class-independent): rotation 0-360 deg, mirror, start phase, playback direction (path family;
NOT dyn, where reversal changes accelerate <-> decelerate), extent / distance, position on the canvas (whole
trajectory kept >= 16 px from the border), family-specific shape parameters.

Probe families (logistic regression on standardised features; MLP for the two strongest order-free / order-aware sets;
train 2400 / val 600 for C / test 3000, chance 10 %):
  single-frame      first frame, last frame, one random frame (x, y)                                   -> must be chance
  order-free        mean position, bounding box, 8x8 and 16x16 occupancy maps, point-set shape
                    (rotation / translation-invariant pairwise-distance histogram) -- these are what a model that
                    ignores frame ORDER (mean-pooled frames, a long-exposure image) can use
  kinematic         path length, speed mean / sd, acceleration statistics, Fourier magnitudes of x, y, x+iy
  oracle            ordered speed + turning-angle sequences (rotation-invariant), and the same after shuffling
                    frames (the shuffled-frame control)

    python3 steer_v2/exp16_motion_u1/trajectories.py
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
from lib.paths import out_dir  # noqa: E402

T, CANVAS, MARGIN = 16, 128.0, 16.0
NAMES = {
    "orig": ["line", "circle", "ellipse", "zigzag", "sinusoid", "spiral", "figure-eight", "bounce", "square", "triangle"],
    "path": ["line", "ping-pong", "circle loop", "spiral", "figure-eight", "smooth wave", "zigzag", "square loop",
             "triangle loop", "looping drift"],
    "dyn": ["constant", "accelerating", "decelerating", "ease in-out", "fast-slow-fast", "stop-and-go",
            "oscillating speed", "go-and-return", "sudden speed-up", "shuttle"],
}


def tri(z):
    z = np.mod(z, 2.0)
    return np.where(z < 1, z, 2 - z)


def poly_perim(V, s):
    """point at fraction s (may exceed 1: further loops) along the closed polygon V."""
    V = np.asarray(V, float); E = np.roll(V, -1, 0) - V; L = np.linalg.norm(E, axis=1); C = np.concatenate([[0], np.cumsum(L)])
    d = np.mod(s, 1.0) * C[-1]
    k = np.clip(np.searchsorted(C, d, side="right") - 1, 0, len(V) - 1)
    return V[k] + E[k] * ((d - C[k]) / L[k])[:, None]


def resample(P, n=T):
    """constant speed: n points equally spaced in arc length along the ordered dense curve P."""
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], 1)


def canon(fam, c, rng, M=3000):
    u = np.linspace(0, 1, M)
    if fam in ("orig", "path"):
        name = NAMES[fam][c]
        if name == "line":
            P = np.stack([u, 0 * u], 1)
        elif name == "ping-pong":
            k = rng.integers(1, 3); ph = rng.uniform(0, 1)
            P = np.stack([tri(u * (k + 1) + ph), 0 * u], 1)
        elif name in ("circle", "circle loop"):
            n = rng.uniform(1.0, 1.25); th = rng.uniform(0, 2 * np.pi) + 2 * np.pi * n * u
            P = np.stack([np.cos(th), np.sin(th)], 1)
        elif name == "ellipse":
            n = rng.uniform(1.0, 1.25); th = rng.uniform(0, 2 * np.pi) + 2 * np.pi * n * u
            P = np.stack([np.cos(th), rng.uniform(0.5, 0.77) * np.sin(th)], 1)
        elif name == "spiral":
            n = rng.uniform(1.25, 1.75); r0 = rng.uniform(0.2, 0.35); th = 2 * np.pi * n * u
            r = r0 + (1 - r0) * u
            P = np.stack([r * np.cos(th), r * np.sin(th)], 1)
        elif name == "figure-eight":
            th = rng.uniform(0, 2 * np.pi) + 2 * np.pi * u
            P = np.stack([np.sin(th), rng.uniform(0.4, 0.6) * np.sin(2 * th)], 1)
        elif name in ("sinusoid", "smooth wave", "zigzag"):
            n = rng.uniform(1.5, 2.5); r = rng.uniform(0.15, 0.3); ph = rng.uniform(0, 1)
            x = u * n
            y = np.sin(2 * np.pi * (x + ph)) if name != "zigzag" else 2 * tri(2 * (x + ph)) - 1
            P = np.stack([x, r * y], 1)
        elif name == "bounce":
            a = rng.uniform(np.pi / 8, 3 * np.pi / 8); tb = rng.uniform(0.3, 0.7)
            d = np.stack([np.cos(a), np.sin(a)])
            P = np.where(u[:, None] < tb, u[:, None] * d, tb * d + (u[:, None] - tb) * np.array([d[0], -d[1]]))
        elif name in ("square", "square loop", "triangle", "triangle loop"):
            V = [(0, 0), (1, 0), (1, 1), (0, 1)] if "square" in name else [(0, 0), (1, 0), (0.5, np.sqrt(3) / 2)]
            P = poly_perim(V, rng.uniform(0, 1) + u * rng.uniform(1.0, 1.15))
        elif name == "looping drift":
            m = rng.uniform(2.0, 3.0); q = rng.uniform(1.8, 2.5); th = 2 * np.pi * m * u
            P = np.stack([th - q * np.sin(th), -q * np.cos(th)], 1)
        else:
            raise ValueError(name)
        Q = resample(P)
        if rng.uniform() < 0.5:
            Q = Q[::-1]
        return Q, None
    # dyn: random gently curved stroke (total turning -90..90 deg), arc position s(t) from the class speed profile
    t = np.linspace(0, 1, T)
    turn = rng.uniform(-np.pi / 2, np.pi / 2)
    head = turn * (u - 0.5) + rng.uniform(-0.3, 0.3) * np.sin(2 * np.pi * u)
    P = np.cumsum(np.stack([np.cos(head), np.sin(head)], 1), 0) / M
    if c == 0:
        s = t
    elif c in (1, 2):
        p = rng.uniform(1.8, 2.5); s = t ** p if c == 1 else 1 - (1 - t) ** p
    elif c in (3, 4):
        a = rng.uniform(0.7, 0.95); s = t - (1 if c == 3 else -1) * a * np.sin(2 * np.pi * t) / (2 * np.pi)
    elif c == 5:
        v = np.ones(T - 1)
        for lo, hi in ((0.2, 0.4), (0.6, 0.8)):
            k0 = int(rng.uniform(lo, hi) * (T - 1)); v[k0:k0 + rng.integers(2, 4)] = 0
        s = np.concatenate([[0], np.cumsum(v)])
    elif c == 6:
        a = rng.uniform(0.7, 0.95); k = rng.uniform(2.5, 3.5); ph = rng.uniform(0, 2 * np.pi)
        v = 1 + a * np.sin(2 * np.pi * k * t[:-1] + ph); s = np.concatenate([[0], np.cumsum(v)])
    elif c == 7:
        tr = rng.uniform(0.45, 0.6); s = np.where(t < tr, t / tr, 1 - (t - tr) / tr)
    elif c == 8:
        ts = rng.uniform(0.35, 0.6); g = rng.uniform(2.5, 3.5)
        v = np.where(t[:-1] < ts, 1.0, g); s = np.concatenate([[0], np.cumsum(v)])
    else:
        ph = rng.uniform(0, 0.4); s = tri(3 * t + ph)
    s = (s - s.min()) / (s.max() - s.min())
    travelled = np.abs(np.diff(s)).sum()                        # fraction of the stroke covered, summed with reversals
    idx = np.clip((s * (len(P) - 1)).round().astype(int), 0, len(P) - 1)
    return P[idx], travelled


def place(fam, c, rng):
    Q, trav = canon(fam, c, rng)
    if rng.uniform() < 0.5:
        Q = Q * np.array([1, -1])
    a = rng.uniform(0, 2 * np.pi); Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    Q = (Q - Q.mean(0)) @ Rm.T
    if fam == "dyn":                                            # match distance travelled per clip: 40-80 px
        Q = Q * (rng.uniform(40, 80) / max(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum(), 1e-6))
    else:                                                       # extent (longest bbox side) 40-90 px
        Q = Q * (rng.uniform(40, 90) / max(np.ptp(Q, 0).max(), 1e-6))
    lo, hi = Q.min(0), Q.max(0)
    span = CANVAS - 2 * MARGIN - (hi - lo)
    if (span < 0).any():                                        # too large for the canvas: shrink
        Q = Q * ((CANVAS - 2 * MARGIN) / (hi - lo).max()); lo, hi = Q.min(0), Q.max(0); span = CANVAS - 2 * MARGIN - (hi - lo)
    return Q - lo + MARGIN + rng.uniform(0, 1, 2) * np.maximum(span, 0)


def feats(X, rng):
    """X (n, T, 2) -> dict of feature families."""
    n = len(X)
    V = np.diff(X, axis=1); sp = np.linalg.norm(V, axis=2); A = np.diff(V, axis=1); ac = np.linalg.norm(A, axis=2)
    head = np.arctan2(V[..., 1], V[..., 0]); turn = np.angle(np.exp(1j * np.diff(head, axis=1))) * (sp[:, 1:] > 0.3) * (sp[:, :-1] > 0.3)
    F = {}
    F["single: first frame"] = X[:, 0]
    F["single: last frame"] = X[:, -1]
    F["single: random frame"] = X[np.arange(n), rng.integers(0, T, n)]
    F["order-free: mean position"] = X.mean(1)
    w, h = np.ptp(X[..., 0], 1), np.ptp(X[..., 1], 1)
    F["order-free: bounding box"] = np.stack([w, h, w * h, np.maximum(w, h) / np.maximum(np.minimum(w, h), 1), np.hypot(w, h)], 1)
    for k in (8, 16):
        H = np.zeros((n, k, k))
        ij = np.clip((X / CANVAS * k).astype(int), 0, k - 1)
        for i in range(n):
            np.add.at(H[i], (ij[i, :, 0], ij[i, :, 1]), 1)
        F[f"order-free: occupancy {k}x{k}"] = H.reshape(n, -1)
    D = np.linalg.norm(X[:, :, None] - X[:, None], axis=3)
    iu = np.triu_indices(T, 1); d = D[:, iu[0], iu[1]]; dm = d.max(1, keepdims=True)
    F["order-free: point-set shape (pairwise distances)"] = np.concatenate(
        [np.stack([np.histogram(r, bins=20, range=(0, 1))[0] for r in d / dm]), dm, np.sort(d / dm, 1)[:, ::6]], 1)
    F["kinematic: path length + speed"] = np.stack([sp.sum(1), sp.mean(1), sp.std(1), sp.max(1), sp.min(1)], 1)
    F["kinematic: acceleration stats"] = np.stack([ac.mean(1), ac.std(1), ac.max(1), ac.mean(1) / np.maximum(sp.mean(1) ** 2, 1e-6)], 1)
    Xc = X - X.mean(1, keepdims=True)
    F["kinematic: Fourier |x|,|y|,|x+iy|"] = np.concatenate([np.abs(np.fft.fft(Xc[..., 0], axis=1))[:, 1:9], np.abs(np.fft.fft(Xc[..., 1], axis=1))[:, 1:9],
                                                             np.abs(np.fft.fft(Xc[..., 0] + 1j * Xc[..., 1], axis=1))[:, 1:16]], 1)
    F["oracle: ordered speed + turning sequence"] = np.concatenate([sp / np.maximum(sp.mean(1, keepdims=True), 1e-6), turn, np.abs(turn)], 1)
    perm = np.stack([rng.permutation(T) for _ in range(n)])
    Xs = X[np.arange(n)[:, None], perm]
    Vs = np.diff(Xs, axis=1); sps = np.linalg.norm(Vs, axis=2); hs = np.arctan2(Vs[..., 1], Vs[..., 0])
    ts = np.angle(np.exp(1j * np.diff(hs, axis=1)))
    F["oracle: same, frames shuffled"] = np.concatenate([sps / np.maximum(sps.mean(1, keepdims=True), 1e-6), ts, np.abs(ts)], 1)
    return F


def fit(Ftr, ytr, Fva, yva, Fte, yte, mlp=False):
    if mlp:
        m = make_pipeline(StandardScaler(), MLPClassifier((256, 256), max_iter=600, early_stopping=True, random_state=0)).fit(Ftr, ytr)
        return m.score(Fte, yte), m.predict(Fte)
    best = None
    for C in (0.01, 0.1, 1, 10):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Ftr, ytr)
        s = m.score(Fva, yva)
        if best is None or s > best[0]:
            best = (s, m)
    return best[1].score(Fte, yte), best[1].predict(Fte)


def sample(fam, n_per, seed):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(10), n_per); rng.shuffle(y)
    return np.stack([place(fam, c, rng) for c in y]), y


def main():
    out = out_dir("exp16", "trajectory_sim")
    res = {}
    for fam in ("orig", "path", "dyn"):
        (Xtr, ytr), (Xva, yva), (Xte, yte) = sample(fam, 240, 1), sample(fam, 60, 2), sample(fam, 300, 3)
        rng = np.random.default_rng(0)
        Ftr, Fva, Fte = feats(Xtr, rng), feats(Xva, rng), feats(Xte, rng)
        r = res[fam] = {}
        for k in Ftr:
            r[k] = fit(Ftr[k], ytr, Fva[k], yva, Fte[k], yte)[0] * 100
        for k in ("order-free: point-set shape (pairwise distances)", "oracle: ordered speed + turning sequence", "oracle: same, frames shuffled"):
            acc, pred = fit(Ftr[k], ytr, Fva[k], yva, Fte[k], yte, mlp=True)
            r[k + " [MLP]"] = acc * 100
            if k.startswith("oracle: ordered"):
                cm = confusion_matrix(yte, pred, normalize="true")
                off = [(NAMES[fam][i], NAMES[fam][j], cm[i, j]) for i in range(10) for j in range(10) if i != j and cm[i, j] >= 0.03]
                r["_confusions_oracle_mlp"] = sorted(off, key=lambda z: -z[2])
        print(fam, json.dumps({k: round(v, 1) for k, v in r.items() if not k.startswith("_")}, indent=0), flush=True)
        print(fam, "confusions:", [(a, b, round(c, 2)) for a, b, c in r["_confusions_oracle_mlp"]], flush=True)
        np.savez_compressed(out / f"traj_{fam}.npz", X=Xte[:600], y=yte[:600])
    json.dump(res, open(out / "trajectory_shortcuts.json", "w"), indent=1)
    print("->", out)


if __name__ == "__main__":
    main()
