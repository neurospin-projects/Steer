"""Three candidate M1 deformation families (U1), applied to the 15 base contours (R).

A shape is a closed polygon P (N x 2, canvas units: the 64-px canvas of the original
renderer = 1.0), counter-clockwise, centred on its centroid. rho = sqrt(area / pi).

    A  contour    normal displacement d(s) of the outline, s = arclength fraction
    B  field      smooth non-rigid displacement field D(x) applied to the plane
    C  landmark   8 landmarks at equal arclength from a random start, displaced by a
                  coordinated pattern, plane warped by a thin-plate spline through them

Every class is defined by a pattern that is independent of where on the outline it
sits (random start/centre), of its orientation (random field axis) and of handedness
(random mirror sign), so translation, rotation, size and horizontal flip are nuisance.
Size is removed afterwards in generate.py: every image is rescaled to an area drawn
independently of U1.
"""
import os

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom
from skimage.measure import find_contours

HERE = os.path.dirname(os.path.abspath(__file__))
MASKS = np.load(os.path.join(HERE, "..", "exp03_texture_redesign", "shape_masks_tri15.npz"))["masks"]
N_PTS, UP = 400, 8                      # contour points; mask upsampling for contour extraction
N_CLASSES = 10

A_NAMES = ["narrow bulge", "narrow dent", "two bulges", "two dents", "bulge + opposite dent",
           "local ripple", "broad skewed bulge", "flat truncation", "3-4 lobes", "fine ripple"]
B_NAMES = ["bend", "local expansion", "local contraction", "off-centre twist", "sinusoidal wave",
           "opposing pushes", "taper", "waist pinch", "step shear", "bend + twist"]
C_NAMES = ["single pull", "single push", "adjacent pair pull", "opposite pair push",
           "opposite pair pull", "alternating 4-fold", "pull + opposite push", "peak (converge + pull)",
           "three pulls", "adjacent pull + push"]


# ---------------------------------------------------------------- polygon utilities
def area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def resample(P, n=N_PTS):
    Q = np.vstack([P, P[:1]])
    seg = np.hypot(*np.diff(Q, axis=0).T)
    t = np.concatenate([[0], np.cumsum(seg)])
    u = np.linspace(0, t[-1], n, endpoint=False)
    return np.stack([np.interp(u, t, Q[:, 0]), np.interp(u, t, Q[:, 1])], 1)


def normals(P, win=6):
    """Outward unit normals of a CCW polygon (y up), tangent = central difference over +-win."""
    T = np.roll(P, -win, 0) - np.roll(P, win, 0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    return np.stack([T[:, 1], -T[:, 0]], 1), T


def simple(P):
    """True if the closed polygon has no self-intersection (and no fold)."""
    A, B = P, np.roll(P, -1, 0)
    n = len(P)

    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    i, j = np.triu_indices(n, 2)
    keep = ~((i == 0) & (j == n - 1))
    i, j = i[keep], j[keep]
    o1 = orient(A[i], B[i], A[j]); o2 = orient(A[i], B[i], B[j])
    o3 = orient(A[j], B[j], A[i]); o4 = orient(A[j], B[j], B[i])
    return not np.any((o1 * o2 < 0) & (o3 * o4 < 0))


def circ(s, c):
    d = np.mod(s - c + 0.5, 1.0) - 0.5
    return d


def bump(s, c, w):
    return np.exp(-0.5 * (circ(s, c) / w) ** 2)


# ---------------------------------------------------------------- base contours (R)
def _base(R):
    m = zoom(MASKS[R].astype(np.float64), UP, order=1)
    m = gaussian_filter(m, 0.5 * UP)
    c = max(find_contours(np.pad(m, 2), 0.5), key=len) - 2          # (row, col)
    P = np.stack([c[:, 1], -c[:, 0]], 1) / (64 * UP)                   # x right, y up, canvas units
    if area(P) < 0:
        P = P[::-1]
    P = resample(P)
    k = np.exp(-0.5 * (np.arange(-9, 10) / 3.0) ** 2); k /= k.sum()       # remove the 64-px staircase
    P = np.stack([np.convolve(np.r_[P[-9:, i], P[:, i], P[:9, i]], k, "valid") for i in range(2)], 1)
    return P - centroid(P)


def centroid(P):
    x, y = P[:, 0], P[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = cr.sum() / 2
    return np.array([((x + np.roll(x, -1)) * cr).sum(), ((y + np.roll(y, -1)) * cr).sum()]) / (6 * a)


BASE = [_base(R) for R in range(len(MASKS))]


def thickness(P, Nn):
    """Distance from each outline point to the opposite side along the inward normal."""
    n = 512
    lo, hi = P.min(0) - 0.05, P.max(0) + 0.05
    sc = (n - 1) / (hi - lo).max()
    from skimage.draw import polygon as fill
    M = np.zeros((n, n), bool)
    rr, cc = fill((P[:, 1] - lo[1]) * sc, (P[:, 0] - lo[0]) * sc, M.shape)
    M[rr, cc] = True
    out = np.zeros(len(P))
    deltas = np.linspace(0.004, 1.0, 250)
    for k in range(len(P)):
        q = (P[k][None] - deltas[:, None] * Nn[k][None] - lo) * sc
        ix = np.clip(np.round(q).astype(int), 0, n - 1)
        inside = M[ix[:, 1], ix[:, 0]]
        first_out = np.argmax(~inside[3:]) + 3 if (~inside[3:]).any() else len(deltas) - 1
        out[k] = deltas[first_out]
    return out


_THICK = {}


def thick(R):
    if R not in _THICK:
        P = BASE[R]
        _THICK[R] = thickness(P, normals(P)[0])
    return _THICK[R]


# ---------------------------------------------------------------- candidate A: contour
def gen_A(U1, R, rng):
    P = BASE[R]
    Nn, _ = normals(P)
    rho = np.sqrt(area(P) / np.pi)
    s = np.arange(len(P)) / len(P)
    c = rng.uniform()
    sgn = rng.choice([-1, 1])                               # handedness (flip nuisance)
    p = {"c": c, "hand": sgn}
    T = thick(R)

    def dent(d):                                             # inward part limited by local thickness
        neg = d < 0
        if neg.any():
            lim = 0.4 * T
            f = np.min(np.where(neg, lim / np.maximum(-d, 1e-9), np.inf))
            d = np.where(neg, d * min(1.0, f), d)
        return d

    if U1 in (0, 1):
        a, w = rng.uniform(0.28, 0.38) * rho, rng.uniform(0.03, 0.045)
        d = (1 if U1 == 0 else -1) * a * bump(s, c, w)
        p.update(a=a / rho, w=w)
    elif U1 in (2, 3):
        a, w, D = rng.uniform(0.25, 0.33) * rho, rng.uniform(0.03, 0.04), rng.uniform(0.25, 0.5)
        d = (1 if U1 == 2 else -1) * a * (bump(s, c, w) + bump(s, c + D, w))
        p.update(a=a / rho, w=w, sep=D)
    elif U1 == 4:
        a, w, D = rng.uniform(0.28, 0.36) * rho, rng.uniform(0.03, 0.045), rng.uniform(0.4, 0.6)
        d = a * (bump(s, c, w) - bump(s, c + D, w))
        p.update(a=a / rho, w=w, sep=D)
    elif U1 == 5:
        a, lam = rng.uniform(0.15, 0.19) * rho, rng.uniform(0.095, 0.115)
        d = a * np.sin(2 * np.pi * circ(s, c) / lam * sgn) * bump(s, c, 0.9 * lam)
        p.update(a=a / rho, lam=lam)
    elif U1 == 6:
        a, w, g = rng.uniform(0.2, 0.26) * rho, rng.uniform(0.09, 0.12), 2.0 * sgn
        prof = bump(s, c, w) * (1 + np.tanh(g * circ(s, c) / w))
        d = a * prof / prof.max()
        p.update(a=a / rho, w=w)
    elif U1 == 7:
        r = np.linalg.norm(P, axis=1)
        k = rng.choice(np.flatnonzero(r >= np.quantile(r, 0.9)))
        u = P[k] / r[k]
        ang = rng.uniform(-0.25, 0.25)
        u = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ u
        proj = P @ u
        f = rng.uniform(0.2, 0.27)
        h = proj.max() - f * (proj.max() - proj.min())
        soft = 0.012
        over = soft * np.logaddexp(0, (proj - h) / soft)              # smooth max(0, proj - h)
        Q = resample(P - over[:, None] * u[None])
        p.update(f=f, dir=float(np.arctan2(u[1], u[0])))
        return Q, p
    elif U1 == 8:
        n, a = int(rng.choice([3, 4])), rng.uniform(0.08, 0.11) * rho
        d = a * np.sin(2 * np.pi * n * (s - c))
        p.update(a=a / rho, n=n)
    elif U1 == 9:
        n, a = int(rng.integers(12, 17)), rng.uniform(0.055, 0.07) * rho
        d = a * np.sin(2 * np.pi * n * (s - c))
        p.update(a=a / rho, n=n)
    d = dent(d)
    for shrink in 0.85 ** np.arange(10):          # concave corners (star) fold first: back off
        Q = P + shrink * d[:, None] * Nn
        if simple(Q):
            break
    p["amp_scale"] = shrink
    return resample(Q), p


# ---------------------------------------------------------------- candidate B: field
def _rot(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def _swirl(X, ctr, tau, rad):
    Y = X - ctr
    r = np.linalg.norm(Y, axis=1)
    th = tau * np.exp(-0.5 * (r / rad) ** 2)
    c, s = np.cos(th), np.sin(th)
    return ctr + np.stack([c * Y[:, 0] - s * Y[:, 1], s * Y[:, 0] + c * Y[:, 1]], 1)


def gen_B(U1, R, rng):
    P = resample(BASE[R], 4 * N_PTS)
    rho = np.sqrt(area(P) / np.pi)
    phi = rng.uniform(0, 2 * np.pi)
    hand = rng.choice([-1, 1])
    W = P @ _rot(phi) / rho                    # field frame: (u, v), units of rho
    W[:, 1] *= hand
    u, v = W[:, 0], W[:, 1]
    p = {"phi": phi, "hand": hand}

    def bend(W, k):
        return np.stack([W[:, 0], W[:, 1] + k * (W[:, 0] ** 2 - np.mean(W[:, 0] ** 2))], 1)

    def twist(W, rng):
        ang = rng.uniform(0, 2 * np.pi)
        ctr = rng.uniform(0.3, 0.5) * np.array([np.cos(ang), np.sin(ang)])
        tau = rng.uniform(0.8, 1.1) * rng.choice([-1, 1])
        return _swirl(W, ctr, tau, 0.9), {"tau": tau}

    if U1 == 0:
        k = rng.uniform(0.32, 0.42); W = bend(W, k); p["k"] = k
    elif U1 in (1, 2):
        ang = rng.uniform(0, 2 * np.pi)
        ctr = rng.uniform(0.45, 0.7) * np.array([np.cos(ang), np.sin(ang)])
        a = rng.uniform(0.95, 1.15) if U1 == 1 else -rng.uniform(0.6, 0.7)
        sig = rng.uniform(0.35, 0.45)
        Y = W - ctr
        W = W + a * Y * np.exp(-0.5 * (np.linalg.norm(Y, axis=1, keepdims=True) / sig) ** 2)
        p.update(a=a, sig=sig, r_ctr=float(np.linalg.norm(ctr)))
    elif U1 == 3:
        W, q = twist(W, rng); p.update(q)
    elif U1 == 4:
        a, lam = rng.uniform(0.17, 0.21), rng.uniform(0.8, 1.0)
        ph = rng.uniform(0, 2 * np.pi)
        W = np.stack([u, v + a * np.sin(2 * np.pi * u / lam + ph)], 1)
        p.update(a=a, lam=lam)
    elif U1 == 5:
        a, sig, r0 = rng.uniform(0.5, 0.6), 0.45, rng.uniform(0.55, 0.75)
        g1 = np.exp(-0.5 * ((u - r0) ** 2 + v ** 2) / sig ** 2)
        g2 = np.exp(-0.5 * ((u + r0) ** 2 + v ** 2) / sig ** 2)
        W = np.stack([u, v + a * (g1 - g2)], 1)
        p.update(a=a, r0=r0)
    elif U1 == 6:
        k = rng.uniform(0.5, 0.6)
        W = np.stack([u * (1 + k * v), v], 1)
        p["k"] = k
    elif U1 == 7:
        a, w = rng.uniform(0.3, 0.38), rng.uniform(0.3, 0.4)
        off = rng.uniform(-0.25, 0.25)
        W = np.stack([u, v * (1 - a * np.exp(-0.5 * ((u - off) / w) ** 2))], 1)
        p.update(a=a, w=w)
    elif U1 == 8:
        a, w = rng.uniform(0.16, 0.22), rng.uniform(0.12, 0.18)
        off = rng.uniform(-0.2, 0.2)
        W = np.stack([u, v + a * np.tanh((u - off) / w)], 1)
        p.update(a=a, w=w)
    elif U1 == 9:
        k = rng.uniform(0.25, 0.32); W = bend(W, k)
        W, q = twist(W, rng); p.update(k=k, **q)
    W[:, 1] *= hand
    Q = (W * rho) @ _rot(phi).T
    if area(Q) < 0:
        Q = Q[::-1]
    return resample(Q), p


# ---------------------------------------------------------------- candidate C: landmarks + TPS
K = 8
# (normal, tangential) coefficient per landmark index; tangential + = CCW
C_PATTERNS = {
    0: {0: (1, 0)},
    1: {0: (-1, 0)},
    2: {0: (0.85, 0), 1: (0.85, 0)},
    3: {0: (-0.85, 0), 4: (-0.85, 0)},
    4: {0: (0.85, 0), 4: (0.85, 0)},
    5: {k: ((0.45 if k % 2 == 0 else -0.45), 0) for k in range(K)},
    6: {0: (0.9, 0), 4: (-0.9, 0)},
    7: {7: (0, 0.7), 0: (0.9, 0), 1: (0, -0.7)},
    8: {0: (0.8, 0), 3: (0.8, 0), 5: (0.8, 0)},
    9: {0: (0.85, 0), 1: (-0.85, 0)},
}


def gen_C(U1, R, rng):
    P = BASE[R]
    Nn, Tt = normals(P)
    rho = np.sqrt(area(P) / np.pi)
    T = thick(R)
    s0 = rng.uniform()
    hand = rng.choice([-1, 1])                 # pattern read CCW or CW
    a = rng.uniform(0.28, 0.36) * rho
    idx = [int(round((s0 + hand * k / K) * len(P))) % len(P) for k in range(K)]
    src, dst = [], []
    for k, i in enumerate(idx):
        cn, ct = C_PATTERNS[U1].get(k, (0.0, 0.0))
        j = rng.uniform(0.85, 1.15)
        dn = cn * a * j
        if dn < 0:
            dn = max(dn, -0.4 * T[i])
        disp = dn * Nn[i] + ct * hand * a * j * Tt[i]
        src.append(P[i]); dst.append(P[i] + disp)
    src.append(np.zeros(2)); dst.append(np.zeros(2))         # centroid anchored
    f = RBFInterpolator(np.array(src), np.array(dst) - np.array(src), kernel="thin_plate_spline", smoothing=0.0)
    D = resample(P, 4 * N_PTS)
    Q = D + f(D)
    if area(Q) < 0:
        Q = Q[::-1]
    return resample(Q), {"s0": s0, "hand": hand, "a": a / rho}


GENERATORS = {"A": (gen_A, A_NAMES), "B": (gen_B, B_NAMES), "C": (gen_C, C_NAMES)}
