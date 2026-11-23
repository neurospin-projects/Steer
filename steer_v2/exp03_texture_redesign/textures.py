"""Three candidate generators for the Trifeature texture factor U2.

Every generator returns a raw texture FIELD on a square canvas: float in [0,1],
rendered at 2x (256 px) and area-averaged to 128 px for anti-aliasing. One call =
one realization: every nuisance (scale, rotation, phase, position, density, element
size) is redrawn from a distribution that is THE SAME FOR EVERY CLASS. The class
lives only in the structure the candidate is meant to test:

    A  procedural structured   10 geometric rules (stripes, checker, lattices, ...)
    B  stochastic families     shot noise of 10 element shapes, then the amplitude
                               spectrum is REPLACED by one isotropic target: classes
                               share mean, histogram and power spectrum exactly,
                               and differ only in phase (higher-order statistics)
    C  relational              the SAME bars (count, length, width, uniform
                               orientation marginal) in 10 spatial arrangements

Post-processing (normalise.py) then removes the low-level shortcuts: exact
histogram matching to a candidate-level target for all three, plus radial-spectrum
equalisation for A and full amplitude replacement for B.
"""

import numpy as np

HI = 256           # render resolution
LO = 128           # stored resolution
N_CLASSES = 10

_yy, _xx = np.mgrid[0:HI, 0:HI].astype(np.float64)


def _down(f):
    return f.reshape(LO, HI // LO, LO, HI // LO).mean((1, 3))


def _rot(theta, off):
    c, s = np.cos(theta), np.sin(theta)
    x, y = _xx - off[0], _yy - off[1]
    return x * c + y * s, -x * s + y * c


def _frac(a):
    return a - np.floor(a)


def _tri_lattice_d12(u, v, p):
    """Two smallest distances to the points of a triangular lattice of spacing p."""
    a = u / p - v / (p * np.sqrt(3))          # lattice coordinates, basis (1,0),(1/2,sqrt3/2)
    b = 2 * v / (p * np.sqrt(3))
    fa, fb = np.floor(a), np.floor(b)
    ds = []
    for da in (-1, 0, 1, 2):
        for db in (-1, 0, 1, 2):
            ia, ib = fa + da, fb + db
            px = (ia + ib / 2) * p
            py = ib * p * np.sqrt(3) / 2
            ds.append(np.hypot(u - px, v - py))
    ds = np.sort(np.stack(ds), axis=0)
    return ds[0], ds[1]


# ---------------------------------------------------------------- A: procedural
A_NAMES = ["stripes", "checker", "square_dots", "hex_dots", "grid_lines",
           "tri_lines", "zigzag", "rings", "brick", "honeycomb"]


def gen_A(cls, rng):
    p = rng.uniform(16, 30)                       # period, px at 256
    th = rng.uniform(0, np.pi)
    off = rng.uniform(0, HI, 2)
    d = rng.uniform(0.35, 0.6)                    # duty / fill fraction
    w = rng.uniform(0.15, 0.3)                    # line width fraction
    u, v = _rot(th, off)
    if cls == 0:
        f = _frac(u / p) < d
    elif cls == 1:
        f = (np.floor(u / p) + np.floor(v / p)) % 2 == 0
    elif cls == 2:
        r = d * 0.6 * p
        f = np.hypot((_frac(u / p) - .5) * p, (_frac(v / p) - .5) * p) < r
    elif cls == 3:
        d1, _ = _tri_lattice_d12(u, v, p)
        f = d1 < d * 0.6 * p
    elif cls == 4:
        f = (_frac(u / p) < w) | (_frac(v / p) < w)
    elif cls == 5:
        f = np.zeros_like(u, bool)
        for k in range(3):
            uk, _ = _rot(th + k * np.pi / 3, off)
            f |= _frac(uk / (p * 1.2)) < w * 0.8
    elif cls == 6:
        amp = rng.uniform(0.25, 0.45) * p
        tri = np.abs(_frac(u / p) - .5) * 2      # triangle wave in [0,1]
        f = _frac((v + amp * tri) / p) < d
    elif cls == 7:
        c = rng.uniform(0, HI, 2)
        f = _frac(np.hypot(_xx - c[0], _yy - c[1]) / p) < d
    elif cls == 8:
        h = p / 2                                 # brick height, length = p
        row = np.floor(v / h)
        uu = u + (row % 2) * p / 2
        f = ~((_frac(v / h) < w) | (_frac(uu / p) < w * 0.5))
    elif cls == 9:
        d1, d2 = _tri_lattice_d12(u, v, p)
        f = (d2 - d1) < w * 0.6 * p
    else:
        raise ValueError(cls)
    return _down(f.astype(np.float64)), dict(period=p, theta=th, duty=d, width=w)


# ---------------------------------------------------------------- B: stochastic
B_NAMES = ["disc", "ring", "bar", "plus", "L", "T", "triangle", "square", "arc", "Y"]


def _seg(x, y, x0, y0, x1, y1, hw):
    dx, dy = x1 - x0, y1 - y0
    t = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(x - x0 - t * dx, y - y0 - t * dy) < hw


def _element(cls, x, y):
    """Element of class cls in local unit coordinates (radius ~0.5)."""
    r, a, hw = np.hypot(x, y), np.arctan2(y, x), 0.11
    if cls == 0:
        return r < 0.42
    if cls == 1:
        return (r < 0.5) & (r > 0.32)
    if cls == 2:
        return _seg(x, y, -.5, 0, .5, 0, hw)
    if cls == 3:
        return _seg(x, y, -.5, 0, .5, 0, hw) | _seg(x, y, 0, -.5, 0, .5, hw)
    if cls == 4:
        return _seg(x, y, -.4, -.4, .4, -.4, hw) | _seg(x, y, -.4, -.4, -.4, .4, hw)
    if cls == 5:
        return _seg(x, y, -.5, -.4, .5, -.4, hw) | _seg(x, y, 0, -.4, 0, .5, hw)
    if cls == 6:
        P = [(0.5 * np.cos(t), 0.5 * np.sin(t)) for t in np.pi / 2 + np.arange(3) * 2 * np.pi / 3]
        return _seg(x, y, *P[0], *P[1], hw) | _seg(x, y, *P[1], *P[2], hw) | _seg(x, y, *P[2], *P[0], hw)
    if cls == 7:
        return (np.maximum(np.abs(x), np.abs(y)) < 0.42) & (np.maximum(np.abs(x), np.abs(y)) > 0.42 - 2 * hw)
    if cls == 8:
        return (r < 0.5) & (r > 0.5 - 2 * hw) & (a > 0)
    if cls == 9:
        out = np.zeros_like(x, bool)
        for t in np.pi / 2 + np.arange(3) * 2 * np.pi / 3:
            out |= _seg(x, y, 0, 0, 0.5 * np.cos(t), 0.5 * np.sin(t), hw)
        return out
    raise ValueError(cls)


def gen_B(cls, rng):
    s = rng.uniform(18, 30)                       # element diameter, px at 256
    n = int(rng.uniform(90, 140))                 # elements per canvas
    f = np.zeros((HI, HI))
    half = int(np.ceil(s))
    ly, lx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    for _ in range(n):
        cx, cy = rng.uniform(-half, HI + half, 2)
        th = rng.uniform(0, 2 * np.pi)
        c, sn = np.cos(th), np.sin(th)
        stamp = _element(cls, (lx * c + ly * sn) / s, (-lx * sn + ly * c) / s).astype(np.float64)
        ix, iy = int(round(cx)), int(round(cy))
        x0, y0 = ix - half, iy - half
        xs0, ys0 = max(0, -x0), max(0, -y0)
        xs1, ys1 = stamp.shape[1] - max(0, x0 + stamp.shape[1] - HI), stamp.shape[0] - max(0, y0 + stamp.shape[0] - HI)
        if xs1 <= xs0 or ys1 <= ys0:
            continue
        f[y0 + ys0:y0 + ys1, x0 + xs0:x0 + xs1] += stamp[ys0:ys1, xs0:xs1]
    return _down(np.clip(f, 0, 1)), dict(elem_size=s, n_elem=n)


# ---------------------------------------------------------------- C: relational
C_NAMES = ["iid", "collinear_chain", "parallel_pair", "L_junction", "T_junction",
           "X_crossing", "Y_star", "hexagon_ring", "flow_field", "V_junction"]
C_GROUP = [1, 4, 2, 2, 2, 2, 3, 6, 1, 2]      # bars per group; 48 bars in every class
N_BARS = 48


def _group(cls, L, rng):
    """Bars of one group in local coords (centre at 0, reference orientation 0)."""
    g = 0.25 * L
    if cls in (0, 8):
        return [((-L / 2, 0), (L / 2, 0))]
    if cls == 1:
        st = L + g
        return [((k * st - 1.5 * st - L / 2, 0), (k * st - 1.5 * st + L / 2, 0)) for k in range(4)]
    if cls == 2:
        return [((-L / 2, -0.3 * L), (L / 2, -0.3 * L)), ((-L / 2, 0.3 * L), (L / 2, 0.3 * L))]
    if cls == 3:
        return [((0, 0), (L, 0)), ((0, 0), (0, L))]
    if cls == 4:
        return [((-L / 2, 0), (L / 2, 0)), ((0, 0), (0, L))]
    if cls == 5:
        return [((-L / 2, 0), (L / 2, 0)), ((0, -L / 2), (0, L / 2))]
    if cls == 6:
        return [((g * np.cos(t), g * np.sin(t)), ((g + L) * np.cos(t), (g + L) * np.sin(t)))
                for t in np.arange(3) * 2 * np.pi / 3]
    if cls == 7:
        R = (L + g) / (2 * np.sin(np.pi / 6))     # hexagon with a gap between sides
        out = []
        for k in range(6):
            t0, t1 = k * np.pi / 3, (k + 1) * np.pi / 3
            p0, p1 = np.array([np.cos(t0), np.sin(t0)]) * R, np.array([np.cos(t1), np.sin(t1)]) * R
            m, dv = (p0 + p1) / 2, (p1 - p0) / np.linalg.norm(p1 - p0)
            out.append((tuple(m - dv * L / 2), tuple(m + dv * L / 2)))
        return out
    if cls == 9:
        a = np.pi / 4
        return [((0, 0), (L, 0)), ((0, 0), (L * np.cos(a), L * np.sin(a)))]
    raise ValueError(cls)


def _raster(segs, hw, shape=(HI, HI)):
    """Rasterise segments into a bool canvas, each in its own bounding box."""
    f = np.zeros(shape, bool)
    for x0, y0, x1, y1 in segs:
        a0, a1 = int(max(0, np.floor(min(x0, x1) - hw - 1))), int(min(shape[1], np.ceil(max(x0, x1) + hw + 2)))
        b0, b1 = int(max(0, np.floor(min(y0, y1) - hw - 1))), int(min(shape[0], np.ceil(max(y0, y1) + hw + 2)))
        if a1 <= a0 or b1 <= b0:
            continue
        f[b0:b1, a0:a1] |= _seg(_xx[b0:b1, a0:a1], _yy[b0:b1, a0:a1], x0, y0, x1, y1, hw)
    return f


def gen_C(cls, rng):
    L = rng.uniform(16, 24)
    hw = rng.uniform(1.8, 2.6)
    k = C_GROUP[cls]
    n_groups = N_BARS // k
    if cls == 8:                                  # smooth random orientation field
        fk = rng.normal(0, 1, (3, 4))
        off = rng.uniform(0, 2 * np.pi)
        def field(x, y):
            return off + sum(fk[i, 0] * np.sin(2 * np.pi * 1.5 * (fk[i, 1] * x + fk[i, 2] * y) / HI + fk[i, 3])
                             for i in range(3))
    f = np.zeros((HI, HI), bool)
    occ = np.zeros((HI, HI), bool)                # ink dilated by a margin: groups never touch
    placed, tries = 0, 0
    while placed < n_groups and tries < 4000:
        tries += 1
        c = rng.uniform(0, HI, 2)
        th = field(*c) if cls == 8 else rng.uniform(0, 2 * np.pi)
        cs, sn = np.cos(th), np.sin(th)
        segs = [(c[0] + x0 * cs - y0 * sn, c[1] + x0 * sn + y0 * cs,
                 c[0] + x1 * cs - y1 * sn, c[1] + x1 * sn + y1 * cs)
                for (x0, y0), (x1, y1) in _group(cls, L, rng)]
        g = _raster(segs, hw + 0.35 * L)
        if (g & occ).any():
            continue
        occ |= g
        f |= _raster(segs, hw)
        placed += 1
    return _down(f.astype(np.float64)), dict(bar_len=L, bar_hw=hw, n_bars=placed * k)


GENERATORS = {"A": (gen_A, A_NAMES), "B": (gen_B, B_NAMES), "C": (gen_C, C_NAMES)}
