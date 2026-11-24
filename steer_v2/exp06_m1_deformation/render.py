"""Nuisance + rasterisation for exp06 M1 images (shared by the three candidates).

    image = raster( place( deform_cand(base_R, U1; theta_def), nuisance ) )

Per record idx, two independent random streams:
    rng([seed, idx, 1])  nuisance: area scale, rotation, position -- the SAME draw for
                         every candidate, so A/B/C differ only in the deformation
    rng([seed, idx, 2])  deformation parameters (position on outline, amplitude, ...)
Area is normalised AFTER deformation to area_base(R) * (S0 * s)^2, s drawn from the
nuisance stream: area cannot carry U1. Rotation is small (+-10 deg) because square
vs diamond is a 45-deg rotation, i.e. part of R. M1 is black on white, 128 x 128,
rasterised at 4x and area-downsampled (anti-aliased edge).
"""
import numpy as np
import cv2

from deformations import GENERATORS, BASE, area, centroid, simple

SIZE, SS = 128, 4
S0, S_RANGE, ROT_DEG, SHIFT, MARGIN = 0.72, (0.88, 1.08), 10.0, 0.06, 0.03


def nuisance(rng):
    return {"s": rng.uniform(*S_RANGE), "rot": np.deg2rad(rng.uniform(-ROT_DEG, ROT_DEG)),
            "tx": rng.uniform(-SHIFT, SHIFT), "ty": rng.uniform(-SHIFT, SHIFT)}


def place(Q, R, nu):
    """Rescale to the nuisance area, rotate, translate; shrink if it would leave the canvas."""
    Q = Q - centroid(Q)
    k = S0 * nu["s"] * np.sqrt(area(BASE[R]) / area(Q))
    c, s = np.cos(nu["rot"]), np.sin(nu["rot"])
    Q = (Q * k) @ np.array([[c, s], [-s, c]])
    t = np.array([0.5 + nu["tx"], 0.5 + nu["ty"]])
    lo, hi = Q.min(0) + t, Q.max(0) + t
    t = t + np.maximum(0, MARGIN - lo) - np.maximum(0, hi - (1 - MARGIN))      # slide inside
    lo, hi = Q.min(0) + t, Q.max(0) + t
    shrink = 1.0
    if (lo < MARGIN - 1e-9).any() or (hi > 1 - MARGIN + 1e-9).any():         # still too big
        ext = (Q.max(0) - Q.min(0)).max()
        shrink = (1 - 2 * MARGIN) / ext
        Q = Q * shrink
        t = np.array([0.5, 0.5]) - (Q.max(0) + Q.min(0)) / 2
    return Q + t, k * shrink, shrink


def raster(Q, size=SIZE):
    n = size * SS
    img = np.full((n, n), 255, np.uint8)
    pts = np.stack([Q[:, 0] * n, (1 - Q[:, 1]) * n], 1)
    cv2.fillPoly(img, [np.round(pts * 16).astype(np.int32)], 0, lineType=cv2.LINE_8, shift=4)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def make(cand, R, U1, idx, seed, max_tries=30):
    """-> (deformed polygon placed on canvas, undeformed polygon with the same placement, params)."""
    nu = nuisance(np.random.default_rng([seed, idx, 1]))
    rng = np.random.default_rng([seed, idx, 2])
    gen = GENERATORS[cand][0]
    for tries in range(max_tries):
        Q, p = gen(U1, R, rng)
        if simple(Q):
            break
    else:
        raise RuntimeError(f"{cand} R{R} U1{U1} idx{idx}: no simple polygon in {max_tries} tries")
    Qp, k, shrink = place(Q, R, nu)
    B0 = BASE[R] - centroid(BASE[R])
    c, s = np.cos(nu["rot"]), np.sin(nu["rot"])
    Bp = (B0 * k) @ np.array([[c, s], [-s, c]]) + (Qp - (Q - centroid(Q)) * k @ np.array([[c, s], [-s, c]])).mean(0)
    return Qp, Bp, {**{k_: float(v) for k_, v in p.items()}, **{f"nu_{k_}": float(v) for k_, v in nu.items()},
                    "tries": tries, "shrink": float(shrink)}
