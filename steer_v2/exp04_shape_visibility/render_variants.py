"""Exp04: how M2 foreground/background rendering sets the difficulty of shape (R).

Candidate C (relational) texture is fixed: for every record the texture field is
regenerated with the exp03 seed, so bar arrangements, classes and the in-mask
histogram step are byte-for-byte those of tri15_u2C. Only the final rendering differs:

    A  current       in-mask grey = 20 + 180 * t   (bars light on dark), background 255
    B  original      in-mask grey = 255 - 185 * t  (bars 70 on white 255, the original
                     palette): the space between bars is white like the background
    C  common        A, then the SAME boundary treatment on M1 and M2: silhouette edge
                     displaced by a smooth random field (2 px) and softened (blur 1.5 px),
                     in 64-px units, drawn per image independently of every label
    D  diagnostic    M2 = solid black undeformed silhouette, no texture: shape difficulty
                     with rendering held at M1's, deformation removed
M1 is the original image in A, B, D, and the treated image in C.

    python steer_v2/exp04_shape_visibility/render_variants.py
"""
import json
import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
EXP03 = os.path.join(ROOT, "steer_v2", "exp03_texture_redesign")
sys.path.insert(0, EXP03)
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
from textures import GENERATORS                       # noqa: E402
from normalise import normalise, hist_match           # noqa: E402
from generate import calibrate, mask_for, LOW, HIGH   # noqa: E402
from lib.paths import PHASES, assert_writable         # noqa: E402

SEED, CAND = 2027, "C"
JITTER, BLUR, SMOOTH = 2.0, 1.5, 4.0                  # px at 64-px resolution
CONFIGS = ("A", "B", "C", "D")
_G = {}


def texture(rec, targets):
    """Exactly generate.render up to the grey mapping: t in [0,1] on the full canvas."""
    rng = np.random.default_rng([SEED, rec["id"]])
    f, _ = GENERATORS[CAND][0](rec["U2"], rng)
    f = normalise(f, CAND, targets, rng)
    m = mask_for(rec["R"])
    f = hist_match(f, targets["q"], mask=m, rng=rng)
    q0, q1 = targets["q"][0], targets["q"][-1]
    return np.clip((f - q0) / max(q1 - q0, 1e-12), 0, 1), m


def soft_mask(mask, rng):
    """Common boundary treatment; parameters in 64-px units, scaled to the mask size."""
    s = mask.shape[0] / 64
    n = mask.shape[0]
    disp = [gaussian_filter(rng.normal(0, 1, (n, n)), SMOOTH * s) for _ in range(2)]
    disp = [d / (np.abs(d).max() + 1e-12) * JITTER * s for d in disp]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    warped = map_coordinates(mask.astype(np.float64), [yy + disp[0], xx + disp[1]], order=1, mode="nearest") > 0.5
    return gaussian_filter(warped.astype(np.float64), BLUR * s)


def rgb(g):
    return np.repeat(np.clip(np.round(g), 0, 255).astype(np.uint8)[..., None], 3, -1)


def _work(rec):
    t, m = texture(rec, _G["targets"])
    src_m1 = np.array(Image.open(os.path.join(_G["src"], rec["M1_path"])).convert("L"))
    rng = np.random.default_rng([SEED, rec["id"], 4])          # boundary nuisance, label-free
    out = {}
    gA = np.full(t.shape, 255.0); gA[m] = LOW + (HIGH - LOW) * t[m]
    out["A"] = (None, gA)
    gB = np.full(t.shape, 255.0); gB[m] = 255.0 - (255.0 - 70.0) * t[m]
    out["B"] = (None, gB)
    a2 = soft_mask(m, rng)
    a1 = soft_mask(src_m1 < 128, rng)
    out["C"] = (255.0 * (1 - a1), 255.0 * (1 - a2) + (LOW + (HIGH - LOW) * t) * a2)
    out["D"] = (None, np.where(m, 0.0, 255.0))
    for c, (m1, m2) in out.items():
        d = _G["out"][c]
        Image.fromarray(rgb(m2)).save(os.path.join(d, rec["M2_path"]))
        if m1 is None:
            shutil.copyfile(os.path.join(_G["src"], rec["M1_path"]), os.path.join(d, rec["M1_path"]))
        else:
            Image.fromarray(rgb(m1)).save(os.path.join(d, rec["M1_path"]))
    return rec["id"]


def _init(targets, src, out):
    _G.update(targets=targets, src=src, out=out)


def main():
    src = os.path.join(V1_ROOT, "CoMM/data/tri15_corr00")
    recs = json.load(open(os.path.join(src, "metadata.json")))
    out = {}
    for c in CONFIGS:
        d = assert_writable(PHASES["datasets"] / f"exp04_shapevis_{c}")
        if (d / "metadata.json").exists():
            sys.exit(f"{d} exists -- refusing to overwrite")
        for s in ("M1_shape_R_U1", "M2_texture_R_U2"):
            os.makedirs(d / s, exist_ok=True)
        out[c] = str(d)
    targets = calibrate(CAND, SEED)
    with Pool(int(os.environ.get("WORKERS", 16)), initializer=_init, initargs=(targets, src, out)) as p:
        p.map(_work, recs, chunksize=20)
    meta = [{k: r[k] for k in ("id", "R", "U1", "U2", "U3", "M1_path", "M2_path")} for r in recs]
    for c, d in out.items():
        json.dump(meta, open(os.path.join(d, "metadata.json"), "w"))
        json.dump({"config": c, "cand": CAND, "seed": SEED, "jitter": JITTER, "blur": BLUR, "smooth": SMOOTH,
                   "doc": __doc__}, open(os.path.join(d, "gen_config.json"), "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
