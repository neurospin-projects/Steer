"""Exp15: three colour-based U1 candidates for M1 (the deformation benchmark is kept as the baseline, untouched).

Every candidate reuses the exp07 label design and splits EXACTLY (build_dataset.labels(): train 2400 / val 200 / test
200, held-out 3000 = every (R, U1, U2) twice), so R, U1 and U2 stay independent by construction; U1 now indexes a colour
class. M2 is the exp07 relational-texture image of the same record, unchanged (M2_texture_R_U2 is a relative directory
link to the exp07 dataset: no colour information can enter M2). M1 = the UNDEFORMED shape template R (exp06 BASE[R],
the same nuisance placement law: area scale, +-10 deg rotation, shift; independent streams rng([2030, idx, 1]) for the
nuisance and rng([2030, idx, 2]) for colour), filled with the U1 colour pattern on a white background, 4x
supersampled, 128 x 128, plus mild pixel noise (sd 2/255) so no two realisations are pixel-identical.

  A  absolute colour   10 hue categories, centres 0, 36, ..., 324 deg (+-6 deg jitter); saturation 0.65-0.95,
                       value 0.60-0.95; uniform fill.
  B  relative colour   the shape is split at its centroid into an upper and a lower region; base hue random
                       (0-360), saturation 0.5-0.95, value (illumination) random; U1 = how the LOWER region relates to
                       the upper one: 0 identical, 1 same hue +0.3 lighter, 2 same hue 0.3 darker, 3 same hue
                       desaturated (s <= 0.15), 4 hue +45, 5 hue -45, 6 hue +90, 7 hue -90, 8 hue +180, 9 hue -135 deg.
  C  spatial colour    a random two-colour palette (hues >= 90 deg apart, value contrast >= 0.25) arranged in one of
     organisation      10 layouts with random parameters: 0 uniform, 1 left/right halves, 2 top/bottom halves,
                       3 core + ring, 4 vertical stripes (3-5), 5 horizontal stripes, 6 diagonal stripes, 7 checkerboard
                       (3-5 cells), 8 dots on a base colour, 9 radial sectors (4-6); which colour goes where is random.
Writes icml_outputs/exp15_color_u1/datasets/cand<X>/ {metadata.json, metadata_heldout.json, render_params.jsonl,
M1_shape_R_U1/, M2_texture_R_U2 -> exp07} and sample sheets.

    python3 steer_v2/exp15_color_u1/generate.py --workers 32
"""
import argparse
import colorsys
import hashlib
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "steer_v2"), os.path.join(ROOT, "steer_v2", "exp06_m1_deformation"),
                os.path.join(ROOT, "steer_v2", "exp07_final_benchmark")]
import render as RD                                    # noqa: E402  (nuisance law, placement)
from deformations import BASE                          # noqa: E402
import build_dataset as BD                             # noqa: E402  (exact label design)
from lib.paths import PHASES, assert_writable          # noqa: E402

SEED, SIZE, SS = 2030, 128, 4
B_NAMES = ["identical", "lighter", "darker", "desaturated", "hue +45", "hue -45", "hue +90", "hue -90", "hue +180", "hue -135"]
C_NAMES = ["uniform", "left/right", "top/bottom", "core+ring", "vertical stripes", "horizontal stripes", "diagonal stripes",
           "checkerboard", "dots", "radial sectors"]
A_NAMES = [f"hue {h}" for h in range(0, 360, 36)]
NAMES = {"A": A_NAMES, "B": B_NAMES, "C": C_NAMES}


def hsv(h, s, v):
    return np.array(colorsys.hsv_to_rgb((h % 360) / 360.0, float(np.clip(s, 0, 1)), float(np.clip(v, 0, 1))))


def pattern(cand, U1, rng, X, Y, inside, cy):
    """RGB field (n, n, 3) in [0, 1] for the shape interior; X, Y in canvas units, cy = shape centroid y."""
    n = X.shape[0]
    img = np.ones((n, n, 3))
    p = {}
    if cand == "A":
        h = U1 * 36 + rng.uniform(-6, 6); s = rng.uniform(0.65, 0.95); v = rng.uniform(0.6, 0.95)
        img[inside] = hsv(h, s, v); p.update(h=h, s=s, v=v)
        return img, p
    if cand == "B":
        h = rng.uniform(0, 360); s = rng.uniform(0.5, 0.95)
        v = rng.uniform(0.35, 0.6) if U1 == 1 else rng.uniform(0.65, 0.9) if U1 == 2 else rng.uniform(0.5, 0.9)
        dh = {4: 45, 5: -45, 6: 90, 7: -90, 8: 180, 9: -135}.get(U1, 0)
        s2, v2 = s, v
        if U1 == 1:
            v2 = v + 0.3
        elif U1 == 2:
            v2 = v - 0.3
        elif U1 == 3:
            s2 = rng.uniform(0.0, 0.15)
        upper = inside & (Y > cy); lower = inside & (Y <= cy)
        img[upper] = hsv(h, s, v); img[lower] = hsv(h + dh, s2, v2)
        p.update(h=h, s=s, v=v, dh=dh)
        return img, p
    # C: random two-colour palette, layout = U1
    h1 = rng.uniform(0, 360); h2 = h1 + rng.uniform(90, 270)
    v1 = rng.uniform(0.45, 0.95); v2 = v1 - rng.uniform(0.25, 0.4) if v1 > 0.7 else v1 + rng.uniform(0.25, 0.4)
    c1, c2 = hsv(h1, rng.uniform(0.6, 0.95), v1), hsv(h2, rng.uniform(0.6, 0.95), v2)
    if rng.uniform() < 0.5:
        c1, c2 = c2, c1
    xs, ys = X[inside], Y[inside]
    cx0, cy0 = xs.mean(), ys.mean()
    ext = max(xs.max() - xs.min(), ys.max() - ys.min())
    u, w = (X - cx0) / ext, (Y - cy0) / ext                   # shape-relative coordinates, about [-0.5, 0.5]
    ph = rng.uniform(0, 1)
    if U1 == 0:
        m = np.zeros_like(u, bool)
    elif U1 == 1:
        m = u > 0
    elif U1 == 2:
        m = w > 0
    elif U1 == 3:
        m = np.hypot(u, w) < rng.uniform(0.18, 0.26)
    elif U1 in (4, 5, 6):
        k = rng.integers(3, 6)
        coord = u if U1 == 4 else w if U1 == 5 else (u + w) / np.sqrt(2)
        m = np.floor((coord + 0.5) * k * 2 + ph) % 2 == 1
    elif U1 == 7:
        k = rng.integers(3, 6)
        m = (np.floor((u + 0.5) * k + ph) + np.floor((w + 0.5) * k + ph)) % 2 == 1
    elif U1 == 8:
        m = np.zeros_like(u, bool)
        r = rng.uniform(0.04, 0.06)
        for _ in range(rng.integers(6, 11)):
            cxd, cyd = rng.uniform(-0.35, 0.35, 2)
            m |= np.hypot(u - cxd, w - cyd) < r
    else:
        k = rng.integers(4, 7)
        m = np.floor((np.arctan2(w, u) / (2 * np.pi) + 0.5 + ph / k) * k) % 2 == 1
    img[inside] = c1
    img[inside & m] = c2
    p.update(h1=h1, h2=h2, v1=v1, v2=v2)
    return img, p


def _work(job):
    cand, r, out = job
    idx = BD.IDX0 + r["id"]
    nu = RD.nuisance(np.random.default_rng([SEED, idx, 1]))
    rng = np.random.default_rng([SEED, idx, 2])
    Qp, _, _ = RD.place(BASE[r["R"]].copy(), r["R"], nu)
    n = SIZE * SS
    mask = np.zeros((n, n), np.uint8)
    pts = np.stack([Qp[:, 0] * n, (1 - Qp[:, 1]) * n], 1)
    cv2.fillPoly(mask, [np.round(pts * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    inside = mask.astype(bool)
    g = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(g, 1 - g)
    img, p = pattern(cand, r["U1"], rng, X, Y, inside, Y[inside].mean())
    img = cv2.resize((img * 255).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    Image.fromarray(img).save(os.path.join(out, r["M1_path"]))
    return {"id": r["id"], "R": r["R"], "U1": r["U1"], "U2": r["U2"], "sha_M1": hashlib.sha1(img.tobytes()).hexdigest(),
            "m1": {**{k: float(v) for k, v in p.items()}, **{f"nu_{k}": float(v) for k, v in nu.items()}}}


def sheet(out, recs, cand, path):
    rows = []
    for u in range(10):
        rr = [r for r in recs if r["U1"] == u][:8]
        ims = [np.array(Image.open(os.path.join(out, r["M1_path"])).convert("RGB")) for r in rr]
        rows.append(np.concatenate([np.pad(im, ((2, 2), (2, 2), (0, 0)), constant_values=180) for im in ims], 1))
    canvas = np.concatenate(rows, 0)
    lab = np.full((canvas.shape[0], 150, 3), 255, np.uint8)
    for u in range(10):
        cv2.putText(lab, f"{u} {NAMES[cand][u]}", (4, u * 132 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    Image.fromarray(np.concatenate([lab, canvas], 1)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cands", nargs="+", default=["A", "B", "C"])
    a = ap.parse_args()
    main_l, held_l, _ = BD.labels()
    recs = [{"id": i, "R": int(R), "U1": int(U1), "U2": int(U2), "U3": -1, "M1_path": f"M1_shape_R_U1/{i:06d}.png",
             "M2_path": f"M2_texture_R_U2/{i:06d}.png"} for i, (R, U1, U2) in enumerate(main_l)]
    held = [{"id": len(recs) + i, "R": int(R), "U1": int(U1), "U2": int(U2), "U3": -1, "M1_path": f"M1_shape_R_U1/{len(recs) + i:06d}.png",
             "M2_path": f"M2_texture_R_U2/{len(recs) + i:06d}.png"} for i, (R, U1, U2) in enumerate(held_l)]
    src = json.load(open(PHASES["exp07"] / "dataset" / "trifeature_v2_A_C" / "metadata.json"))
    assert [(r["R"], r["U2"]) for r in src] == [(r["R"], r["U2"]) for r in recs], "label design differs from exp07"
    for cand in a.cands:
        out = assert_writable(PHASES["exp15"] / "datasets" / f"cand{cand}")
        if (out / "metadata.json").exists():
            sys.exit(f"{out} exists -- refusing to overwrite")
        os.makedirs(out / "M1_shape_R_U1", exist_ok=True)
        link = out / "M2_texture_R_U2"
        if not link.exists():
            os.symlink(os.path.relpath(PHASES["exp07"] / "dataset" / "trifeature_v2_A_C" / "M2_texture_R_U2", out), link)
        with Pool(a.workers) as pool:
            params = pool.map(_work, [(cand, r, str(out)) for r in recs + held], chunksize=25)
        json.dump(recs, open(out / "metadata.json", "w")); json.dump(held, open(out / "metadata_heldout.json", "w"))
        with open(out / "render_params.jsonl", "w") as f:
            for p in params:
                f.write(json.dumps(p) + "\n")
        json.dump({"candidate": cand, "classes": NAMES[cand], "seed": SEED, "labels": "exp07 build_dataset.labels()",
                   "M2": "exp07 trifeature_v2_A_C (directory link)", "command": " ".join(sys.argv)}, open(out / "gen_config.json", "w"), indent=2)
        sheet(str(out), recs, cand, out / f"samples_cand{cand}.png")
        print(f"cand{cand}: {len(params)} M1 images -> {out}", flush=True)


if __name__ == "__main__":
    main()
