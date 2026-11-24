"""Visual sheets from the actual generator (no dataset needed).

    1  classes_<c>.png      U1 = 0..9 (columns) on 4 shapes (rows)
    2  grid_<c>.png         15 x 10: every (R, U1)
    3  within_<c>.png       12 independent realizations of (R, U1) for 3 pairs x all U1
    4  overlay_<c>.png      undeformed outline (red) over the deformed silhouette
    5  augment_<c>.png      clean | 5 draws of the full SSL augmentation (datasets._AUG)

    python steer_v2/exp06_m1_deformation/sheets.py --out <dir> [--cand A,B,C]
"""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from render import make, raster, SIZE          # noqa: E402

PAD = 2


def tile(rows):
    return np.concatenate([np.concatenate([np.pad(im, ((PAD, PAD), (PAD, PAD)) + ((0, 0),) * (im.ndim - 2),
                                                  constant_values=150) for im in r], 1) for r in rows], 0)


def img(c, R, U, idx, seed):
    return raster(make(c, R, U, idx, seed)[0])


def overlay(c, R, U, idx, seed):
    Q, B, _ = make(c, R, U, idx, seed)
    g = cv2.cvtColor(raster(Q), cv2.COLOR_GRAY2RGB)
    g = (0.55 * g + 0.45 * 255).astype(np.uint8)
    pts = np.stack([B[:, 0] * SIZE, (1 - B[:, 1]) * SIZE], 1)
    cv2.polylines(g, [np.round(pts * 16).astype(np.int32)], True, (220, 0, 0), 1, cv2.LINE_AA, shift=4)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cand", default="A,B,C")
    ap.add_argument("--seed", type=int, default=31337, help="preview seed, disjoint from the dataset seed")
    ap.add_argument("--only", default="1,2,3,4,5")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    only = a.only.split(",")
    for c in a.cand.split(","):
        sd = a.seed
        if "1" in only:
            rows = [[img(c, R, U, 1000 * R + U, sd) for U in range(10)] for R in (0, 1, 7, 14)]
            Image.fromarray(tile(rows)).save(f"{a.out}/classes_{c}.png")
        if "2" in only:
            rows = [[img(c, R, U, 10 * R + U, sd) for U in range(10)] for R in range(15)]
            Image.fromarray(tile(rows)).save(f"{a.out}/grid_{c}.png")
        if "3" in only:
            for R in (2, 9, 12):
                rows = [[img(c, R, U, 100_000 + 1000 * U + k, sd) for k in range(12)] for U in range(10)]
                Image.fromarray(tile(rows)).save(f"{a.out}/within_{c}_R{R}.png")
        if "4" in only:
            rows = [[overlay(c, R, U, 2000 + 10 * R + U, sd) for U in range(10)] for R in (0, 3, 8, 13)]
            Image.fromarray(tile(rows)).save(f"{a.out}/overlay_{c}.png")
        if "5" in only:
            ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
            sys.path.insert(0, os.path.join(os.environ.get("STEER_V1_ROOT", ROOT), "pareto_ssl"))
            import torch
            from torchvision import transforms as T
            from datasets import _AUG
            aug = T.Compose(_AUG.transforms[:-2] + [T.Resize(SIZE)])   # drop ToTensor/Normalize
            torch.manual_seed(0)
            rows = []
            for U in range(10):
                im = Image.fromarray(img(c, U, U, 3000 + U, sd)).convert("RGB")
                rows.append([np.array(im)] + [np.array(aug(im)) for _ in range(6)])
            Image.fromarray(tile(rows)).save(f"{a.out}/augment_{c}.png")
        print(c, "done", flush=True)


if __name__ == "__main__":
    main()
