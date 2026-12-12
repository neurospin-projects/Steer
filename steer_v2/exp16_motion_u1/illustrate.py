"""Exp16 design study: illustrations + the long-exposure shortcut test (no dataset, no training).

1. trajectory sheets: per family, 10 classes x 6 independent realisations (centre path on the 128 px canvas, dots =
   the 16 frames, colour = time, start marked) and, for the dynamics family, the speed profile of each realisation
2. filmstrips: one clip per class, 8 of the 16 frames with a real shape template (exp06 BASE, ~22 px), plus the
   long-exposure image (all 16 frames overlaid)
3. long-exposure shortcut: can ONE static image of the overlaid frames (what an order-free model effectively sees)
   give the class? Discs (r = 11 px, the object size) at the 16 positions, rendered as the union (max) and as the sum
   (density); random AlexNet (seeds 42-44) features at 224 px + logistic probe, full labels and 1-shot, on 2400
   train / 600 val / 3000 test trajectories of each family. Also: a single frame (must be chance).

    python3 steer_v2/exp16_motion_u1/illustrate.py
"""
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "exp06_m1_deformation"),
                os.path.join(HERE, "..", "exp07_final_benchmark"), os.path.join(HERE, "..", "exp08_steer_preference")]
import trajectories as TJ  # noqa: E402
from deformations import BASE  # noqa: E402
from lib.paths import out_dir  # noqa: E402

FAMS = ("orig", "path", "dyn")


def sheets(out):
    for fam in FAMS:
        rng = np.random.default_rng(7)
        cols = 6 + (1 if fam == "dyn" else 0)
        fig, ax = plt.subplots(10, cols, figsize=(cols * 1.6, 10 * 1.6))
        for c in range(10):
            sps = []
            for j in range(6):
                X = TJ.place(fam, c, rng)
                a = ax[c, j]
                a.plot(X[:, 0], X[:, 1], "-", color="0.75", lw=0.8)
                a.scatter(X[:, 0], X[:, 1], c=np.arange(TJ.T), cmap="viridis", s=9, zorder=3)
                a.plot(*X[0], "o", mfc="none", mec="red", ms=7)
                a.set_xlim(0, 128); a.set_ylim(0, 128); a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
                sps.append(np.linalg.norm(np.diff(X, axis=0), axis=1))
            ax[c, 0].set_ylabel(f"{c} {TJ.NAMES[fam][c]}", fontsize=8)
            if fam == "dyn":
                a = ax[c, -1]
                for s in sps:
                    a.plot(s, lw=0.9)
                a.set_xticks([]); a.set_yticks([]); a.set_title("speed vs time" if c == 0 else "", fontsize=7)
        fig.suptitle(f"Exp16 {fam}: 6 independent realisations per class (dots = 16 frames, yellow = late, red ring = start)", fontsize=9)
        fig.tight_layout(); fig.savefig(out / f"trajectories_{fam}.png", dpi=110); plt.close(fig)


def raster(X, size=128, r=11, mode="max", shape=None):
    img = np.zeros((size, size), np.float32)
    for x, y in X:
        m = np.zeros_like(img)
        if shape is None:
            cv2.circle(m, (int(round(x)), int(round(size - y))), r, 1.0, -1, lineType=cv2.LINE_AA)
        else:
            pts = np.stack([x + shape[:, 0], size - (y + shape[:, 1])], 1)
            cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 1.0, lineType=cv2.LINE_AA, shift=4)
        img = np.maximum(img, m) if mode == "max" else img + m
    return img if mode == "max" else img / max(img.max(), 1e-6)


def filmstrips(out):
    for fam in ("path", "dyn"):
        rng = np.random.default_rng(11)
        rows = []
        for c in range(10):
            X = TJ.place(fam, c, rng)
            sh = BASE[(c * 4) % 15] * 28
            fr = [255 - (raster(X[k:k + 1], shape=sh) * 255).astype(np.uint8) for k in range(0, 16, 2)]
            le = 255 - (raster(X, shape=sh, mode="sum") * 200).astype(np.uint8)
            row = np.concatenate([np.pad(f, 2, constant_values=150) for f in fr + [le]], 1)
            rows.append(row)
        img = np.concatenate(rows, 0)
        lab = np.full((img.shape[0], 140), 255, np.uint8)
        for c in range(10):
            cv2.putText(lab, f"{c} {TJ.NAMES[fam][c]}", (3, c * 132 + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 0, 1)
        cv2.imwrite(str(out / f"filmstrip_{fam}.png"), np.concatenate([lab, img], 1))


@torch.no_grad()
def alex_feats(imgs, seed):
    import common  # noqa: F401
    from pareto_ssl.networks import AlexNetEncoder
    torch.manual_seed(seed)
    enc = AlexNetEncoder(512).cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    out = []
    for i in range(0, len(imgs), 250):
        x = torch.from_numpy(1 - imgs[i:i + 250]).cuda()[:, None].repeat(1, 3, 1, 1)
        x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", align_corners=False)
        out.append(enc((x - mean) / std).cpu().numpy())
    return np.concatenate(out)


def long_exposure(out):
    from probe_encoders import probe
    res = {}
    for fam in FAMS:
        S = {"train": TJ.sample(fam, 240, 1), "val": TJ.sample(fam, 60, 2), "test": TJ.sample(fam, 300, 3)}
        rng = np.random.default_rng(5)
        for mode in ("single frame", "long exposure (union)", "long exposure (density)"):
            imgs = {}
            for k, (X, y) in S.items():
                if mode == "single frame":
                    imgs[k] = np.stack([raster(x[rng.integers(0, 16):][:1]) for x in X])
                else:
                    imgs[k] = np.stack([raster(x, mode="max" if "union" in mode else "sum") for x in X])
            for seed in (42, 43, 44):
                F = {k: alex_feats(v, seed) for k, v in imgs.items()}
                y = {k: S[k][1] for k in S}
                full = probe(F["train"], y["train"], F["val"], y["val"], {"test": (F["test"], y["test"])}, k=0, n_cls=10)["test"] * 100
                one = np.mean([probe(F["train"], y["train"], F["val"], y["val"], {"test": (F["test"], y["test"])}, k=1, draw=d)["test"]
                               for d in range(42, 52)]) * 100
                res.setdefault(fam, {}).setdefault(mode, []).append((full, one))
            v = np.array(res[fam][mode])
            print(fam, mode, f"full {v[:, 0].mean():.1f}  1-shot {v[:, 1].mean():.1f}", flush=True)
    json.dump(res, open(out / "long_exposure_random_alexnet.json", "w"), indent=1)


def main():
    out = out_dir("exp16", "design_figures")
    sheets(out); filmstrips(out)
    long_exposure(out)
    print("->", out)


if __name__ == "__main__":
    main()
