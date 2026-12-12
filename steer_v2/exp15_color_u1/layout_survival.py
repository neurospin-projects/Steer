"""Exp15 (candidate C): do both layout colours survive the crop? Model-free check plus an augmented sample sheet.

For 1,000 training images of candC: the two palette colours are found by 2-means on the clean image's foreground
(non-white) pixels; the clean minority-colour share is recorded. Each image is then cropped as the SSL pipelines do
(RandomResizedCrop to 224, minimum area 0.5 = current STEER, 0.8 = proposed), 3 draws each, and we measure
  minority share after the crop (pixels nearest the minority colour / foreground pixels)
  colour_lost  = the crop removed the second colour (share < 2 % while the clean share >= 5 %), which turns a two-colour
                 layout into "uniform" (class 0): a label-destroying crop
  fg_kept      = foreground pixels in the crop / foreground pixels in the image (how much of the shape survives)
per U1 class. Labels are used only to group the results. Also writes a sheet: per class, clean | three 0.5 crops |
three colour-safe-0.8 views | two full STEER-pipeline views.

    python3 steer_v2/exp15_color_u1/layout_survival.py
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), HERE]
import common                                          # noqa: E402,F401
from pareto_ssl.datasets import _AUG                   # noqa: E402
from lib.paths import PHASES, out_dir                  # noqa: E402
from generate import C_NAMES                           # noqa: E402

DS = PHASES["exp15"] / "datasets" / "candC"


def two_means(px, it=10):
    c = np.stack([px[np.argmin(px.sum(1))], px[np.argmax(px.sum(1))]])
    for _ in range(it):
        lab = ((px[:, None] - c[None]) ** 2).sum(2).argmin(1)
        c = np.stack([px[lab == k].mean(0) if (lab == k).any() else c[k] for k in (0, 1)])
    return c, lab


def fg(x):
    return x.min(2) < 0.9


def main():
    out = out_dir("exp15", "layout_survival")
    recs = json.load(open(DS / "metadata.json"))[:1000]
    res = {}
    for scale in (0.5, 0.8):
        crop = T.RandomResizedCrop(224, scale=(scale, 1.0))
        rows = []
        for i, r in enumerate(recs):
            im = Image.open(DS / r["M1_path"]).convert("RGB")
            x = np.asarray(im, np.float32) / 255
            m = fg(x); px = x[m]
            c, lab = two_means(px)
            minor = int(np.bincount(lab, minlength=2).argmin())
            share0 = (lab == minor).mean()
            for d in range(3):
                torch.manual_seed(i * 7 + d)
                y = np.asarray(crop(im), np.float32) / 255
                my = fg(y)
                if my.sum() == 0:
                    rows.append((r["U1"], share0, 0.0, 0.0)); continue
                py_ = y[my]
                ly = ((py_[:, None] - c[None]) ** 2).sum(2).argmin(1)
                fgk = my.mean() * (224 ** 2) / (m.sum() * (224 / 128) ** 2) * (1.0 if scale else 1)
                rows.append((r["U1"], share0, float((ly == minor).mean()), float(min(fgk, 1.5))))
        R = np.array(rows)
        res[str(scale)] = {}
        for u in range(10):
            q = R[R[:, 0] == u]
            two = q[:, 1] >= 0.05
            lost = float(((q[:, 2] < 0.02) & two).sum() / max(two.sum(), 1))
            res[str(scale)][C_NAMES[u]] = dict(clean_minority=float(q[:, 1].mean()), crop_minority=float(q[:, 2].mean()),
                                                colour_lost=lost, n_two_colour=int(two.sum()))
    L = ["# EXP15 — candidate C: do both layout colours survive RandomResizedCrop? (1,000 training images × 3 crops)", "",
         "| U1 class | clean minority-colour share | after crop 0.5: share / second colour lost | after crop 0.8: share / second colour lost |", "|---|---|---|---|"]
    for n in C_NAMES:
        a, b = res["0.5"][n], res["0.8"][n]
        L.append(f"| {n} | {a['clean_minority']:.2f} | {a['crop_minority']:.2f} / {a['colour_lost'] * 100:.1f} % | {b['crop_minority']:.2f} / {b['colour_lost'] * 100:.1f} % |")
    L += ["", "`second colour lost` = a two-colour layout reduced to one colour (it then reads as class 0, uniform). "
          "The uniform class has no second colour (its row shows the noise floor of the 2-means split)."]
    open(out / "EXP15_layout_survival_candC.md", "w").write("\n".join(L) + "\n")
    json.dump(res, open(out / "layout_survival.json", "w"), indent=1)
    # sample sheet
    cs08 = T.Compose([T.RandomResizedCrop(224, scale=(0.8, 1.0)), T.RandomHorizontalFlip(), T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.0)], p=0.8)])
    c05 = T.RandomResizedCrop(224, scale=(0.5, 1.0))
    full = T.Compose(_AUG.transforms[:4])
    rows_img = []
    for u in range(10):
        r = next(x for x in recs if x["U1"] == u and x["R"] in (2, 5, 8))
        im = Image.open(DS / r["M1_path"]).convert("RGB")
        cells = [im.resize((112, 112))]
        torch.manual_seed(u)
        cells += [c05(im).resize((112, 112)) for _ in range(3)] + [cs08(im).resize((112, 112)) for _ in range(3)] + [full(im).resize((112, 112)) for _ in range(2)]
        rows_img.append(np.concatenate([np.pad(np.asarray(c), ((2, 2), (2, 2), (0, 0)), constant_values=150) for c in cells], 1))
    Image.fromarray(np.concatenate(rows_img, 0)).save(out / "augmented_samples_candC.png")
    print("\n".join(L)); print("->", out)


if __name__ == "__main__":
    main()
