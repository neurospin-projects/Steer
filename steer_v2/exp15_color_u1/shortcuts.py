"""Exp15: shortcut and augmentation-compatibility checks for the colour U1 candidates (no SSL / STEER training).

Datasets: exp15 candA / candB / candC and the deformation baseline (exp07 trifeature_v2_A_C). Splits as in every probe:
fit on train (2400), C on validation (200), report on held-out (3000) -- full labels and 1-shot (10 matched draws).
Feature families (M1 unless stated):
  mean_rgb / mean_hsv   mean RGB, and mean HSV (hue as sin / cos) over the foreground (non-white) pixels
  hist                  HSV histogram of the foreground, 12 hue x 3 saturation x 3 value bins (normalised)
  moments               mean / sd / skewness of R, G, B over the foreground
  spatial               4 x 4 grid of mean RGB over the whole image (48)
  pixels                16 x 16 RGB downsampled image (768)
  random_alexnet        randomly initialised AlexNetEncoder(512), seeds 42 / 43 / 44, evaluation transform
Targets: U1 <- M1 (the candidate factor), R <- M1 (shape must stay recognisable), and the negative control U1 <- M2
(M2 is the unchanged exp07 texture image; must be at chance).
Augmentation compatibility, per transform (one draw per image): crop (RandomResizedCrop 0.5-1), flip, jitter
(ColorJitter 0.4/0.4/0.4/0.1, p = 1), jitter_nohue (same without hue), grey (p = 1), simclr (the STEER pipeline,
datasets._AUG), nocolor (crop + flip), colorsafe (PROPOSED: crop + flip + ColorJitter 0.4/0.4/0.4/0 at p = 0.8, no
greyscale). For each: `kept` = probe fitted on clean training features, tested on augmented held-out (is the label still
read the same way?) and `info` = fitted and tested on augmented features (is the information still there?), for the
hist, pixels and random_alexnet features.

    python3 steer_v2/exp15_color_u1/shortcuts.py --sets candA candB candC deform --part probes|augs
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp07_final_benchmark"), os.path.join(HERE, "..", "exp08_steer_preference")]
import common                                                       # noqa: E402,F401
from probe_encoders import probe                                    # noqa: E402
from pareto_ssl.datasets import _AUG, _EVAL, _NORM, N_TRAIN, N_TEST  # noqa: E402
from pareto_ssl.networks import AlexNetEncoder                      # noqa: E402
from lib.paths import PHASES, out_dir                               # noqa: E402

SETS = {"candA": PHASES["exp15"] / "datasets" / "candA", "candB": PHASES["exp15"] / "datasets" / "candB",
        "candC": PHASES["exp15"] / "datasets" / "candC", "deform": PHASES["exp07"] / "dataset" / "trifeature_v2_A_C"}
_TT = [T.ToTensor(), _NORM]
AUGS = {"crop": T.RandomResizedCrop(224, scale=(0.5, 1.0)), "flip": T.Compose([T.Resize(224), T.RandomHorizontalFlip(1.0)]),
        "jitter": T.Compose([T.Resize(224), T.ColorJitter(0.4, 0.4, 0.4, 0.1)]),
        "jitter_nohue": T.Compose([T.Resize(224), T.ColorJitter(0.4, 0.4, 0.4, 0.0)]),
        "grey": T.Compose([T.Resize(224), T.RandomGrayscale(1.0)]),
        "simclr": T.Compose(_AUG.transforms[:4]),
        "nocolor": T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip()]),
        "colorsafe": T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
                                T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.0)], p=0.8)]),
        "crop08": T.RandomResizedCrop(224, scale=(0.8, 1.0)),
        "colorsafe08": T.Compose([T.RandomResizedCrop(224, scale=(0.8, 1.0)), T.RandomHorizontalFlip(),
                                  T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.0)], p=0.8)])}


def load(ds, recs, key):
    return [Image.open(os.path.join(ds, r[key])).convert("RGB") for r in recs]


def stats_feats(ims):
    """mean_rgb, mean_hsv, hist, moments, spatial, pixels from PIL images (any size; resized to 128)."""
    out = {k: [] for k in ("mean_rgb", "mean_hsv", "hist", "moments", "spatial", "pixels")}
    for im in ims:
        im = im.resize((128, 128), Image.BILINEAR)
        x = np.asarray(im, np.float32) / 255
        hsv = np.asarray(im.convert("HSV"), np.float32) / 255
        fg = (x.min(2) < 0.9)
        if fg.sum() < 10:
            fg = np.ones_like(fg)
        px, ph = x[fg], hsv[fg]
        out["mean_rgb"].append(px.mean(0))
        ang = ph[:, 0] * 2 * np.pi
        out["mean_hsv"].append([np.sin(ang).mean(), np.cos(ang).mean(), ph[:, 1].mean(), ph[:, 2].mean()])
        hst, _ = np.histogramdd(ph, bins=(12, 3, 3), range=((0, 1), (0, 1), (0, 1)))
        out["hist"].append(hst.ravel() / len(ph))
        mu, sd = px.mean(0), px.std(0) + 1e-6
        out["moments"].append(np.concatenate([mu, sd, (((px - mu) / sd) ** 3).mean(0)]))
        out["spatial"].append(x.reshape(4, 32, 4, 32, 3).mean((1, 3)).ravel())
        out["pixels"].append(np.asarray(im.resize((16, 16), Image.BILINEAR), np.float32).ravel() / 255)
    return {k: np.array(v, np.float32) for k, v in out.items()}


class TF(Dataset):
    def __init__(self, ims, tf, seed=None):
        self.ims, self.tf, self.seed = ims, tf, seed

    def __len__(self):
        return len(self.ims)

    def __getitem__(self, i):
        if self.seed is not None:
            torch.manual_seed(self.seed * 100003 + i)
        return self.tf(self.ims[i])


@torch.no_grad()
def alex(ims, seed, device, tf=_EVAL):
    torch.manual_seed(seed)
    enc = AlexNetEncoder(512).to(device).eval()
    return np.concatenate([enc(x.to(device)).cpu().numpy() for x in DataLoader(TF(ims, tf), batch_size=250, num_workers=8)])


def augmented(ims, aug, seed):
    torch.manual_seed(seed)
    out = []
    for i, im in enumerate(ims):
        torch.manual_seed(seed * 100003 + i)
        out.append(aug(im))
    return out


def run_probe(F, y, k, n_cls):
    if k == 0:
        r = probe(F["train"], y["train"], F["val"], y["val"], {"heldout": (F["heldout"], y["heldout"])}, k=0, n_cls=n_cls)
        return r["heldout"] * 100
    accs = [probe(F["train"], y["train"], F["val"], y["val"], {"heldout": (F["heldout"], y["heldout"])}, k=1, draw=d)["heldout"]
            for d in range(42, 52)]
    return float(np.mean(accs)) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--part", choices=["probes", "augs"], required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--date", default=None)
    ap.add_argument("--augs", nargs="*", default=None, help="subset of the augmentation checks")
    a = ap.parse_args()
    out = out_dir("exp15", "shortcuts", date=a.date)
    fp = out / f"{a.part}.json"
    res = json.load(open(fp)) if fp.exists() else {}
    for nm in a.sets:
        ds = str(SETS[nm])
        recs = json.load(open(os.path.join(ds, "metadata.json"))); held = json.load(open(os.path.join(ds, "metadata_heldout.json")))
        S = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "heldout": held}
        Y = {f: {s: np.array([r[f] for r in rr]) for s, rr in S.items()} for f in ("R", "U1")}
        ims = {s: load(ds, rr, "M1_path") for s, rr in S.items()}
        r_ = res.setdefault(nm, {})
        if a.part == "probes":
            fam = {s: stats_feats(ims[s]) for s in S}
            feats = {k: {s: fam[s][k] for s in S} for k in fam["train"]}
            for seed in (42, 43, 44):
                feats[f"random_alexnet_s{seed}"] = {s: alex(ims[s], seed, a.device) for s in S}
            if nm == "candA":                          # negative control U1 <- M2 (M2 and U1 labels identical across candidates)
                ims2 = {s: load(ds, rr, "M2_path") for s, rr in S.items()}
                f2 = {s: stats_feats(ims2[s]) for s in S}
                feats["M2_hist"] = {s: f2[s]["hist"] for s in S}; feats["M2_pixels"] = {s: f2[s]["pixels"] for s in S}
                feats["M2_random_alexnet_s42"] = {s: alex(ims2[s], 42, a.device) for s in S}
            for fname, F in feats.items():
                targets = ("U1",) if fname.startswith("M2") else ("U1", "R")
                for f in targets:
                    nc = 15 if f == "R" else 10
                    r_[f"{fname}|{f}|full"] = run_probe(F, Y[f], 0, nc)
                    r_[f"{fname}|{f}|1shot"] = run_probe(F, Y[f], 1, nc)
                print(nm, fname, {k.split("|", 1)[1]: round(v, 1) for k, v in r_.items() if k.startswith(fname + "|")}, flush=True)
                json.dump(res, open(fp, "w"), indent=1)
        else:
            clean = {s: stats_feats(ims[s]) for s in S}
            ca = {s: alex(ims[s], 42, a.device) for s in S}
            for an, aug in AUGS.items():
                if a.augs and an not in a.augs:
                    continue
                A_tr, A_he = augmented(ims["train"], aug, 1), augmented(ims["heldout"], aug, 2)
                st_tr, st_he = stats_feats(A_tr), stats_feats(A_he)
                al_tr = alex(A_tr, 42, a.device, tf=T.Compose([T.Resize(224)] + _TT)); al_he = alex(A_he, 42, a.device, tf=T.Compose([T.Resize(224)] + _TT))
                for fname, Fc, Ftr, Fhe in (("hist", {s: clean[s]["hist"] for s in S}, st_tr["hist"], st_he["hist"]),
                                            ("pixels", {s: clean[s]["pixels"] for s in S}, st_tr["pixels"], st_he["pixels"]),
                                            ("random_alexnet", ca, al_tr, al_he)):
                    for f in ("U1", "R"):
                        nc = 15 if f == "R" else 10
                        kept = probe(Fc["train"], Y[f]["train"], Fc["val"], Y[f]["val"], {"heldout": (Fhe, Y[f]["heldout"])}, k=0, n_cls=nc)["heldout"] * 100
                        info = probe(Ftr, Y[f]["train"], Fc["val"], Y[f]["val"], {"heldout": (Fhe, Y[f]["heldout"])}, k=0, n_cls=nc)["heldout"] * 100
                        r_[f"{an}|{fname}|{f}"] = {"kept": kept, "info": info}
                print(nm, an, {k.split("|", 1)[1]: (round(v["kept"], 1), round(v["info"], 1)) for k, v in r_.items() if k.startswith(an + "|")}, flush=True)
                json.dump(res, open(fp, "w"), indent=1)
    print("->", fp)


if __name__ == "__main__":
    main()
