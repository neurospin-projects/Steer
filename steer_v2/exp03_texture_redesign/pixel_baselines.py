"""Shortcut test: can simple pixel statistics of M2 predict U2?

Features from the stored M2 image (grey levels; the mask is the R silhouette):
    moments      in-mask mean, std, skew, kurtosis + whole-image mean, std
    hist         32-bin in-mask grey histogram
    radial_ps    log power in 24 radial bands (background filled with the in-mask mean)
    orient_ps    log power in 6 rings x 8 orientations
    orient_inv   |FFT over orientation| of orient_ps: rotation-invariant (6 x 5)
    all_stats    all of the above
    pixels32     raw 32x32 grey image: a template-matching reference, not a statistic
Probed with the ORIGINAL protocol: PairProbeDataset pairs (M2 of record j), the
label logic of PairProbeDataset.__getitem__, benchmark._probe at k=1 over matched
draws 42..51, and at k=0 (full supervision). Tasks unique2 (U2) and share (R).

    python steer_v2/exp03_texture_redesign/pixel_baselines.py --data <dir> --tag <name>
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.stats import kurtosis, skew

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
sys.path.insert(0, os.path.join(V1_ROOT, "pareto_ssl"))
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
import datasets                                   # noqa: E402
from datasets import PairProbeDataset, N_TRAIN, N_TEST   # noqa: E402
from benchmark import _probe                      # noqa: E402
from lib.paths import out_dir                     # noqa: E402

MASKS = np.load(os.path.join(HERE, "shape_masks_tri15.npz"))["masks"]


def _polar(n):
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    return np.hypot(fx, fy) / np.sqrt(0.5), np.mod(np.arctan2(fy, fx), np.pi)


def features(im, R, mod="M2"):
    im = im.astype(np.float64)
    if mod == "M1":     # M1 carries its factors in the OUTLINE: measure the whole image, not the
        m = np.ones(im.shape, bool)   # (constant black) inside of the silhouette
    else:
        k = im.shape[0] // MASKS.shape[1]
        m = np.kron(MASKS[R], np.ones((k, k), bool))
    v = im[m]
    f = {"moments": np.array([v.mean(), v.std(), skew(v), kurtosis(v), im.mean(), im.std()]),
         "hist": np.histogram(v, 32, (0, 256))[0] / v.size}
    g = (im - im.mean()) if mod == "M1" else (np.where(m, im, v.mean()) - v.mean())
    P = np.abs(np.fft.fft2(g)) ** 2
    r, th = _polar(im.shape[0])
    rb = np.minimum((r * 24).astype(int), 23)
    f["radial_ps"] = np.log1p(np.array([P[rb == b].mean() if (rb == b).any() else 0 for b in range(24)]))
    ring = np.minimum((r * 6).astype(int), 5)
    ob = np.minimum((th / np.pi * 8).astype(int), 7)
    o = np.log1p(np.array([[P[(ring == i) & (ob == j)].mean() if ((ring == i) & (ob == j)).any() else 0.0
                            for j in range(8)] for i in range(6)]))   # 64-px images leave some low-ring bins empty
    f["orient_ps"] = o.ravel()
    f["orient_inv"] = np.abs(np.fft.rfft(o, axis=1)).ravel()
    f["all_stats"] = np.concatenate([f[x] for x in ("moments", "hist", "radial_ps", "orient_ps", "orient_inv")])
    f["pixels32"] = np.array(Image.fromarray(im.astype(np.uint8)).resize((32, 32), Image.BILINEAR), np.float64).ravel()
    # a solid silhouette (M1) has zero in-mask variance: skew/kurtosis are undefined -> 0
    return {k: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for k, v in f.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--draws", default="42,43,44,45,46,47,48,49,50,51")
    ap.add_argument("--tasks", default="unique2,share")
    ap.add_argument("--mod", default="M2", choices=["M1", "M2"], help="which image of the pair is featurised")
    ap.add_argument("--phase", default="exp03")
    a = ap.parse_args()
    os.chdir(V1_ROOT)
    datasets.set_pair("M1,M2")
    draws = [int(d) for d in a.draws.split(",")]
    recs = json.load(open(os.path.join(a.data, "metadata.json")))
    feats = [features(np.array(Image.open(os.path.join(a.data, r[f"{a.mod}_path"])).convert("L")), r["R"], a.mod)
             for r in recs]
    names = list(feats[0])
    off = {"train": 0, "test": N_TRAIN + N_TEST}

    def pairs(split, task):
        ds = PairProbeDataset(a.data, split=split, task=task)
        recs_s = ds.records
        # same index and label logic as PairProbeDataset.__getitem__: M1 = record i, M2 = record j
        X = {n: np.stack([feats[off[split] + (i if a.mod == "M1" else j)][n] for i, j in ds.pairs]) for n in names}
        lab = {"share": lambda i, j: recs_s[i]["R"], "unique1": lambda i, j: recs_s[i]["U1"],
               "unique2": lambda i, j: recs_s[j]["U2"]}[task]
        y = np.array([lab(i, j) for i, j in ds.pairs])
        return X, y

    out = out_dir(a.phase, "pixel_baselines") / a.tag
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for task in a.tasks.split(","):
        Xtr, ytr = pairs("train", task)
        Xte, yte = pairs("test", task)
        for n in names:
            k1 = [_probe(Xtr[n], ytr, Xte[n], yte, k_shot=1, subsample_seed=d) for d in draws]
            full = _probe(Xtr[n], ytr, Xte[n], yte, k_shot=0)
            res[f"{task}/{n}"] = dict(k1_mean=float(np.mean(k1)), k1_sd=float(np.std(k1)), full=float(full),
                                      chance=1 / len(np.unique(ytr)), dim=int(Xtr[n].shape[1]))
            r = res[f"{task}/{n}"]
            print(f"{a.tag:10s} {task:8s} {n:11s} 1-shot {r['k1_mean']*100:6.2f} +- {r['k1_sd']*100:5.2f}   full {r['full']*100:6.2f}   chance {r['chance']*100:.2f}", flush=True)
    json.dump(res, open(out / "pixel_baselines.json", "w"), indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
