"""Shortcut test for exp06 M1: can simple geometric / pixel statistics predict U1 (and R)?

Features of the M1 image (binary silhouette = grey < 128):
    scalars      area, perimeter, bbox_w, bbox_h, aspect, centroid_x, centroid_y, orientation,
                 eccentricity, solidity (each also probed ALONE, full supervision)
    size_pos     the first 8 scalars together (size, extent, position, orientation)
    hu           7 log-Hu moments
    curvature    contour curvature summaries: mean |k|, sd k, max k, min k, frac k<0,
                 sign changes, curvature peaks, 16-bin curvature histogram
    fourier      |FFT| of the centroid-distance signature, harmonics 1..24 / DC
                 (translation, rotation, scale and start-point invariant)
    spectrum     exp03 whole-image radial + orientation power spectrum (+ rotation-invariant)
    pixels32     raw 32 x 32 grey image
    all_geom     scalars + hu + curvature + fourier;   all = all_geom + spectrum
Same protocol as exp03/exp05: PairProbeDataset pairs, M1 = record i, benchmark._probe,
k=1 over matched draws 42..51 and k=0 (full supervision), tasks unique1 (U1) and share (R).

    python steer_v2/exp06_m1_deformation/geom_baselines.py --data <ds> --tag A
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from skimage.measure import find_contours, perimeter, regionprops
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
sys.path.insert(0, os.path.join(ROOT, "steer_v2", "exp03_texture_redesign"))
sys.path.insert(0, os.path.join(V1_ROOT, "pareto_ssl"))
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
from pixel_baselines import features as px_features      # noqa: E402
import datasets                                           # noqa: E402
from datasets import PairProbeDataset, N_TRAIN, N_TEST    # noqa: E402
from benchmark import _probe                              # noqa: E402
from lib.paths import out_dir                             # noqa: E402

SCALARS = ["area", "perimeter", "bbox_w", "bbox_h", "aspect", "centroid_x", "centroid_y",
           "orientation", "eccentricity", "solidity"]


def resample(c, n=256):
    c = np.vstack([c, c[:1]])
    t = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    u = np.linspace(0, t[-1], n, endpoint=False)
    return np.stack([np.interp(u, t, c[:, 0]), np.interp(u, t, c[:, 1])], 1), t[-1]


def geom(im):
    n = im.shape[0]
    m = im < 128
    rp = max(regionprops(m.astype(np.uint8)), key=lambda r: r.area)
    r0, c0, r1, c1 = rp.bbox
    s = {"area": rp.area / n ** 2, "perimeter": perimeter(m) / n, "bbox_w": (c1 - c0) / n, "bbox_h": (r1 - r0) / n,
         "aspect": (c1 - c0) / max(r1 - r0, 1), "centroid_x": rp.centroid[1] / n, "centroid_y": rp.centroid[0] / n,
         "orientation": rp.orientation, "eccentricity": rp.eccentricity, "solidity": rp.solidity}
    f = {k: np.array([v], float) for k, v in s.items()}
    f["size_pos"] = np.array([s[k] for k in SCALARS[:8]])
    hu = rp.moments_hu
    f["hu"] = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    c = max(find_contours(np.pad(im.astype(float), 1, constant_values=255), 128), key=len) - 1
    P, L = resample(c)
    d1 = gaussian_filter1d(P, 3, axis=0, order=1, mode="wrap")
    d2 = gaussian_filter1d(P, 3, axis=0, order=2, mode="wrap")
    k = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (np.hypot(d1[:, 0], d1[:, 1]) ** 3 + 1e-12)
    k = k * np.sign(np.mean(k)) * L / (2 * np.pi)        # orientation-free sign, scale-free units (circle = 1)
    peaks = np.sum((k > np.roll(k, 1)) & (k > np.roll(k, -1)) & (k > 1.5))
    f["curvature"] = np.r_[np.abs(k).mean(), k.std(), k.max(), k.min(), (k < 0).mean(),
                           np.sum(np.sign(k) != np.sign(np.roll(k, 1))), peaks,
                           np.histogram(np.clip(k, -6, 10), 16, (-6, 10))[0] / len(k)]
    r = np.linalg.norm(P - P.mean(0), axis=1)
    F = np.abs(np.fft.rfft(r))
    f["fourier"] = F[1:25] / F[0]
    f["all_geom"] = np.concatenate([f["size_pos"], f[SCALARS[8]], f[SCALARS[9]], f["hu"], f["curvature"], f["fourier"]])
    return f


def features(im):
    f = geom(im)
    px = px_features(im, 0, "M1")
    f["spectrum"] = np.concatenate([px["radial_ps"], px["orient_ps"], px["orient_inv"]])
    f["pixels32"] = px["pixels32"]
    f["all"] = np.concatenate([f["all_geom"], f["spectrum"]])
    return {k: np.nan_to_num(v.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0) for k, v in f.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--draws", default="42,43,44,45,46,47,48,49,50,51")
    ap.add_argument("--tasks", default="unique1,share")
    a = ap.parse_args()
    data = os.path.abspath(a.data)
    os.chdir(V1_ROOT)
    datasets.set_pair("M1,M2")
    draws = [int(d) for d in a.draws.split(",")]
    recs = json.load(open(os.path.join(data, "metadata.json")))[:N_TRAIN + 2 * N_TEST]
    feats = [features(np.array(Image.open(os.path.join(data, r["M1_path"])).convert("L"))) for r in recs]
    names = list(feats[0])
    off = {"train": 0, "test": N_TRAIN + N_TEST}

    def pairs(split, task):
        ds = PairProbeDataset(data, split=split, task=task)
        X = {n: np.stack([feats[off[split] + i][n] for i, j in ds.pairs]) for n in names}
        key = {"share": "R", "unique1": "U1"}[task]
        return X, np.array([ds.records[i][key] for i, j in ds.pairs])

    out = out_dir("exp06", "geom_baselines") / a.tag
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for task in a.tasks.split(","):
        Xtr, ytr = pairs("train", task)
        Xte, yte = pairs("test", task)
        for n in names:
            single = n in SCALARS
            k1 = [] if single else [_probe(Xtr[n], ytr, Xte[n], yte, k_shot=1, subsample_seed=d) for d in draws]
            full = _probe(Xtr[n], ytr, Xte[n], yte, k_shot=0)
            res[f"{task}/{n}"] = dict(k1_mean=float(np.mean(k1)) if k1 else None, k1_sd=float(np.std(k1)) if k1 else None,
                                      full=float(full), chance=1 / len(np.unique(ytr)), dim=int(Xtr[n].shape[1]))
            r = res[f"{task}/{n}"]
            k1s = f"{r['k1_mean']*100:6.2f} +- {r['k1_sd']*100:5.2f}" if k1 else "      --       "
            print(f"{a.tag:6s} {task:8s} {n:12s} 1-shot {k1s}   full {r['full']*100:6.2f}   chance {r['chance']*100:.2f}", flush=True)
    json.dump(res, open(out / "geom_baselines.json", "w"), indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
