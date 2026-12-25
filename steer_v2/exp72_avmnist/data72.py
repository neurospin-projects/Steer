"""Exp72: AV-MNIST (MultiBench release) for the STEER trainer. Modality 1 = image (28 x 28), 2 = audio (spectrogram 112 x 112), both divided by 255 as in MultiBench.
What the release contains (audit72.py): 60,000 training images use only 1,601 different recordings, 10,000 test images 401. The recording shows the digit of the image for about 44 % of the samples. The official validation split (last 5,000) uses recordings that are also in training.
Splits here:  test = official, untouched.  The 60,000 other samples are divided by RECORDING: 16 recordings per digit for validation, all others for training. The same division for every method.
Batches: no recording twice in a batch (two copies of one recording would be false negatives), for every method.
Views: random resized crop (area 0.7-1 image, 0.8-1 audio, ratio 3/4-4/3), rotation +-15 degrees for the image only, Gaussian noise 0.05: the ranges of the earlier AV-MNIST runs, applied in one bilinear resampling on the GPU."""
import hashlib
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "exp53_realdata")]
import data53 as D                                                  # noqa: E402

BASE = os.path.join(os.environ.get("STEER_V2_OUT") or os.path.join(D.ROOT, "icml_outputs"), "exp72"); ROOT = os.environ.get("AVMNIST", ""); B, NVAL = 128, 16; SPLITS = ("train", "valid", "test"); seed_of = D.seed_of; CROP, ROT, NOISE = {1: .7, 2: .8}, {1: 15., 2: 0.}, .05


def arrays():
    g = lambda n: np.load(os.path.join(ROOT, n)); X = {(w, k): g(f"{f}/{w}_data.npy") for w in ("train", "test") for k, f in ((1, "image"), (2, "audio"))}; return X, {w: g(f"{w}_labels.npy").astype(np.int64) for w in ("train", "test")}      # noqa: E731


def recordings(a):
    return np.unique([hashlib.md5(np.ascontiguousarray(r).tobytes()).hexdigest() for r in a], return_inverse=True)[1]


def division(rec, y):
    """-> True for validation samples. Main digit of a recording = its most common label"""
    M = np.zeros((rec.max() + 1, 10)); np.add.at(M, (rec, y), 1); d, r = M.argmax(1), np.random.default_rng(72); return np.isin(rec, np.concatenate([r.permutation(np.flatnonzero(d == c))[:NVAL] for c in range(10)]))


class AVMNIST:
    """the interface train53.py and base58.py expect. y = one column per digit (used for monitoring); label = the digit"""
    def __init__(self, dev="cuda"):
        X, y = arrays(); rec = {w: recordings(X[w, 2]) for w in y}; v = division(rec["train"], y["train"]); at = dict(train=("train", np.flatnonzero(~v)), valid=("train", np.flatnonzero(v)), test=("test", np.arange(len(y["test"])))); self.ds, self.dev, self.dim, self.tasks = "avmnist", dev, {1: 3, 2: 5}, [f"digit {c}" for c in range(10)]; self.X, self.label, self.y, self.group, self.len, self.usable, self.source = {}, {}, {}, {}, {}, {}, at      # dim = additional layers of the MultiBench LeNet
        for s, (w, i) in at.items():
            self.X[s, 1] = torch.as_tensor(X[w, 1][i].reshape(-1, 1, 28, 28) / 255., dtype=torch.float32, device=dev); self.X[s, 2] = torch.as_tensor(X[w, 2][i][:, None], device=dev); self.label[s] = y[w][i]; self.y[s] = (y[w][i][:, None] == np.arange(10)).astype(np.int64); self.group[s] = rec[w][i]; self.len[s] = np.ones(len(i), int); self.usable[s] = np.arange(len(i))

    def clean(self, s, k, i):
        x = self.X[s, k][torch.as_tensor(i, device=self.dev)]; return x if k == 1 else x.float() / 255.

    def view(self, s, k, i, seed):
        x = self.clean(s, k, i); n = len(x); g = torch.Generator(self.dev).manual_seed(seed_of(seed, k)); u = lambda a, b: a + (b - a) * torch.rand(n, generator=g, device=self.dev)      # noqa: E731
        area, ratio, th = u(CROP[k], 1), torch.exp(u(math.log(3 / 4), math.log(4 / 3))), u(-ROT[k], ROT[k]) * math.pi / 180; w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1); cx, cy = u(-1, 1) * (1 - w), u(-1, 1) * (1 - h); c, q = th.cos(), th.sin()
        A = torch.stack([torch.stack([w * c, -w * q, cx], 1), torch.stack([h * q, h * c, cy], 1)], 1); x = F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False); return x + NOISE * torch.randn(x.shape, generator=g, device=self.dev)

    def pair(self, s, i, seed):
        """{modality: [view a; view b]}, independent draws"""
        return {k: torch.cat([self.view(s, k, i, seed_of(seed, 1)), self.view(s, k, i, seed_of(seed, 2))]) for k in (1, 2)}


def batches(data, mode, seed, epoch, s="train", b=None):
    """round j holds the j-th image (random order) of every recording; batches are cut inside a round, so no recording is repeated in a batch; the remainder of each round (other samples every epoch) is left out"""
    b = b or B; r = np.random.default_rng(seed_of(seed, epoch, 77)); g = data.group[s]; i = r.permutation(len(g)); o = np.argsort(g[i], kind="stable"); i = i[o]; gi = g[i]; rank = np.arange(len(i)) - np.maximum.accumulate(np.where(np.r_[True, gi[1:] != gi[:-1]], np.arange(len(i)), 0)); out = []
    for j in range(rank.max() + 1):
        q = r.permutation(i[rank == j]); out += [q[a:a + b] for a in range(0, len(q) - b + 1, b)]
    return [out[j] for j in r.permutation(len(out))]
