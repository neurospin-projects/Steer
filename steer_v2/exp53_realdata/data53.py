"""Exp53: repaired loader for UR-FUNNY (humor) and MOSEI multitask. The previous loaders are untouched. Everything is held as tensors on one device; every random choice comes from a generator that depends only on (seed, epoch, step, modality, view), never on the model.
A view is a tensor (batch, time, features + 1): the last channel is 1 on valid positions. Zeros in it = padding or dropped frame: excluded from attention and pooling (enc53.py).
  valid     positions from the first word to the end of the stored sequence (the raw files pad at the FRONT)
  observed  valid positions whose raw feature vector is not all zero. A valid but unobserved frame (no face found; unknown word) is a genuine observation of absence: it stays a token, with the value 0
  scaling   per feature, mean and SD of the OBSERVED TRAINING frames; features that never vary are set to 0; clipped at +-5
  views     per modality and per view independently: a fraction U(0, 0.8) of the valid positions is removed (CoMM: set to zero), at least one stays, and one observed frame stays if there was one; Gaussian noise on the observed frames that stay"""
import json
import os
import pickle
import sys
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("STEER_V1_ROOT") or os.path.abspath(os.path.join(HERE, "..", "..")); sys.path.insert(0, ROOT)
from pareto_ssl.multibench.affect_data import data_path            # noqa: E402

B, DROP, NOISE = 128, (0.0, 0.8), 0.37                              # NOISE in SD of a feature: 0.1 / 0.27, the noise CoMM adds to text relative to the SD of a text feature; the same relative strength for every modality
EMO = ["sentiment", "happy", "sad", "anger", "surprise", "disgust", "fear"]; TASKS = {"humor": ["humor"], "mosei_multitask": EMO}; SPLITS = ("train", "valid", "test"); CACHE = os.path.join(os.environ.get("STEER_V2_OUT") or os.path.join(ROOT, "icml_outputs"), "exp53", "cache"); EPOCHS = {"humor": 100, "mosei_multitask": 200}      # epochs of all earlier runs


def seed_of(*k):
    """one 63-bit seed per tuple of integers"""
    return int(np.random.SeedSequence([int(v) for v in k]).generate_state(1, np.uint64)[0] >> 1)


class Real:
    def __init__(self, ds, dev="cuda", limit=0):
        self.ds, self.dev = ds, dev; cache = os.path.join(CACHE, f"{ds}.pt")
        if not limit and os.path.exists(cache):                        # the arrays computed below, saved once
            self.__dict__.update(torch.load(cache, map_location=dev, weights_only=False)); self.dev = dev; return
        raw = pickle.load(open(data_path(ds), "rb")); self.X, self.valid, self.obs, self.len, self.group, self.y, self.key = {}, {}, {}, {}, {}, {}, {}; self.tasks = TASKS[ds]; tmp = {}
        for s in SPLITS:
            d = raw[s]; T, V = np.asarray(d["text"], np.float32), np.asarray(d["vision"], np.float32); keep = np.flatnonzero(np.asarray(d["text"]).reshape(len(T), -1).sum(1) != 0)      # MultiBench rule: samples without text are dropped
            keep = keep[:limit] if limit else keep; T, V = T[keep], V[keep]; nz = np.abs(T).sum(-1) > 0; start = nz.argmax(1); n = T.shape[1] - start; ix = np.minimum(start[:, None] + np.arange(T.shape[1]), T.shape[1] - 1); ok = np.arange(T.shape[1])[None] < n[:, None]
            tmp[s] = [np.take_along_axis(q, ix[..., None], 1) * ok[..., None] for q in (V, T)]; self.valid[s] = torch.tensor(ok, device=dev); self.len[s] = n; i = np.asarray(d["id"])[keep]
            self.group[s] = np.array([str(v) for v in i[:, 0]]) if ds != "humor" else np.array([f"{float(v):.0f}" for v in np.ravel(i)]); lab = np.asarray(d["labels"], np.float32)[keep].reshape(len(keep), -1); self.y[s] = (lab[:, :len(self.tasks)] > 0).astype(np.int64)
            self.key[s] = [np.array([zlib.crc32(q[j].tobytes()) for j in range(len(q))]) for q in tmp[s]]      # to recognise samples with identical content
        self.stats = []
        for k in (0, 1):
            o = np.abs(tmp["train"][k]).sum(-1) > 0; f = tmp["train"][k][o].astype(np.float64); mu, sd = f.mean(0), f.std(0); live = sd > 1e-6; self.stats.append(dict(features=len(sd), constant=int((~live).sum())))
            for s in SPLITS:
                q = tmp[s][k]; o = np.abs(q).sum(-1) > 0; z = np.where(live, (q - mu) / np.where(live, sd, 1), 0).clip(-5, 5) * o[..., None]; self.X[s, k + 1] = torch.tensor(z, dtype=torch.float32, device=dev); self.obs[s, k + 1] = torch.tensor(o, device=dev)
        self.dim = {k: self.X["train", k].shape[-1] for k in (1, 2)}; self.usable = {s: np.flatnonzero((self.obs[s, 1].any(1) & self.obs[s, 2].any(1)).cpu().numpy()) for s in SPLITS}      # both modalities have at least one observed frame
        if not limit:
            os.makedirs(CACHE, exist_ok=True); t = f"{cache}.{os.getpid()}"; torch.save({k: v for k, v in self.__dict__.items() if k != "dev"}, t); os.replace(t, cache)

    def clean(self, s, k, i):
        i = torch.as_tensor(i, device=self.dev); L = int(self.valid[s][i].sum(1).max()); return torch.cat([self.X[s, k][i, :L], self.valid[s][i, :L, None].float()], -1)

    def view(self, s, k, i, seed, info=None):
        i = torch.as_tensor(i, device=self.dev); L = int(self.valid[s][i].sum(1).max()); v, o, x = self.valid[s][i, :L], self.obs[s, k][i, :L], self.X[s, k][i, :L]; g = torch.Generator(self.dev).manual_seed(seed_of(seed, k)); n = v.sum(1)
        f = DROP[0] + (DROP[1] - DROP[0]) * torch.rand(len(i), generator=g, device=self.dev); stay = (n - (f * n).round()).clamp(min=1); r = torch.rand(v.shape, generator=g, device=self.dev); pick = torch.where(o, r, -1.0).argmax(1); r = r.masked_fill(~v, -1.0); r[torch.arange(len(i), device=self.dev), pick] += o.any(1).float() * 2
        rank = r.argsort(1, descending=True).argsort(1); m = v & (rank < stay[:, None]); e = NOISE * torch.randn(x.shape, generator=g, device=self.dev); z = (x + e * o[..., None]) * m[..., None]
        if info is not None:
            info.update(mask=m, obs=o, valid=v, signal=(x[m & o] ** 2).mean(), noise=(e[m & o] ** 2).mean())
        return torch.cat([z, m[..., None].float()], -1)

    def pair(self, s, i, seed):
        """{modality: [view a; view b]}: four independent draws"""
        return {k: torch.cat([self.view(s, k, i, seed_of(seed, 1)), self.view(s, k, i, seed_of(seed, 2))]) for k in (1, 2)}


def batches(data, mode, seed, epoch, s="train", b=B):
    """list of index arrays of size b. standard: random. controlled: batches of one exact length; what is left of every length is sorted by length and cut into batches of neighbouring lengths. Fewer than b samples are left out per epoch"""
    g = np.random.default_rng(seed_of(seed, epoch, 77)); i = g.permutation(data.usable[s]); full = lambda q: [q[j:j + b] for j in range(0, len(q) - b + 1, b)]      # noqa: E731
    if mode == "standard":
        return full(i)
    n = data.len[s][i]; out, rest = [], []
    for v in np.unique(n):
        q = i[n == v]; c = len(q) // b * b; out += full(q[:c]); rest.append(q[c:])
    rest = np.concatenate(rest); r = len(rest) % b; rest = rest if r == 0 else np.delete(rest, g.choice(len(rest), r, replace=False)); out += full(rest); return [out[j] for j in g.permutation(len(out))]
