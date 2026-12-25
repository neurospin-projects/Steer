"""Exp64: the official FactorCL (family F) and CoMM (family C) data pipelines behind the interface of data53.Real, so that the unchanged Exp58 trainer runs on them. Nothing is repaired here.
common   raw features (no scaling, constant features kept), samples without text dropped, sequences start at the first word, zeros appended up to the longest sequence of the batch, NO mask: padded and dropped positions stay visible (the mask channel is 1 everywhere)
F        first view = the clean sequence; second view, per sample and modality, one of {permute the frames, add noise 0.1, set 20 % of the frames to zero, nothing}, applied AFTER padding, padding included (multibench_model.augment_single)
C        two augmented views; per sample one coin (0.5) for frame dropping and one (0.5) for noise 0.1, both shared by the two modalities; the dropped fraction U(0, 0.8) and the dropped frames are drawn separately for each modality; applied BEFORE padding (MultiBenchAugmentations as executed)
batch    F: 32 (MOSI, MOSEI), 128 (UR-FUNNY, MUsTARD); C: 64. Random batches. Difference: the last incomplete batch of an epoch is left out (the trainer needs a fixed size)
Evaluation batches: dataset order and the batch size of the pipeline, as in the official code; the padding, hence the output, depends slightly on the batch."""
import os
import pickle
import sys
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "exp53_realdata")]; os.environ.setdefault("MB_DATA_CATALOG", os.path.join(HERE, "catalog_local.json"))
import data53 as D                                                  # noqa: E402

TASKS = {"humor": ["humor"], "sarcasm": ["sarcasm"], "mosi": ["sentiment"], "mosei_multitask": D.EMO}; EPOCHS = 100; affect = lambda ds: ds.startswith("mos")      # noqa: E731
BATCH = lambda fam, ds: 64 if fam == "C" else 32 if affect(ds) else 128      # noqa: E731


class Official:
    def __init__(self, ds, fam, dev="cuda"):
        self.ds, self.fam, self.dev, self.B, self.tasks = ds, fam, dev, BATCH(fam, ds), TASKS[ds]; raw = pickle.load(open(D.data_path(ds), "rb")); self.X, self.valid, self.obs, self.len, self.group, self.y, self.y_raw, self.key = {}, {}, {}, {}, {}, {}, {}, {}
        for s in D.SPLITS:
            d = raw[s]; T = np.asarray(d["text"], np.float32); keep = np.flatnonzero(np.asarray(d["text"]).reshape(len(T), -1).sum(1) != 0); T, V = T[keep], np.asarray(d["vision"], np.float32)[keep]; start = (T != 0).any(-1).argmax(1); n = T.shape[1] - start; ix = np.minimum(start[:, None] + np.arange(T.shape[1]), T.shape[1] - 1); ok = np.arange(T.shape[1])[None] < n[:, None]
            for k, q in ((1, V), (2, T)):
                q = np.take_along_axis(q, ix[..., None], 1) * ok[..., None]; self.X[s, k] = torch.tensor(q, device=dev); self.obs[s, k] = torch.tensor(np.abs(q).sum(-1) > 0, device=dev); self.key.setdefault(s, []).append(np.array([zlib.crc32(v.tobytes()) for v in q]))
            self.valid[s] = torch.tensor(ok, device=dev); self.len[s] = n; i = np.asarray(d["id"])[keep]; i = i.reshape(len(i), -1)[:, 0]; self.group[s] = np.array([str(v) for v in i]); lab = np.asarray(d["labels"], np.float32)[keep].reshape(len(keep), -1)[:, :len(self.tasks)]; self.y_raw[s] = lab; self.y[s] = (lab > 0).astype(np.int64)
        self.dim = {k: self.X["train", k].shape[-1] for k in (1, 2)}; self.usable = {s: np.arange(len(self.len[s])) for s in D.SPLITS}

    def _g(self, seed): return torch.Generator(self.dev).manual_seed(D.seed_of(seed))

    def _raw(self, s, i): i = torch.as_tensor(i, device=self.dev); L = int(self.valid[s][i].sum(1).max()); return self.valid[s][i, :L], {k: self.X[s, k][i, :L] for k in (1, 2)}

    @staticmethod
    def _seen(x): return torch.cat([x, torch.ones_like(x[..., :1])], -1)

    def clean(self, s, k, i): return self._seen(self._raw(s, i)[1][k])

    def augmented(self, s, i, seed):
        v, X = self._raw(s, i); g = self._g(seed); b, L = v.shape; r = lambda *z: torch.rand(*z, generator=g, device=self.dev); o = {}      # noqa: E731
        if self.fam == "C":
            drop, noisy, n = r(b) < .5, r(b) < .5, v.sum(1)
            for k, x in X.items():
                m = r(b, L).masked_fill(~v, 2.0).argsort(1).argsort(1) < (.8 * r(b) * n).round()[:, None]; x = x * ~(m & drop[:, None])[..., None]; e = .1 * torch.randn(x.shape, generator=g, device=self.dev); o[k] = x + e * (v & noisy[:, None])[..., None]
        else:
            for k, x in X.items():
                c = torch.randint(4, (b,), generator=g, device=self.dev); p = r(b, L).argsort(1); m = r(b, L).argsort(1).argsort(1) < L // 5; e = .1 * torch.randn(x.shape, generator=g, device=self.dev); z = torch.where((c == 0)[:, None, None], torch.take_along_dim(x, p[..., None], 1), x); z = z + e * (c == 1)[:, None, None]; o[k] = z * ~(m & (c == 2)[:, None])[..., None]
        return {k: self._seen(x) for k, x in o.items()}

    def view(self, s, k, i, seed): return self.augmented(s, i, seed)[k]

    def pair(self, s, i, seed):
        b = self.augmented(s, i, D.seed_of(seed, 2)); a = {k: self.clean(s, k, i) for k in (1, 2)} if self.fam == "F" else self.augmented(s, i, D.seed_of(seed, 1)); return {k: torch.cat([a[k], b[k]]) for k in (1, 2)}


def batches(data, mode, seed, epoch, s="train", b=None):
    b = data.B; i = np.random.default_rng(D.seed_of(seed, epoch, 77)).permutation(data.usable[s]); return [i[j:j + b] for j in range(0, len(i) - b + 1, b)]
