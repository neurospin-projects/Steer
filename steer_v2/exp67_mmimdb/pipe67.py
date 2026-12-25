"""Exp67: the unchanged STEER trainer (exp53_realdata/train53.py: objectives, exclusive routing, 15 preferences per update, conditioning, encoder penalty, calibration) on MM-IMDb, in the training environment of CoMM. What is replaced, in memory:
data        data67.py (CoMM's augmentations and frozen backbones)
encoder     one per modality: CoMM's own fusion block (class token, one pre-norm attention layer with 8 heads, width 768, feed-forward 3072, QuickGELU, final norm, same initial distributions) applied to the tokens of ONE modality, output L2-normalised.  Padded word pieces are masked.  R and U adapters (rank 4, scale 8/4 = 2, as on TriFeature) on its six linear maps: query, key, value, output, two feed-forward
            only the class token is computed: with one layer, the other outputs are never used (check67.py: equal to CoMM's class)
heads       the STEER heads (Linear, ReLU, Linear, L2), 768 -> 768 -> 128, as wide at the output as on TriFeature
optimiser   CoMM's: AdamW 1e-4 (adapters at the same rate), weight decay 0.01 on matrices only, linear warm-up from 1e-6 over 10 epochs, cosine to 1e-6, no gradient clipping, batch 64, 100 epochs"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp53_realdata")]
import data67 as M                                                  # noqa: E402
import enc53 as N                                                   # noqa: E402
import obj53 as O                                                   # noqa: E402
import train53 as TR                                                # noqa: E402

W, HEAD, RANK, ALPHA, PROJ, EPOCHS, LR, WD, WARM, LOW = 768, 8, 4, 8.0, 128, 100, 1e-4, 0.01, 10, 1e-6; _AdamW, _clip = torch.optim.AdamW, torch.nn.utils.clip_grad_norm_; MAPS = ("q", "k", "v", "o", "fc", "proj")


class Encoder(nn.Module):
    def __init__(self, n_features=W, plain=False):
        super().__init__(); self.plain = plain; self.cls = nn.Parameter(torch.randn(1, 1, W)); self.ln1, self.ln2, self.norm = nn.LayerNorm(W), nn.LayerNorm(W), nn.LayerNorm(W)
        for n, (a, b, sd) in dict(q=(W, W, W ** -.5), k=(W, W, W ** -.5), v=(W, W, W ** -.5), o=(W, W, (2 * W) ** -.5), fc=(W, 4 * W, (2 * W) ** -.5), proj=(4 * W, W, (2 * W) ** -.5)).items():
            q = N.LoRADualLayer(a, b, RANK, ALPHA); nn.init.normal_(q.linear.weight, std=sd); setattr(self, n, q)
            if n in "qkvo":
                nn.init.zeros_(q.linear.bias)
        if plain:
            [p.requires_grad_(False) for n, p in self.named_parameters() if N.is_ad(n)]

    def parts(self, q, z):
        """base, R and U adapter outputs of one linear map"""
        return (q.linear(z),) if self.plain else (q.linear(z), q.scale * F.linear(F.linear(z, q.B_r), q.A_r), q.scale * F.linear(F.linear(z, q.B_u), q.A_u))

    def lin(self, q, z, w):
        """z: (preferences, rows, width)"""
        p = self.parts(q, z); return p[0] if self.plain else p[0] + w[0] * p[1] + w[1] * p[2]

    def many(self, x, wr, wu, normalise=True):
        """x (rows, tokens, 769), one R and one U weight per preference -> (preferences, rows, 768)"""
        n, P, m, w = len(x), len(wr), x[..., -1] > 0, (wr.view(-1, 1, 1), wu.view(-1, 1, 1)); c = self.cls.expand(n, 1, W); z = self.ln1(torch.cat([c, x[..., :-1]], 1)); ok = torch.cat([torch.ones_like(m[:, :1]), m], 1); split = lambda t: t.view(n, -1, HEAD, W // HEAD).transpose(1, 2)      # noqa: E731
        q = self.lin(self.q, z[None, :, 0].expand(P, n, W), w).view(P, n, HEAD, -1); K, V = [split(t) for t in self.parts(self.k, z)], [split(t) for t in self.parts(self.v, z)]; g = (None, wr.view(-1, 1, 1, 1), wu.view(-1, 1, 1, 1)); mix = lambda f, T: sum(f(t) if j is None else j * f(t) for j, t in zip(g, T))      # noqa: E731      the adapters enter linearly: no copy of the tokens for each preference
        a = (mix(lambda t: torch.einsum("pnhd,nhld->pnhl", q, t), K) / math.sqrt(W // HEAD)).masked_fill(~ok[None, :, None], float("-inf")).softmax(-1); h = self.cls.view(1, 1, W) + self.lin(self.o, mix(lambda t: torch.einsum("pnhl,nhld->pnhd", a, t), V).flatten(2), w)
        f = self.lin(self.fc, self.ln2(h), w); h = self.norm(h + self.lin(self.proj, f * torch.sigmoid(1.702 * f), w)); return F.normalize(h, dim=-1) if normalise else h


def encode_many(m, k, x, lams):
    t = lambda j: torch.tensor([float(v[j]) for v in lams], device=x.device, dtype=x.dtype); return m[f"enc_m{k}"].many(x, t(0), t(k))      # noqa: E731


def encode(m, k, x, lam):
    return encode_many(m, k, x, [lam])[0]


def lr_at(e, total=EPOCHS):
    """closed form of the released LinearWarmupCosineAnnealingLR"""
    return LOW + e * (LR - LOW) / max(1, WARM - 1) if e < WARM else LOW + .5 * (LR - LOW) * (1 + math.cos(math.pi * (e - WARM) / (total - WARM)))


def install(out):
    D = TR.D; N.MaskedEncoder, N.D, N.PROJ, N.encode, N.encode_many, O.encode, O.encode_many = Encoder, W, PROJ, encode, encode_many, encode, encode_many
    D.TASKS = {"mmimdb": list(M.SHOW)}; D.EPOCHS = {"mmimdb": EPOCHS}; D.B = M.B; D.batches = M.batches; D.Real = lambda ds, dev="cuda", limit=0: M.MMIMDB(dev); TR.OUT = out; TR.LIVE = (.1, .3, .5, .7, 1.); TR.CONFIG["SimCLR"] = ((0., .5, .5), False, "none")


def official_optimisation():
    def adamw(params, **_):
        p = list(params); return _AdamW([dict(params=[q for q in p if q.ndim >= 2], weight_decay=WD), dict(params=[q for q in p if q.ndim < 2], weight_decay=0.0)], lr=LR)
    torch.optim.AdamW = adamw; torch.optim.lr_scheduler.CosineAnnealingLR = lambda o, T_max: torch.optim.lr_scheduler.LambdaLR(o, Rate(T_max)); torch.nn.utils.clip_grad_norm_ = lambda p, _: _clip(p, float("inf"))


class Rate:
    def __init__(self, total): self.total = total
    def __call__(self, e): return lr_at(e, max(self.total, WARM + 1)) / LR
