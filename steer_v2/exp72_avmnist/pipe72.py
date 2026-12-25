"""Exp72: the unchanged STEER trainer (exp53_realdata/train53.py) and the unchanged baselines (exp58_realdata_steer/base58.py) on AV-MNIST. Replaced in memory:
data      data72.py
encoder   MultiBench's LeNet for each modality (image: 4 convolutions, 48 channels; audio: 6 convolutions, 192 channels; batch norm, ReLU, max pooling, global mean), then a linear map to 40 values, L2-normalised: the encoder of the earlier AV-MNIST runs
adapters  R and U, rank 4, scale 8/4 = 2, on every convolution and on the linear map (as on TriFeature); weight = W + 2 (l_R A_R B_R + l_U A_U B_U)
batch norm: statistics over the rows of all preferences of a pass, so that training and evaluation (running statistics) normalise every preference in the same way. The calibration of the penalty runs with the running statistics.
Heads 40 -> 40 -> 64, AdamW 3e-4 for all parameters, weight decay 1e-4, cosine, clipping 1, batch 128, 100 epochs: the settings of the own pipeline (Exp58)."""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H] + [os.path.join(H, "..", q) for q in ("exp58_realdata_steer", "exp53_realdata")]
import data72 as M                                                  # noqa: E402
import enc53 as N                                                   # noqa: E402
import obj53 as O                                                   # noqa: E402
import train53 as TR                                                # noqa: E402

RANK, ALPHA, EPOCHS, FIRST = 4, 8., 100, {3: 6, 5: 6}


class ConvAdapter(nn.Module):
    """same names and shapes of the factors as LoRADualLayer: dW = scale * A @ B, B (rank, in * k * k), A (out, rank), A = 0 at the start"""
    def __init__(self, a, b, k):
        super().__init__(); self.linear = nn.Conv2d(a, b, k, padding=k // 2, bias=False); nn.init.kaiming_uniform_(self.linear.weight); self.scale, self.shape = ALPHA / RANK, (RANK, a, k, k)
        for f in "ru":
            setattr(self, f"A_{f}", nn.Parameter(torch.zeros(b, RANK))); setattr(self, f"B_{f}", nn.Parameter(torch.randn(RANK, a * k * k) * .01))

    def merged(self, x, wr, wu):
        """x (rows, preferences * in, h, w) -> (rows, preferences * out, h, w): the weights of every preference in one grouped convolution"""
        d = lambda A, B: (A @ B).view(self.linear.weight.shape); P = len(wr); v = lambda w: w.view(-1, 1, 1, 1, 1); W = self.linear.weight[None] + self.scale * (v(wr) * d(self.A_r, self.B_r) + v(wu) * d(self.A_u, self.B_u)); shared = x.shape[1] == W.shape[2]      # noqa: E731
        return F.conv2d(x, W.flatten(0, 1), padding=self.linear.padding, groups=1 if shared else P)      # the first layer: one input for all preferences


class _Norm(torch.autograd.Function):
    """batch norm in training mode, exact formulas. The cuDNN gradient took 85 % of an update on these maps (few channels, large maps); sums run over the map first, then over the rows"""
    @staticmethod
    def forward(ctx, x, w, b, eps):
        av = lambda t: t.flatten(2).mean(2).mean(0); m = av(x); c = lambda t: t.view(1, -1, 1, 1); z = x - c(m); v = av(z * z); z = z / c((v + eps).sqrt()); ctx.save_for_backward(z, w, (v + eps).sqrt()); return z * c(w) + c(b), m, v      # noqa: E731

    @staticmethod
    def backward(ctx, g, *_):
        z, w, sd = ctx.saved_tensors; av = lambda t: t.flatten(2).mean(2).mean(0); c = lambda t: t.view(1, -1, 1, 1); k = z.numel() / z.shape[1]; a, q = av(g), av(g * z); return (g - c(a) - z * c(q)) * c(w / sd), q * k, a * k, None      # noqa: E731


def norm(bn, x):
    if not bn.training:
        return bn(x)
    y, m, v = _Norm.apply(x, bn.weight, bn.bias, bn.eps)
    with torch.no_grad():
        k = x.numel() / x.shape[1]; bn.running_mean.lerp_(m, bn.momentum); bn.running_var.lerp_(v * k / (k - 1), bn.momentum); bn.num_batches_tracked += 1
    return y


class Encoder(nn.Module):
    def __init__(self, layers, plain=False):
        super().__init__(); c = [1] + [FIRST[layers] * 2 ** j for j in range(layers + 1)]; self.plain = plain; self.convs = nn.ModuleList([ConvAdapter(c[j], c[j + 1], 5 if j == 0 else 3) for j in range(layers + 1)]); self.bns = nn.ModuleList([nn.BatchNorm2d(q) for q in c[1:]]); self.out = N.LoRADualLayer(c[-1], N.D, RANK, ALPHA)
        if plain:
            [p.requires_grad_(False) for n, p in self.named_parameters() if N.is_ad(n)]

    def many(self, x, wr, wu, normalise=True):
        """x (rows, 1, h, w), one R and one U weight per preference -> (preferences, rows, 40)"""
        P, n, h = len(wr), len(x), x
        for c, bn in zip(self.convs, self.bns):
            h = c.linear(h) if self.plain else c.merged(h, wr, wu); q = h.shape; h = F.max_pool2d(F.relu(norm(bn, h if self.plain else h.view(n * P, -1, *q[2:]))), 2); h = h if self.plain else h.view(n, q[1], *h.shape[2:])
        o = self.out; h = h.mean((2, 3))
        if self.plain:
            h = o.linear(h)[None].expand(P, -1, -1)
        else:
            h = h.view(n, P, -1).transpose(0, 1); w = lambda t: t.view(-1, 1, 1); h = o.linear(h) + o.scale * (w(wr) * F.linear(F.linear(h, o.B_r), o.A_r) + w(wu) * F.linear(F.linear(h, o.B_u), o.A_u))      # noqa: E731
        return F.normalize(h, dim=-1) if normalise else h

    def forward(self, x, normalise=True):
        o = torch.ones(1, device=x.device); return self.many(x, o * 0, o * 0, normalise)[0]

    def tokens(self, x):
        """CoMM fuses tokens: the last map of this LeNet is 1 x 1, so each modality gives one token"""
        h = self.forward(x, False)[:, None]; return h, torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)


def encode_many(m, k, x, lams):
    t = lambda j: torch.tensor([float(v[j]) for v in lams], device=x.device, dtype=x.dtype); return m[f"enc_m{k}"].many(x, t(0), t(k))      # noqa: E731


def encode(m, k, x, lam): return encode_many(m, k, x, [lam])[0]


_ends = TR.S.endpoints


def endpoints(m, *a):
    tr = m["enc_m1"].training; N.mode(m, False); o = _ends(m, *a); N.mode(m, tr); return o


def install(out=None):
    D = TR.D; N.MaskedEncoder, N.encode, N.encode_many, O.encode, O.encode_many = Encoder, encode, encode_many, encode, encode_many; TR.S.endpoints = endpoints; D.TASKS, D.EPOCHS, D.B, D.batches = {"avmnist": [f"digit {c}" for c in range(10)]}, {"avmnist": EPOCHS}, M.B, M.batches; q = []
    D.Real = lambda ds, dev="cuda", limit=0: q[0] if q else q.append(M.AVMNIST(dev)) or q[0]; TR.OUT = out or M.BASE; TR.CONFIG["SimCLR"] = ((0., .5, .5), False, "none"); TR.LIVE = (.1, .3, .5, .7, 1.)
