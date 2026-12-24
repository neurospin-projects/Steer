"""Exp53: the sequence encoder of the earlier real-data runs (input projection + 5 pre-norm transformer layers, width 40, 5 attention heads, feed-forward 2048, dropout 0.1, no positional encoding; R and U adapters of rank 4 in the input projection and the feed-forward layers) with two repairs:
padded and dropped positions are excluded from attention, and the output is the mean over valid positions instead of the last position. The last input channel is the validity mask (data53.py)."""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("STEER_V1_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from pareto_ssl.networks import LoRADualLayer, ProjectionHead, _LoRATransformerLayer      # noqa: E402

D, DFF, NH, NL, RANK, PROJ = 40, 2048, 5, 5, 4, 64; ADAPTERS = ("A_r", "B_r", "A_u", "B_u"); is_ad = lambda n: any(a in n for a in ADAPTERS)      # noqa: E731


class MaskedEncoder(nn.Module):
    """plain = True: the adapters exist (same random draws, same starting tensors) but are never used or trained"""
    def __init__(self, n_features, plain=False):
        super().__init__(); self.inp_proj = LoRADualLayer(n_features, D, RANK); self.layers = nn.ModuleList([_LoRATransformerLayer(D, NH, DFF, LoRADualLayer, RANK, None) for _ in range(NL)]); self.plain = plain
        if plain:
            [p.requires_grad_(False) for n, p in self.named_parameters() if is_ad(n)]

    def tokens(self, x, w=(0.0, 0.0)):
        """w = (weight of the R adapters, weight of the U adapters): two numbers, or two tensors with one weight per row (several preferences in one pass)"""
        m = x[..., -1] > 0; assert bool(m.any(1).all()), "empty sequence"; pad = ~m; pad = None if not bool(pad.any()) else pad; w = [q.view(-1, 1, 1) if torch.is_tensor(q) else q for q in w]

        def lin(q, z):
            o = q.linear(z)
            return o if self.plain else o + q.scale * (w[0] * F.linear(F.linear(z, q.B_r), q.A_r) + w[1] * F.linear(F.linear(z, q.B_u), q.A_u))
        h = lin(self.inp_proj, x[..., :-1])
        for q in self.layers:
            n = q.norm1(h); h = h + q.dropout(q.self_attn(n, n, n, key_padding_mask=pad, need_weights=False)[0]); h = h + q.dropout(lin(q.ff2, F.relu(lin(q.ff1, q.norm2(h)))))
        return h, m

    def forward(self, x, w=(0.0, 0.0), normalise=True):
        h, m = self.tokens(x, w); h = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True); return F.normalize(h, dim=-1) if normalise else h


HEADS = ("r1", "r2", "u1", "u2"); NETS = ("enc_m1", "enc_m2") + tuple(f"proj_{k}" for k in HEADS)


def make(data, seed, dev, plain):
    """modality 1 = vision, 2 = text. The same seed gives the same starting tensors for every configuration"""
    import random
    import numpy as np
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    return {f"enc_m{k}": MaskedEncoder(data.dim[k], plain).to(dev) for k in (1, 2)} | {f"proj_{h}": ProjectionHead(D, PROJ).to(dev) for h in HEADS}


def encode(m, k, x, lam):
    return m[f"enc_m{k}"](x, (float(lam[0]), float(lam[k])))


def encode_many(m, k, x, lams):
    """several preferences in one pass -> (preferences, rows, width)"""
    P = len(lams); w = [torch.tensor([float(l_[j]) for l_ in lams], device=x.device, dtype=x.dtype).repeat_interleave(len(x)) for j in (0, k)]; return m[f"enc_m{k}"](x.repeat(P, 1, 1), w).view(P, len(x), -1)


def mode(m, train):
    [v.train(train) for v in m.values()]


def save(m, path):
    os.makedirs(path, exist_ok=True); [torch.save(v.state_dict(), os.path.join(path, f"{k}.pth")) for k, v in m.items()]


def load(m, path, dev="cuda"):
    [v.load_state_dict(torch.load(os.path.join(path, f"{k}.pth"), map_location=dev, weights_only=True)) for k, v in m.items()]; mode(m, False); return m
