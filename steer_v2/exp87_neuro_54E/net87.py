"""Exp87: the V1 neuroimaging model (steer_neuro/model.py: two frozen 3D encoders, R and U adapters on the last stage and the final linear map, four heads) with the objective of 54E (exp53_realdata/obj53.py). Neither file is modified.
Same function as V1  : encoder output and heads at every preference (check87.py compares with SteerNeuroModel.embed_blocks)
Computed once        : everything before the first adapter is frozen and does not depend on the preference
h for the penalty    : the encoder output divided by its norm, as in every 54E run. The heads receive the output as in V1, not normalised
Base of encoder i    : the frozen weights of the adapted layers. They give the gradient norms that calibrate gamma_i; they are never updated"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); V1 = os.environ.get("STEER_NEURO_CODE") or os.path.abspath(os.path.join(HERE, "..", "..", "steer_neuro")); sys.path.insert(0, V1)
from model import SteerNeuroModel                                    # noqa: E402
from networks import LoRADualConv3d, LoRADualLinear                 # noqa: E402
from simplex import anneal, dim_readout, sample_preferences, simplex_grid      # noqa: E402,F401

sys.path.insert(0, os.path.join(HERE, "..", "exp53_realdata"))
import obj53 as O                                                   # noqa: E402

S, Q, E, C = O.S, O.Q, O.E, O.C; WRAP = (LoRADualConv3d, LoRADualLinear); VERT = {"C": C, "R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.)}
ARGS = dict(scope="last_stage", rank=4, rank_champo=None, rank_alma=None, rank_ratio=.15, rank_ratio_champo=None, rank_ratio_alma=None, alpha=None, alpha_champo=4., alpha_alma=.25, proj_dim=64, head_hidden=128, club_hidden=64, beta_club=1.)      # the V1 runs of the results table


class Head(nn.Module):
    def __init__(self, f): super().__init__(); self.f = f
    def forward(self, h): return F.normalize(self.f(h), dim=-1)


def split(enc):
    q = list(enc.convnet.encoder._modules.values()); i = min(j for j, c in enumerate(q) if isinstance(c, WRAP)); return q[:i], q[i:]


@torch.no_grad()
def trunk(enc, x):
    for c in split(enc)[0]: x = c(x)      # noqa: E701
    return x


def many(enc, x, wr, wu):
    """x: output of the frozen trunk (rows, ...); one R and one U weight per preference -> (preferences, rows, width)"""
    P, n, h, first = len(wr), len(x), x, True; row = lambda w, t: w.repeat_interleave(n).view(-1, *[1] * (t.dim() - 1)); sh = lambda w, t: w.view(-1, *[1] * t.dim())      # noqa: E731
    for c in split(enc)[1]:
        if isinstance(c, WRAP):
            if isinstance(c, LoRADualConv3d): o, r, u = c.base(h), c.A_r(c.B_r(h)), c.A_u(c.B_u(h))      # noqa: E701
            else: o, r, u = c.base(h), F.linear(F.linear(h, c.B_r), c.A_r), F.linear(F.linear(h, c.B_u), c.A_u)      # noqa: E701
            h = (o[None] + c.scale * (sh(wr, o) * r[None] + sh(wu, o) * u[None])).flatten(0, 1) if first else o + c.scale * (row(wr, o) * r + row(wu, o) * u); first = False
        else: h = c(h)      # noqa: E701
    return h.view(P, n, -1)


def encode_many(m, k, x, lams):
    t = lambda j: torch.tensor([float(v[j]) for v in lams], device=x.device, dtype=x.dtype); return many(m[f"enc_m{k}"], x, t(0), t(k))      # noqa: E731


def encode(m, k, x, lam): return encode_many(m, k, x, [lam])[0]


unit = lambda h: F.normalize(h, dim=-1)      # noqa: E731
base = lambda m, k: [p for c in split(m[f"enc_m{k}"])[1] if isinstance(c, WRAP) for p in c.base.parameters()]      # noqa: E731
_sh = O.shares, S.shares
O.encode_many, O.encode, S.base = encode_many, encode, base; O.shares = lambda h, k, ctx: _sh[0](unit(h), k, ctx); S.shares = lambda h, k, ctx: _sh[1](unit(h), k, ctx)


class base_grad:
    """the base weights take part in the graph only while gamma is measured"""
    def __init__(self, m): self.p = base(m, 1) + base(m, 2)
    def __enter__(self): [p.requires_grad_(True) for p in self.p]
    def __exit__(self, *_): [p.requires_grad_(False) for p in self.p]


def build(dev, **kw):
    """-> the V1 model and its view as the dictionary used by 54E (modality 1 = folding, 2 = tractography)"""
    M = SteerNeuroModel(**(ARGS | kw)).to(dev); return M, {"enc_m1": M.enc_champo, "enc_m2": M.enc_alma, "proj_r1": Head(M.r_champo), "proj_r2": Head(M.r_alma), "proj_u1": Head(M.u_champo), "proj_u2": Head(M.u_alma)}


def groups(m):
    """exclusive routing: each objective changes its own heads and its own adapters"""
    a = lambda k, f: S.family(m, k, f); h = lambda q: list(m[f"proj_{q}"].parameters()); return {"R": a(1, "r") + a(2, "r") + h("r1") + h("r2"), "U1": a(1, "u") + h("u1"), "U2": a(2, "u") + h("u2")}      # noqa: E731


@torch.no_grad()
def blocks(m, x, lams):
    """heads at every preference: {r1, u1, r2, u2}: (preferences, rows, 64)"""
    o = {}
    for k in (1, 2):
        h = encode_many(m, k, x[k], lams); o |= {f"{f}{k}": m[f"proj_{f}{k}"](h) for f in "ru"}
    return o
