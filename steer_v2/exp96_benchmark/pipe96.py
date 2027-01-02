"""Exp96: the unchanged STEER trainer (exp53_realdata/train53.py: P, A1, 54E, SimCLR, shared) and the unchanged baseline trainer (exp58_realdata_steer/base58.py) on Vision & Touch. Replaced in memory: data (data96.py) and encoders:
image     ResNet-18 from random weights, global average, 512 values (released contact configuration)
force     5 causal convolutions, 512 values;   proprioception  4 linear layers, 512 values: the released encoders (models/robotics.py)
adapters  R and U, rank 4, scale 8/4 = 2, on EVERY convolution and linear map, as on TriFeature: W + 2 (l_R A_R B_R + l_U A_U B_U). Batch norm: statistics over the rows of all preferences of a pass (Exp72)
Full precision: in bf16 the gradient differs (cosine .93). Four heads 512 -> 512 -> 128. AdamW 3e-4 for all parameters, weight decay 1e-4, cosine, clipping 1, batch 128 (own pipeline). CoMM and InfMasking: AdamW 1e-4, weight decay 1e-2, constant, as released for this dataset; same number of updates."""
import os, sys, types      # noqa: E401

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H] + [os.path.join(H, "..", q) for q in ("exp58_realdata_steer", "exp53_realdata")]
import data96 as M                                                  # noqa: E402
import enc53 as N                                                   # noqa: E402
import obj53 as O                                                   # noqa: E402
import train53 as TR                                                # noqa: E402

RANK, ALPHA, EPOCHS, AMP = 4, 8., 30, [False]; N.D, N.PROJ = 512, 128


class Ad(nn.Module):
    """a convolution or linear map and its two adapters: dW = scale A B, B (rank, in * kernel), A (out, rank), A = 0 at the start. holder.w = (weights of R, of U), one per preference; rows are ordered preference by preference. first: the input is common to all preferences"""
    def __init__(s, op, holder, first=False):
        super().__init__(); s.linear, s.scale, s.first, s.__dict__["h"] = op, ALPHA / RANK, first, holder; w = op.weight
        for f in "ru": setattr(s, f"A_{f}", nn.Parameter(torch.zeros(len(w), RANK))); setattr(s, f"B_{f}", nn.Parameter(torch.randn(RANK, w[0].numel()) * .01))      # noqa: E701,E702

    def forward(s, x):
        y, o = s.linear(x), s.linear
        if s.h.w is None: return y      # noqa: E701
        B, A = torch.cat([s.B_r, s.B_u]).view(2 * RANK, *o.weight.shape[1:]), torch.cat([s.A_r, s.A_u], 1) * s.scale; lin = isinstance(o, nn.Linear); b = F.linear(x, B) if lin else o._conv_forward(x, B, None); P = len(s.h.w[0]); v = torch.stack([s.h.w[0], s.h.w[1]], 1).repeat_interleave(RANK, 1)
        if s.first: b, y = b.repeat(P, *[1] * (b.ndim - 1)), y.repeat(P, *[1] * (y.ndim - 1))      # noqa: E701
        b = b * v.repeat_interleave(len(b) // P, 0).view(len(b), -1, *[1] * (b.ndim - 2)).to(b.dtype); return y + (F.linear(b, A) if lin else getattr(F, f"conv{b.ndim - 2}d")(b, A.view(*A.shape, *[1] * (b.ndim - 2))))


class Cut(nn.Module):
    def forward(s, x): return x[..., :-1]


def fit(net, holder):
    """adapters on every map of the network"""
    n = 0
    for m in list(net.modules()):
        for k, c in list(m.named_children()):
            if isinstance(c, (nn.Conv2d, nn.Conv1d, nn.Linear)) and not isinstance(m, Ad): setattr(m, k, Ad(c, holder, n == 0)); n += 1      # noqa: E701,E702
    return net


def body(kind):
    if kind == "image": r = resnet18(weights=None); r.fc = nn.Identity(); return r.to(memory_format=torch.channels_last)      # noqa: E701,E702
    L, c = [], [6, 16, 32, 64, 128, 512] if kind == "force" else [8, 32, 64, 128, 512]
    for a, b in zip(c, c[1:]): L += ([nn.Conv1d(a, b, 2, 2, padding=1), Cut()] if kind == "force" else [nn.Linear(a, b)]) + [nn.LeakyReLU(.1)]      # noqa: E701
    return nn.Sequential(*L)


class Encoder(nn.Module):
    def __init__(self, kind, plain=False):
        super().__init__(); self.kind, self.plain = kind, plain; self.__dict__["h"] = types.SimpleNamespace(w=None); self.net = fit(body(kind), self.h)
        if plain: [p.requires_grad_(False) for n, p in self.named_parameters() if N.is_ad(n)]      # noqa: E701

    def maps(self, x):
        """image: 512 x 4 x 4 maps before the average (CoMM, InfMasking), plain"""
        r = self.net; self.h.w = None
        with torch.autocast("cuda", torch.bfloat16, enabled=AMP[0]): x = r.maxpool(r.relu(r.bn1(r.conv1(x.contiguous(memory_format=torch.channels_last))))); return r.layer4(r.layer3(r.layer2(r.layer1(x)))).float()      # noqa: E701,E702

    def many(self, x, wr, wu, normalise=True):
        """(rows, ...) and one R and one U weight per preference -> (preferences, rows, 512)"""
        P, n = len(wr), len(x); self.h.w = None if self.plain else (wr, wu); x = x.contiguous(memory_format=torch.channels_last) if self.kind == "image" else x.transpose(1, 2) if self.kind == "force" else x
        with torch.autocast("cuda", torch.bfloat16, enabled=AMP[0] and self.kind == "image"): h = self.net(x)      # noqa: E701
        self.h.w = None; h = h.float().flatten(1); h = h[None].expand(P, -1, -1) if self.plain else h.view(P, n, -1); return F.normalize(h, dim=-1) if normalise else h

    def forward(self, x, normalise=True): o = torch.ones(1, device=x.device); return self.many(x, o * 0, o * 0, normalise)[0]      # noqa: E702


def encode_many(m, k, x, lams):
    t = lambda j: torch.tensor([float(v[j]) for v in lams], device=x.device, dtype=x.dtype); return m[f"enc_m{k}"].many(x, t(0), t(k))      # noqa: E731


def encode(m, k, x, lam): return encode_many(m, k, x, [lam])[0]


_ends = TR.S.endpoints


def endpoints(m, *a):
    tr = m["enc_m1"].training; N.mode(m, False); o = _ends(m, *a); N.mode(m, tr); return o


def install(out, released=False):
    D = TR.D; N.MaskedEncoder, N.encode, N.encode_many, O.encode, O.encode_many = Encoder, encode, encode_many, encode, encode_many; TR.S.endpoints = endpoints; D.TASKS, D.EPOCHS, D.B, D.batches = {k: list(M.CLS) for k in ("vtf", "vtp", "avmnist")}, {k: EPOCHS for k in ("vtf", "vtp")}, M.B, M.batches; q = []
    D.Real = lambda ds, dev="cuda", limit=0: q[0] if q else q.append(M.VT(ds, dev, released)) or q[0]; TR.OUT = out; TR.CONFIG["SimCLR"] = ((0., .5, .5), False, "none"); TR.LIVE = (.1, .3, .5, .7, 1.)


# ---- baselines: the nets of base58.py with the widths of this dataset; CoMM and InfMasking with the released fusion and token adapters
def baselines(ds):
    import base58 as B
    import inf94 as I
    R = I.released(); ad = [R["adapter"](512, 1, 1, dim_tokens=512, image_size=4), nn.Identity()]; HP = dict(vtf=(.1, 1., .5, 4, I.W5), vtp=(.1, 1., .7, 6, None))[ds]      # run_scripts/multibench_run.sh: visionandtouch, visionandtouch-bin
    tok = lambda net, k, x: (net.a[k](net.e[k].maps(x)) if k == 0 else net.e[k](x, normalise=False)[:, None], None)      # noqa: E731      touch: one token of 512, the released SimpleFeaturesInputAdapter
    I.build = lambda encs, d, name, norm=None: I.InfNet(encs, 512, HP, tok, ad)

    class CoMM(nn.Module):
        def __init__(s, encs):
            super().__init__(); import importlib; pk = types.ModuleType("models"); pk.__path__ = [os.path.join(B.D.ROOT, "CoMM", "models")]; sys.modules["models"] = pk; T = importlib.import_module("models.mmfusion").FusionTransformer
            s.e, s.a, s.fusion = nn.ModuleList(encs), nn.ModuleList(ad), T(512, 8, 1, "concat", "cls", False, 0., batch_first=True); s.head = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 256))

        def encode(s, x): q = [tok(s, k, v)[0] for k, v in enumerate(x)]; return [s.fusion(z) for z in ([q[0]], [q[1]], q)]      # noqa: E702
    B.CoMMNet = CoMM; F_ = B.FactorCLNet; B.FactorCLNet = lambda encs: F_(encs, d=512); return B
