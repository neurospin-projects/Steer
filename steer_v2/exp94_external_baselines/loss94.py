"""Exp94: the objectives of DeCUR (ECCV 2024, github.com/zhu-xlab/DeCUR f190e9a) and FOCAL (NeurIPS 2023, github.com/tomoyoshki/focal f6a989e), and supervised contrastive learning (Khosla et al. 2020). Equality with the released code, values and gradients: check94.py
DeCUR      intra-modal redundancy reduction on all dimensions for each modality; across modalities the common dimensions are driven to the identity and the unique ones to zero; L = (L_M1 + L_M2 + (L_com + L_uni) / 2) / 3, lambda 0.0051; the cross-modal term uses the first view only (released code)
           projector 8192-8192-8192 (no bias, batch norm, ReLU), ONE projector for both modalities: the released code builds its two projectors from the same layers, the paper describes two. `sep` = two projectors. Common dimensions: 80 %, the value the authors recommend without a search
FOCAL      projector Linear-ReLU-Linear to 256 per modality, first half shared, second half private. Shared: NT-Xent between modalities in each view; private: NT-Xent between views in each modality (temperature 0.07); orthogonality (cosine, weight 3) shared-private and private-private; temporal ranking (margin 1, weight 5): samples of one sequence of 4 closer on average than samples of different sequences
CrossSelf  Cross+Self as released with CoMM (github.com/Duplums/CoMM f1fc87f, losses/cross_self_loss.py): NT-Xent between the modalities + 1/2 (NT-Xent between the two views, modality 1 + modality 2), temperature 0.1, one head per modality for both terms, used downstream through its encoders. Here the cross term takes the first augmented view, as every method of our pipelines; released: the original sample
FOCALnoTemp  the variant FOCAL-noTemp of the paper: the same without the ranking term, for data without a time order between samples"""
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ = 4


def corr(a, b):
    n = lambda z: (z - z.mean(0)) / (z.var(0, unbiased=False) + 1e-5).sqrt(); return n(a).T @ n(b) / len(a)      # noqa: E731


def off(c): return c.pow(2).sum() - c.diagonal().pow(2).sum()


def decur(a1, b1, a2, b2, common, lam=.0051):
    """a, b: the two views; 1, 2: the modalities"""
    one = lambda c: (c.diagonal() - 1).pow(2).sum() + lam * off(c); c = corr(a1, a2); u = c[common:, common:]; return (one(corr(a1, b1)) + one(corr(a2, b2)) + (one(c[:common, :common]) + u.diagonal().pow(2).sum() + lam * off(u)) / 2) / 3      # noqa: E731


def ntx(a, b, t):
    """(sequences, positions, width): only samples at the same position are compared"""
    z = F.normalize(torch.cat([a, b]).transpose(0, 1), dim=-1); n = len(a); s = z @ z.transpose(1, 2) / t; s = s.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=s.device), float("-inf")); y = (torch.arange(2 * n, device=s.device) + n) % (2 * n); return F.cross_entropy(s.reshape(-1, 2 * n), y.repeat(len(s)))


def rank(z, margin=1.):
    b, q, d = z.shape; x = z.reshape(b * q, d); m = 1 - torch.eye(b * q, device=z.device, dtype=z.dtype); D = ((torch.cdist(x, x) * m).view(b, q, b, q).sum((1, 3))) / m.view(b, q, b, q).sum((1, 3)); return (D.diagonal()[:, None] - D + margin).clamp(min=0)[~torch.eye(b, dtype=torch.bool, device=z.device)].mean()


def focal(a1, b1, a2, b2, seq=1, temporal=False, t=.07):
    V = [[z.view(-1, seq, z.shape[-1]) for z in v] for v in ((a1, a2), (b1, b2))]; h = a1.shape[-1] // 2; sh, pr = [[z[..., :h] for z in v] for v in V], [[z[..., h:] for z in v] for v in V]; o = lambda x, y: F.cosine_similarity(x.reshape(-1, h), y.reshape(-1, h)).clamp(min=0).mean()      # noqa: E731
    l_ = sum(ntx(*v, t) for v in sh) + sum(ntx(pr[0][k], pr[1][k], t) for k in (0, 1)) + 3 * sum(o(s[0], p[0]) + o(s[1], p[1]) + o(*p) for s, p in zip(sh, pr)); return l_ + 5 * sum(rank(z) for v in V for z in v) if temporal else l_


def crossself(a1, b1, a2, b2, t=.1, scale=1.):
    n = lambda a, b: ntx(a[:, None], b[:, None], t); return n(a1, a2) + scale * .5 * (n(a1, b1) + n(a2, b2))      # noqa: E731


def clip(a, b, s):
    """the CLIP loss with its trained scale, as released with CoMM"""
    k = s.exp().clamp(max=100) * F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T; y = torch.arange(len(a), device=a.device); return (F.cross_entropy(k, y) + F.cross_entropy(k.T, y)) / 2


def supcon(z, y, t=.1):
    """z (2 n, d) norm 1, y (2 n): L_out of the paper"""
    n = len(z); me = torch.eye(n, dtype=torch.bool, device=z.device); s = (z @ z.T / t).masked_fill(me, float("-inf")); lp = (s - s.logsumexp(1, keepdim=True)).masked_fill(me, 0.); p = (y[:, None] == y[None]) & ~me; return -((lp * p).sum(1) / p.sum(1)).mean()


def small(q, k=1024):
    """AV-MNIST and MOSEI only (55,000 images or 16,000 clips x 16,384 columns do not fit in the probe): each projection of DeCUR through one fixed random orthogonal map to 1,024 columns. No fit, no label. The input of the projector has 40 columns there"""
    z = [torch.cat([q[f"c{j}"], q[f"x{j}"]], 1) for j in (1, 2)]
    if "Q" not in small.__dict__: g = torch.Generator().manual_seed(94); small.Q = torch.linalg.qr(torch.randn(z[0].shape[1], k, generator=g))[0]      # noqa: E701,E702
    return torch.cat([F.normalize(v, dim=1) @ small.Q.to(v) for v in z], 1)


NAMES = ("DeCUR", "DeCURsep", "DeCUR50", "DeCUR90", "FOCAL", "FOCALnoTemp", "CrossSelf", "CrossSelf2h")


def mlp(q, h=1024, o=256): return nn.Sequential(nn.Linear(q, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Linear(h, o))


class Net(nn.Module):
    """two encoders and the projectors of the method. raw(k, x): output of encoder k before its normalisation"""
    def __init__(s, method, encs, d, raw):
        super().__init__(); s.e, s.method, s._raw = nn.ModuleList(encs), method, raw; d = (d, d) if isinstance(d, int) else tuple(d); s.dec = method.startswith("DeCUR")
        if s.dec:
            K = 8192; s.common = round(K * int(re.sub(r"\D", "", method) or 80) / 100); mk = lambda q: nn.Sequential(nn.Linear(q, K, bias=False), nn.BatchNorm1d(K), nn.ReLU(), nn.Linear(K, K, bias=False), nn.BatchNorm1d(K), nn.ReLU(), nn.Linear(K, K, bias=False)); one = mk(d[0]); s.p = nn.ModuleList([one, mk(d[1]) if "sep" in method or d[0] != d[1] else one])      # noqa: E731
        elif method == "CrossSelf2h": s.p = nn.ModuleList([mlp(q) for q in d]); s.c = nn.ModuleList([nn.Linear(q, 512, bias=False) for q in d]); s.t = nn.Parameter(torch.tensor(1 / .07).log())      # noqa: E701,E702      variant described in the text of the CoMM paper: the CLIP projectors and loss of `Cross`, and separate heads for the two within-modality terms
        elif method == "CrossSelf": s.p = nn.ModuleList([mlp(q) for q in d])      # noqa: E701
        else: s.common = 128; s.p = nn.ModuleList([nn.Sequential(nn.Linear(q, 256), nn.ReLU(), nn.Linear(256, 256)) for q in d])      # noqa: E701

    def heads(s, x): h = [s._raw(e, v, k) for k, (e, v) in enumerate(zip(s.e, x))]; return h, [p(v) for p, v in zip(s.p, h)]      # noqa: E702,E704

    def loss(s, x):
        """x: one tensor per modality, view a then view b"""
        h = [s._raw(e, v, k) for k, (e, v) in enumerate(zip(s.e, x))]; n = len(h[0]) // 2; z = [[p(v[:n]), p(v[n:])] for p, v in zip(s.p, h)]      # each view passes the batch norm of the projector alone, as released
        if s.method == "CrossSelf": return crossself(*z[0], *z[1])      # noqa: E701
        if s.method == "CrossSelf2h": one = lambda q: ntx(q[0][:, None], q[1][:, None], .1); return clip(s.c[0](h[0][:n]), s.c[1](h[1][:n]), s.t) + .5 * (one(z[0]) + one(z[1]))      # noqa: E701,E702,E731
        return decur(*z[0], *z[1], s.common) if s.dec else focal(*z[0], *z[1], SEQ if s.method == "FOCAL" else 1, s.method == "FOCAL")

    def represent(s, x):
        h, z = s.heads(x); o = dict(h1=F.normalize(h[0], dim=-1), h2=F.normalize(h[1], dim=-1), cat=torch.cat(z, 1))
        if s.method[:9] == "CrossSelf": return o      # noqa: E701      one head, no common or unique part
        c = s.common; return dict(**o, c1=z[0][:, :c], x1=z[0][:, c:], c2=z[1][:, :c], x2=z[1][:, c:])      # c: common or shared part, x: unique or private part
