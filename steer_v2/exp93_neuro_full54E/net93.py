"""Exp93: full Exp54E on the two neuroimaging encoders. Audit against the original code: EXP93_audit_*.md
encoders   pretrained 3D networks, every weight trained; R and U adapters in every convolution and in the final linear map, rank 4, scale 2 (alpha 8 / rank 4), A = 0, B ~ N(0, 0.01)
heads      Linear(d, d), ReLU, Linear(d, 128), norm 1: the head of the TriFeature and MM-IMDb runs.  h: encoder output divided by its norm.  z = [r1, u1, r2, u2], 512 values, at every preference
P          the same starting tensors; adapters never used or trained; centroid weights; every objective trains all it reaches
Batch normalisation: pretrained running statistics, fixed and common to all preferences; its weights are trained; dropout off (the TriFeature encoder has neither)
Precision  32 bits with the PyTorch default of the original TriFeature runs (TF32 in convolutions, full precision elsewhere). Rounding error of the gradient: at most 0.5 % of the variance between mini-batches (precision93.py). bfloat16 tested and rejected (check93.py)
Memory     the preferences of an update are processed in groups of two and their gradients added with the right weights: the same gradient, no negative lost, because no loss compares two preferences"""
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "exp87_neuro_54E"))
import net87 as N                                                    # noqa: E402
from pareto_ssl.networks import ProjectionHead                        # noqa: E402     (the original head)

O, S, C = N.O, N.S, N.O.C; HEADS = ("r1", "u1", "r2", "u2"); AMP = dict(on=False); SCALE, PROJ = 2., 128; torch.backends.cudnn.benchmark = True; torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = True, False
fam = lambda n: "r" if ("A_r" in n or "B_r" in n) else "u" if ("A_u" in n or "B_u" in n) else "base"      # noqa: E731
layers = lambda enc: [(n, c) for n, c in enc.convnet.encoder._modules.items() if isinstance(c, N.WRAP)]      # noqa: E731


def deltas(c):
    """effective R and U updates of one layer, scale included"""
    if isinstance(c, N.LoRADualLinear): return c.scale * (c.A_r @ c.B_r), c.scale * (c.A_u @ c.B_u)      # noqa: E701
    e = lambda A, B: torch.einsum("or,ri...->oi...", A.weight.flatten(1), B.weight); return c.scale * e(c.A_r, c.B_r), c.scale * e(c.A_u, c.B_u)      # noqa: E731,E702


def many(enc, x, wr, wu, plain=False):
    """x (rows, 1, ...), one R and one U weight per preference -> (preferences, rows, width), not normalised. One merged kernel per preference; equal to net87.many (check93.py)"""
    P, n, h, first = len(wr), len(x), x.contiguous(memory_format=torch.channels_last_3d), True
    for c in enc.convnet.encoder._modules.values():
        if isinstance(c, N.WRAP):
            lin = isinstance(c, N.LoRADualLinear); b = c.base; d = None if plain else deltas(c); K = [b.weight if plain else b.weight + wr[p] * d[0] + wu[p] * d[1] for p in range(P)]
            if lin: h = h.to(b.weight.dtype)      # noqa: E701
            elif hasattr(b, "calc_same_pad"):
                q = [int(b.calc_same_pad(i=i, k=k, s=t, d=e)) for i, k, t, e in zip(h.shape[-3:], b.kernel_size, b.stride, b.dilation)]; h = F.pad(h, [v for j in (2, 1, 0) for v in (q[j] // 2, q[j] - q[j] // 2)]) if max(q) else h
            f = (lambda a, k: F.linear(a, k, b.bias)) if lin else (lambda a, k: F.conv3d(a, k, b.bias, b.stride, b.padding, b.dilation))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP["on"] and not lin): h = torch.cat([f(h if first else h[p * n:(p + 1) * n], K[p]) for p in range(P)]); first = False      # noqa: E701,E702
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP["on"]): h = c(h)      # noqa: E701
    return h.view(P, n, -1)


def raw(m, k, x, lams):
    e = m[f"enc_m{k}"]; q = next(e.parameters()); w = lambda j: torch.tensor([float(v[j]) for v in lams], device=q.device, dtype=q.dtype); return many(e, x.to(q.device, non_blocking=True).to(q.dtype), w(0), w(k), m.get("plain", False))      # noqa: E731


def encode_many(m, k, x, lams): return F.normalize(raw(m, k, x, lams), dim=-1)


def encode(m, k, x, lam): return encode_many(m, k, x, [lam])[0]


base = lambda m, k: [p for n, p in m[f"enc_m{k}"].named_parameters() if fam(n) == "base"]      # noqa: E731
O.encode_many, O.encode, S.base = encode_many, encode, base; O.shares, S.shares = N._sh                       # the original functions: h already has norm 1


def build(dev, rank=4, seed=0, plain=False):
    """the same seed gives the same starting tensors for P, A1 and 54E"""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); M, _ = N.build("cpu", scope="full", rank=rank, rank_ratio=None, alpha=None, alpha_champo=None, alpha_alma=None); m = {"enc_m1": M.enc_champo, "enc_m2": M.enc_alma}
    for k, e in ((1, M.enc_champo), (2, M.enc_alma)):
        for _, c in layers(e): assert c.rank == rank; c.scale = SCALE      # noqa: E701,E702
        for n, p in e.named_parameters(): p.requires_grad_(not (plain and fam(n) != "base"))      # noqa: E701
        e.eval(); d = dict(layers(e))["Linear"].base.out_features
        for f in "ru": m[f"proj_{f}{k}"] = ProjectionHead(d, PROJ)      # noqa: E701
    for v in m.values(): v.to(dev, memory_format=torch.channels_last_3d)      # noqa: E701
    if plain: m["plain"] = True      # noqa: E701
    return m


NETS = ("enc_m1", "enc_m2", "proj_r1", "proj_u1", "proj_r2", "proj_u2"); state = lambda m: {k: m[k].state_dict() for k in NETS}; load = lambda m, d: [m[k].load_state_dict(d[k]) for k in NETS]      # noqa: E731
trained = lambda m: [p for k in NETS for p in m[k].parameters() if p.requires_grad]      # noqa: E731


def groups(m):
    """exclusive routing of Exp54E: each objective trains the base it reaches, its own adapters and its own heads (P has no adapters in use)"""
    f = lambda k, a: [p for n, p in m[f"enc_m{k}"].named_parameters() if p.requires_grad and fam(n) in ("base", a)]; h = lambda q: list(m[f"proj_{q}"].parameters()); return {"R": f(1, "r") + f(2, "r") + h("r1") + h("r2"), "U1": f(1, "u") + h("u1"), "U2": f(2, "u") + h("u2")}      # noqa: E731


@torch.no_grad()
def features(m, x, lams):
    """{h1, h2, r1, u1, r2, u2}: (preferences, rows, width). Every head is read at every preference"""
    o = {}
    for k in (1, 2): h = encode_many(m, k, x[k], lams); o[f"h{k}"] = h; o |= {f"{f}{k}": m[f"proj_{f}{k}"](h) for f in "ru"}      # noqa: E701,E702
    return o


def update(m, G, prefs, x, ctx, gam, chunk=2):
    """O.step (original) in groups of preferences: leaves the gradient of the mean over all of them in .grad"""
    ps, tot, acc = trained(m), {}, {}
    for a in range(0, len(prefs), chunk):
        q = prefs[a:a + chunk]; f = len(q) / len(prefs)
        for p in ps: p.grad = None      # noqa: E701
        for o, v in O.step(m, G, q, x, ctx, gam).items(): tot[o] = tot.get(o, 0.) + f * v      # noqa: E701
        for p in ps:
            if p.grad is not None: acc[id(p)] = p.grad * f if id(p) not in acc else acc[id(p)].add_(p.grad, alpha=f)      # noqa: E701
    for p in ps: p.grad = acc.get(id(p))      # noqa: E701
    return tot
