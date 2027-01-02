"""Exp92: the neuroimaging encoders inside the exact Exp54E recipe. Nothing is added to the method; what came from V1 is replaced by what every Exp54E run uses.
adapters   scope last_stage or full (every convolution and the final linear map), rank = ratio x width, scale 2 (Exp54E: alpha 8 / rank 4). V1 had 0.1 to 0.2 for folding and 0.003 to 0.03 for tractography
base       frozen, or trained with the adapters as in Exp54E (start: the pretrained weights). Every objective trains the base it reaches, its own adapters and its own heads
h          encoder output divided by its norm, for the heads and for the penalty
Batch-normalisation statistics and dropout stay in evaluation mode. Encoders run in bfloat16, everything after them in 32 or 64 bits"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "exp87_neuro_54E"))
import net87 as N                                                    # noqa: E402

O, S, SCALE = N.O, N.S, 2.; _many, _base_grad = N.many, N.base_grad; is_ad = lambda n: n.rsplit(".", 1)[-1][:2] in ("A_", "B_") or any(q in n for q in (".A_r", ".B_r", ".A_u", ".B_u"))      # noqa: E731
fam = lambda n: "r" if ("A_r" in n or "B_r" in n) else "u"      # noqa: E731


def many(enc, x, wr, wu):
    """same function as net87.many (check92.py), one kernel per preference: base + scale (l_R A_r B_r + l_U A_u B_u), so no adapter activation is stored"""
    P, n, h, first = len(wr), len(x), x, True
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        for c in N.split(enc)[1]:
            if isinstance(c, N.LoRADualConv3d):
                with torch.autocast("cuda", enabled=False):
                    e = lambda A, B: torch.einsum("or,ri...->oi...", A.weight.flatten(1), B.weight); dr, du = e(c.A_r, c.B_r), e(c.A_u, c.B_u); K = [c.base.weight + c.scale * (wr[p] * dr + wu[p] * du) for p in range(P)]      # noqa: E731,E702
                b = c.base
                if hasattr(b, "calc_same_pad"):
                    q = [int(b.calc_same_pad(i=i, k=k, s=t, d=d)) for i, k, t, d in zip(h.shape[-3:], b.kernel_size, b.stride, b.dilation)]; h = F.pad(h, [v for j in (2, 1, 0) for v in (q[j] // 2, q[j] - q[j] // 2)]) if max(q) else h
                h = torch.cat([F.conv3d(h if first else h[p * n:(p + 1) * n], K[p], b.bias, b.stride, b.padding, b.dilation) for p in range(P)]); first = False
            elif isinstance(c, N.LoRADualLinear):
                with torch.autocast("cuda", enabled=False): dr, du = c.A_r @ c.B_r, c.A_u @ c.B_u; K = [c.base.weight + c.scale * (wr[p] * dr + wu[p] * du) for p in range(P)]      # noqa: E701,E702
                h = torch.cat([F.linear(h if first else h[p * n:(p + 1) * n], K[p], c.base.bias) for p in range(P)]); first = False
            else: h = c(h)      # noqa: E701
    return h.float().view(P, n, -1)


def encode_many(m, k, x, lams):
    x = x.to(next(m["proj_r1"].parameters()).device); t = lambda j: torch.tensor([float(v[j]) for v in lams], device=x.device, dtype=torch.float32); return F.normalize(N.many(m[f"enc_m{k}"], x.float(), t(0), t(k)), dim=-1)      # noqa: E731


class no_switch:
    """base weights already take part in the graph"""
    def __init__(self, m): pass
    def __enter__(self): pass
    def __exit__(self, *_): pass


def build(dev, scope="full", ratio=.15, base=False):
    M, m = N.build("cpu", scope=scope, rank_ratio=ratio)
    for e in (M.enc_champo, M.enc_alma):
        for c in e.modules():
            if isinstance(c, N.WRAP): c.scale = SCALE      # noqa: E701
        if base: [p.requires_grad_(True) for p in e.parameters()]      # noqa: E701
        e.eval()
    [p.requires_grad_(False) for c in (M.club_champo, M.club_alma) for p in c.parameters()]; M.to(dev)
    N.many, N.encode_many, O.encode_many = many, encode_many, encode_many; N.base_grad = no_switch if base else _base_grad; N.groups = groups; return M, m


def groups(m):
    enc = {k: [(n, p) for n, p in m[f"enc_m{k}"].named_parameters() if p.requires_grad] for k in (1, 2)}; f = lambda k, a: [p for n, p in enc[k] if not is_ad(n) or fam(n) == a]; h = lambda q: list(m[f"proj_{q}"].parameters())      # noqa: E731
    return {"R": f(1, "r") + f(2, "r") + h("r1") + h("r2"), "U1": f(1, "u") + h("u1"), "U2": f(2, "u") + h("u2")}
