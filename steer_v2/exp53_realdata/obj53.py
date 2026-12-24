"""Objectives and gradient routing of STEER on real sequences, all preferences of an update in one forward pass. Same formulas as train48 / conditional.py / train54.py; check53.py compares losses and gradients with those functions.
acquisition   L_R  symmetric cross-modal InfoNCE of r1, r2 (first views);   L_Ui  SimCLR between the two views of ui, negatives weighted by the kernel on the other modality's reference (rho: 0 = ordinary SimCLR, 1 = fully conditional)
54E           P_i = gamma_i [l_R W(h_i) + l_Ui B(h_i)] / (V(h_i) + eps),  reaches encoder i only"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); [sys.path.insert(0, os.path.join(HERE, "..", q)) for q in ("steer_exp50", "steer_exp54")]
import train54 as S                                               # noqa: E402      calibration of gamma and the validated formulas
from enc53 import encode_many, encode, is_ad                         # noqa: E402

Q, E, TAU = S.Q, S.E, 0.1; OBJ = ("R", "U1", "U2"); C = tuple(S.C); GRID = [tuple(v) for v in S.GRID]


def l_r(z1, z2):
    s = z1 @ z2.transpose(1, 2) / TAU; n = s.shape[1]; t = torch.arange(n, device=s.device).repeat(len(s)); f = lambda q: F.cross_entropy(q.reshape(-1, n), t, reduction="none").view(len(s), n).mean(1)      # noqa: E731
    return (f(s) + f(s.transpose(1, 2))) / 2


def l_u(z, w):
    n2 = z.shape[1]; n = n2 // 2; s = z @ z.transpose(1, 2) / TAU; ng = E.neg_mask(n, z.device); s = s if w is None else s + torch.where(ng, w.clamp(min=1e-12).log(), torch.zeros_like(w))[None]; s = s.masked_fill(torch.eye(n2, dtype=torch.bool, device=z.device), float("-inf"))
    return F.cross_entropy(s.reshape(-1, n2), ((torch.arange(n2, device=z.device) + n) % n2).repeat(len(s)), reduction="none").view(len(s), n2).mean(1)


def shares(h, k, ctx):
    """V, W, B for every preference (first dimension of h)"""
    z = h.double(); d = (z * z).sum(-1); K = z @ z.transpose(1, 2); d = (d[:, :, None] + d[:, None] - 2 * K).clamp(min=0); K = .5 * K.pow(2) + .5 * sum(torch.exp(-d / (2 * s * ctx["med"][f"h{k}"])) for s in SCALES) / len(SCALES); ok = (ctx["im"][:, None] != ctx["im"][None]).to(K.dtype)
    V = 1 - ((K * ok).sum(-1) / ok.sum(1)).mean(-1); W = 1 - (ctx["nb"][k] * K).sum(-1).mean(-1); return V, W, V - W


from removal import SCALES                                         # noqa: E402


def groups(m, routed):
    """encoder and head parameters each objective may change. routed: exclusive (base + its own adapters); otherwise everything it reaches"""
    enc = {k: [(n, p) for n, p in m[f"enc_m{k}"].named_parameters() if p.requires_grad] for k in (1, 2)}; f = lambda k, a: [p for n, p in enc[k] if not routed or not is_ad(n) or f"_{a}" in n.rsplit(".", 1)[-1]]      # noqa: E731
    h = lambda q: list(m[f"proj_{q}"].parameters()); return {"R": f(1, "r") + f(2, "r") + h("r1") + h("r2"), "U1": f(1, "u") + h("u1"), "U2": f(2, "u") + h("u2")}      # noqa: E731


def acquisition(m, x, prefs, ctx):
    """x = {modality: [view a; view b]} -> per objective the loss at every preference where its weight is not zero, those weights, and the encoder outputs with their preferences"""
    n = len(ctx["im"]) // 2; H, ix = {}, {}
    for k in (1, 2):
        ix[k] = [j for j, l_ in enumerate(prefs) if l_[0] > 0 or l_[k] > 0]
        if ix[k]:
            H[k] = encode_many(m, k, x[k], [prefs[j] for j in ix[k]])
    sel = lambda k, on: torch.tensor([ix[k].index(j) for j in on], device=x[1].device); acq, w = {}, {}      # noqa: E731
    for o in OBJ:
        q = OBJ.index(o); on = [j for j, l_ in enumerate(prefs) if l_[q] > 0]
        if on:
            w[o] = torch.tensor([float(prefs[j][q]) for j in on], device=x[1].device)
            acq[o] = l_r(*(m[f"proj_r{k}"](H[k][sel(k, on)][:, :n]) for k in (1, 2))) if o == "R" else l_u(m[f"proj_u{q}"](H[q][sel(q, on)]), ctx["w"][q])
    return acq, w, H, ix


def add(ps, gs):
    for p, g in zip(ps, gs):
        if g is not None:
            p.grad = g.clone() if p.grad is None else p.grad + g


def step(m, G, prefs, x, ctx, gam):
    """adds the routed gradient of the mean over preferences to .grad"""
    acq, w, H, ix = acquisition(m, x, prefs, ctx); N, tot, L = len(prefs), {}, [(o, G[o], (w[o] * v).sum() / len(prefs)) for o, v in acq.items()]
    for k in H:
        if gam.get(k):
            V, W, B_ = shares(H[k], k, ctx); lr, lu = (torch.tensor([float(prefs[j][q]) for j in ix[k]], device=V.device, dtype=V.dtype) for q in (0, k)); L.append((f"P_{k}", [p for p in m[f"enc_m{k}"].parameters() if p.requires_grad], (gam[k] * (lr * W + lu * B_) / (V + Q.EPS)).sum() / N))
    for i, (o, ps, l_) in enumerate(L):
        add(ps, torch.autograd.grad(l_, ps, retain_graph=i < len(L) - 1, allow_unused=True)); tot[o] = l_.detach()
    return {o: float(v) for o, v in tot.items()}


def one(m, x1, x2, lam, ctx, need=False):
    """interface of train54.terms, so that its calibration (endpoints) and diagnostics (residual) run on this model"""
    x = {1: x1, 2: x2}; acq, _, H, _ = acquisition(m, x, [tuple(lam)], ctx); return {o: v[0] for o, v in acq.items()}, {}, {k: h[0] for k, h in H.items()}


S.terms = one


def conflicts(m, x, ctx):
    """read-only, centroid: gradients of the three acquisition losses on the shared base of each encoder: norms, cosine, and the parameter movement each would give"""
    a, _, H, _ = acquisition(m, x, [C], ctx); o = {}
    for k in (1, 2):
        b = S.base(m, k); g = {q: S.gr(a[q][0], b) for q in ("R", f"U{k}") if q in a}; o |= {f"gradient_base/L{q[0]}_M{k}": float(v.norm()) for q, v in g.items()}
        if len(g) == 2:
            o[f"gradient_base/cos_M{k}"] = S.cs(*g.values())
    return o
