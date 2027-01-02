"""Exp93 checks on real subjects: merged encoder = net87.many (64 bits), mixed precision against 32 bits (gradients of the whole update), routing at each vertex, penalty cancelling at the centroid, P and 54E start equal"""
import numpy as np
import torch
from torch.utils.data import DataLoader

import net93 as X
from paired_dataset import PairedSkeletonDataset, paired_subjects

N, O, S, C = X.N, X.O, X.S, X.C; B = 12; torch.manual_seed(0); np.random.seed(0); s = paired_subjects()[:-16]; ca, cb, aa, ab, _ = next(iter(DataLoader(PairedSkeletonDataset(subjects=s[:B]), batch_size=B, num_workers=6))); x = {1: torch.cat([ca, cb]).cuda(), 2: torch.cat([aa, ab]).cuda()}
m, p_ = X.build("cuda", 4, 5), X.build("cuda", 4, 5, True); d = [float((a - b).abs().max()) for a, b in zip([t for q in X.state(m).values() for t in q.values()], [t for q in X.state(p_).values() for t in q.values()])]; print("P and 54E start equal", max(d)); assert max(d) == 0
with torch.no_grad(): d = max(float((X.encode(m, k, x[k], C) - X.encode(p_, k, x[k], C)).abs().max()) for k in (1, 2)); print("same function at the start", d); assert d < 1e-3      # noqa: E701,E702
del p_; torch.manual_seed(1)
for k in (1, 2):
    for n, p in m[f"enc_m{k}"].named_parameters():
        if X.fam(n) != "base": p.data += 2e-2 * torch.randn_like(p)      # noqa: E701
P = [(.5, .25, .25), (0., 1., 0.), (.25, 0., .75)]; X.AMP["on"] = False
for k in (1, 2):
    e = m[f"enc_m{k}"].double(); w = lambda j: torch.tensor([q[j] for q in P], dtype=torch.float64).cuda(); ps = list(e.parameters()); o, g = [], []      # noqa: E731
    for f in (N.many, X.many): h = f(e, x[k][:4].double(), w(0), w(k)); o.append(h.detach()); g.append(torch.cat([t.flatten() for t in torch.autograd.grad((h * torch.arange(h.shape[-1]).cuda().cos()).sum(), ps)]))      # noqa: E701,E702
    v, q = float((o[0] - o[1]).norm() / o[0].norm()), float((g[0] - g[1]).norm() / g[0].norm()); print(f"encoder {k}: merged against original, values {v:.1e}, gradients {q:.1e}"); assert max(v, q) < 1e-6; e.float()      # noqa: E702
im = torch.arange(B, device="cuda").repeat(2); ctx = dict(im=im); nm = {id(p): (k, n) for k in X.NETS for n, p in m[k].named_parameters()}


def update(prefs, gam, chunk=9, tf=False):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf; q = X.update(m, X.groups(m), prefs, x, ctx, gam, chunk); return q, {id(p): None if p.grad is None else p.grad.clone() for p in X.trained(m)}


with torch.no_grad(): R = {k: m[f"proj_r{k}"](X.encode(m, k, x[k], C)) for k in (1, 2)}; H = {k: X.encode(m, k, x[k], C) for k in (1, 2)}      # noqa: E701,E702
ctx |= dict(w={k: X.S.E.kernel(R[3 - k], .5) for k in (1, 2)}, nb={k: S.Q.neighbours(R[3 - k], im) for k in (1, 2)}, med={f"h{k}": S.Q.median_sqdist(H[k]) for k in (1, 2)}, kernel="combo")
gm = {1: .3, 2: .3}; q32, g32 = update(P, gm); print("losses, 32 bits", {k: round(v, 5) for k, v in q32.items()})
for name, kw, amp in (("32 bits, groups of two preferences (used)", dict(chunk=2), False), ("TF32 (rejected)", dict(tf=True), False), ("bfloat16 convolutions (rejected)", dict(), True)):
    X.AMP["on"] = amp; q, g = update(P, gm, **kw); X.AMP["on"] = False; o = {}
    for k in (1, 2):
        for f in ("base", "r", "u"): i = [j for j, (e, n) in nm.items() if e == f"enc_m{k}" and X.fam(n) == f]; a, b = (torch.cat([t[j].flatten() for j in i]) for t in (g32, g)); o[f"{f}{k}"] = round(float((a - b).norm() / a.norm()), 5)      # noqa: E701,E702
    print(f"{name}: relative gradient error {o}"); assert "rejected" in name or max(o.values()) < .01
for v, on in (("R", {"base1", "base2", "r1", "r2", "proj_r1", "proj_r2"}), ("U1", {"base1", "u1", "proj_u1"}), ("U2", {"base2", "u2", "proj_u2"})):
    _, g = update([N.VERT[v]], {1: .3, 2: .3}); got = {(X.fam(nm[j][1]) + nm[j][0][-1]) if nm[j][0].startswith("enc") else nm[j][0] for j, t in g.items() if t is not None and float(t.abs().max()) > 0}; print("receives a gradient at", v, sorted(got)); assert got == on
r = S.residual(m, x[1], x[2], ctx); print("penalty at the centroid over its W part alone", {k[-12:]: round(v, 5) for k, v in r.items()})
