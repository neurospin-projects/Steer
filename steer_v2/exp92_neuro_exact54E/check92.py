"""Exp92 checks: the merged encoder equals net87.many (values and gradients, 64 bits), routing, zero penalty gradient at the centroid"""
import torch

import net92 as X

N, O = X.N, X.O; torch.manual_seed(0); M, m = X.build("cuda", "full", .15, True); amp = torch.autocast
for p in M.parameters():
    if p.requires_grad: p.data += 1e-3 * torch.randn_like(p)      # noqa: E701
P = [(.5, .25, .25), (0., 1., 0.), (.25, .0, .75)]; x = {1: torch.rand(4, 1, 38, 36, 49).cuda(), 2: torch.rand(4, 1, 80, 72, 104).cuda()}; torch.autocast = lambda *a, **k: amp("cuda", enabled=False)
M.double()
for k in (1, 2):
    w = lambda j: torch.tensor([q[j] for q in P], dtype=torch.float64).cuda(); ps = [p for p in m[f"enc_m{k}"].parameters()]; o, g = [], []      # noqa: E731
    for f in (X._many, X.many): h = f(m[f"enc_m{k}"], x[k].double(), w(0), w(k)).double(); v = (h * torch.arange(h.shape[-1]).cuda().cos()).sum(); o.append(h); g.append(torch.cat([t.flatten() for t in torch.autograd.grad(v, ps)]))      # noqa: E701,E702
    print(k, "values", float((o[0] - o[1]).norm() / o[0].norm()), "gradients", float((g[0] - g[1]).norm() / g[0].norm())); assert (o[0] - o[1]).norm() < 1e-4 * o[0].norm() and (g[0] - g[1]).norm() < 1e-3 * g[0].norm()
M.float(); torch.autocast = amp; w = lambda j: torch.tensor([q[j] for q in P]).cuda(); h16 = X.many(m["enc_m1"], x[1], w(0), w(1)); print("bfloat16 against 32 bits, folding", float((h16 - X._many(m["enc_m1"], x[1], w(0), w(1))).norm() / h16.norm()))
G = N.groups(m); nm = {id(p): n for n, p in M.named_parameters()}
for o, ps in G.items(): q = [nm[id(p)] for p in ps]; bad = [n for n in q if ("_r." in n or n.endswith("_r")) and o != "R" and "enc" in n or ("_u." in n or n.endswith("_u")) and o == "R" and "enc" in n]; print(o, len(q), "wrong family:", bad[:3]); assert not bad      # noqa: E701,E702
im = torch.arange(2, device="cuda").repeat(2); ctx = dict(im=im, med={"h1": torch.tensor(1.).cuda(), "h2": torch.tensor(1.).cuda()}, w={1: None, 2: None}); R = {k: m[f"proj_r{k}"](N.encode(m, k, x[k], O.C)).detach() for k in (1, 2)}; ctx["nb"] = {k: N.Q.neighbours(R[3 - k], im) for k in (1, 2)}
for lam in (O.C, (1., 0., 0.)):
    h = N.encode_many(m, 1, x[1], [lam]); V, W, B = O.shares(h, 1, ctx); P_ = ((lam[0] * W + lam[1] * B) / (V + 1e-6)).sum(); g = torch.autograd.grad(P_, [p for p in m["enc_m1"].parameters()], allow_unused=True); print("penalty gradient at", [round(v, 2) for v in lam], float(sum(t.norm() for t in g if t is not None)))
