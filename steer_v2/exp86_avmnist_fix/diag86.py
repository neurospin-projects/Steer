"""Exp86, part 1: why does L_U1 rise at the centroid in 54E on AV-MNIST? Existing checkpoints, training and validation recordings only; no digit label, no test sample.
A  incentive: at the vertex R, W/V of the penalty when a common offset is added to the raw encoder outputs of A1 (nothing about the samples changes), kernel as trained (plain) and on centred outputs; share of the penalty gradient that is a common shift; learned against shuffled neighbours
B  head or encoder: fresh u1 heads trained on the FROZEN encoder: 'centroid' (that preference only), 'joint' (the 15 preferences, weights l_U1, as in training), 'joint_centred' (the same, every preference centred and rescaled with training statistics first)
    python3 diag86.py --model 54E@42 [--root exp72|exp85/exp72]"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "exp72_avmnist")]
import pipe72 as P                                                  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--root", default="exp72"); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--out", required=True); a = ap.parse_args()
P.install(P.M.BASE); D, N, O, TR, S, Q, E = P.TR.D, P.N, P.O, P.TR, P.TR.S, P.O.Q, P.O.E; dev, t0 = "cuda", time.time(); name, sd = a.model.split("@"); sd = int(sd)
data = D.Real("avmnist", dev); m = N.load(N.make(data, sd, dev, False), os.path.join(os.path.dirname(P.M.BASE), a.root, "exp58", "runs", "avmnist", f"{name}_s{sd}")); [p.requires_grad_(False) for v in m.values() for p in v.parameters()]
GRID = [tuple(v) for v in O.GRID]; VERT = TR.VERT; ON = [v for v in GRID if v[1] > 0]; im = torch.arange(128, device=dev).repeat(2); R = dict(model=a.model, root=a.root); use = data.usable["valid"]; VB = [use[j:j + 128] for j in range(0, len(use) - 127, 128)]
ref = lambda k, x: m[f"proj_r{k}"](N.encode(m, k, x[k], O.C))      # noqa: E731
with torch.no_grad():
    buf = {1: [], 2: []}; tr = D.batches(data, "standard", sd, 500)
    for t in range(8):
        x = data.pair("train", tr[t], D.seed_of(sd, 500, t)); [buf[k].append(ref(k, x)) for k in (1, 2)]
    s1 = E.calibrate(buf[2])                                         # bandwidth of the negatives of L_U1: reference of the other modality


def centred(h): return F.normalize(h - h.mean(-2, keepdim=True), dim=-1)


def share(h, k, nb, med): V, W, _ = S.Q.decompose(S.Q.gram(h, med, "combo"), nb, im); return W / (V + Q.EPS), V      # noqa: E702


# ---- A
A = {}
for k in (1, 2):
    acc = {}
    for t in range(8, 16):
        x = data.pair("train", tr[t], D.seed_of(sd, 500, t)); lam = VERT["R"]
        with torch.no_grad():
            wr, wu = (torch.tensor([float(v)], device=dev) for v in (lam[0], lam[k])); z = m[f"enc_m{k}"].many(x[k], wr, wu, False)[0]; nb = Q.neighbours(ref(3 - k, x), im); sh = Q.shuffled(nb, 128, torch.Generator(dev).manual_seed(t)); d = F.normalize(z.mean(0), dim=0); rms = (z - z.mean(0)).pow(2).sum(1).mean().sqrt(); gen = F.normalize(torch.randn(len(d), generator=torch.Generator(dev).manual_seed(5), device=dev), dim=0)
        for c in (0, 1, 3, 10, 30):
            for dn, u in (("mean", d), ("random", gen)):
                for kn, f in (("plain", lambda q: F.normalize(q, dim=-1)), ("centred", lambda q: centred(F.normalize(q, dim=-1)))):
                    y = (z + c * rms * u).detach().requires_grad_(True); h = f(y); med = Q.median_sqdist(h.detach()); p, V = share(h, k, nb, med); g, = torch.autograd.grad(p, y); com = float(len(g) * g.mean(0).pow(2).sum() / g.pow(2).sum()); q = share(h.detach(), k, sh, med)[0]; acc.setdefault(f"{kn}/{dn}/{c}", []).append([float(p), float(V), com, float(q), float(g.norm() * rms)])
    A[k] = {n: np.mean(v, 0).round(5).tolist() for n, v in acc.items()}
R["A_columns"] = ["W/V", "V", "common share of gradient", "W/V shuffled neighbours", "gradient x rms"]; R["A"] = A; print("A", f"{time.time() - t0:.0f} s", flush=True)


# ---- B
def many(x, lams): return N.encode_many(m, 1, x[1], lams)      # noqa: E704


with torch.no_grad():
    st = []
    for t in range(16, 20):
        st.append(many(data.pair("train", tr[t], D.seed_of(sd, 500, t)), ON + [O.C]))
    st = torch.cat(st, 1); MU, SD = st.mean(1, keepdim=True), (st - st.mean(1, keepdim=True)).pow(2).sum(-1, keepdim=True).mean(1, keepdim=True).sqrt()
W_ = torch.tensor([v[1] for v in ON], device=dev, dtype=torch.float32)


def fresh(s):
    torch.manual_seed(s); return N.ProjectionHead(N.D, N.PROJ).to(dev)


arms = {n: fresh(1000 + sd) for n in ("centroid", "joint", "joint_centred")}; opts = {n: torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-4) for n, h in arms.items()}; sch = {n: torch.optim.lr_scheduler.CosineAnnealingLR(o, a.steps) for n, o in opts.items()}
step, ep = 0, 600
while step < a.steps:
    for t, i in enumerate(D.batches(data, "standard", sd, ep)):
        if step == a.steps: break      # noqa: E701
        x = data.pair("train", i, D.seed_of(sd, ep, t))
        with torch.no_grad():
            h = many(x, ON + [O.C]); w = E.kernel(ref(2, x), s1); hc = (h - MU) / SD
        for n, f in (("centroid", lambda q: O.l_u(q(h[-1:]), w).sum()), ("joint", lambda q: (O.l_u(q(h[:-1]), w) * W_).sum() / 15), ("joint_centred", lambda q: (O.l_u(q(hc[:-1]), w) * W_).sum() / 15)):
            opts[n].zero_grad(); f(arms[n]).backward(); opts[n].step(); sch[n].step()
        step += 1
    ep += 1
B = {}
with torch.no_grad():
    PS = {n: v for n, v in VERT.items()}; mu = {}
    zz = torch.cat([many(data.pair("train", tr[t], D.seed_of(sd, 500, t)), list(PS.values())) for t in range(16, 20)], 1); mu, sdv = zz.mean(1, keepdim=True), (zz - zz.mean(1, keepdim=True)).pow(2).sum(-1, keepdim=True).mean(1, keepdim=True).sqrt()
    for t, i in enumerate(VB):
        x = data.pair("valid", i, D.seed_of(98, t)); h = many(x, list(PS.values())); w = E.kernel(ref(2, x), s1)
        for n, q in [("trained", m["proj_u1"])] + list(arms.items()):
            B.setdefault(n, []).append(O.l_u(q((h - mu) / sdv if n == "joint_centred" else h), w).tolist())
R["B"] = {n: dict(zip(PS, np.mean(v, 0).round(4).tolist())) for n, v in B.items()}; R["seconds"] = round(time.time() - t0); os.makedirs(a.out, exist_ok=True); json.dump(R, open(os.path.join(a.out, f"{a.root.split('/')[0]}_{a.model}.json"), "w"), indent=1); print("B", R["B"], R["seconds"], "s", flush=True)
