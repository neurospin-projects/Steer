"""Exp86, part 1b: where does the common offset of 54E come from, and does it disappear when batch norm uses the statistics of each preference instead of the pooled ones? Existing checkpoints, no digit label, no test sample.
S  variance of the normalised outputs, raw norm, mean/spread per layer (after convolution, in units of the pooled batch-norm standard deviation), at C, R, U1, U2, for pooled (as trained) and per-preference statistics
K  W/V at R with the bandwidth used in training (median at the centroid), plain and centred outputs
B  fresh u1 heads on the frozen encoder: pooled, pooled + centred, per-preference batch norm; each trained on the centroid only and on the 15 preferences
    python3 diag86b.py --model 54E@42 --out ..."""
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
P.install(P.M.BASE); D, N, O, TR, Q, E = P.TR.D, P.N, P.O, P.TR, P.O.Q, P.O.E; dev, t0 = "cuda", time.time(); name, sd = a.model.split("@"); sd = int(sd)
data = D.Real("avmnist", dev); m = N.load(N.make(data, sd, dev, False), os.path.join(os.path.dirname(P.M.BASE), a.root, "exp58", "runs", "avmnist", f"{name}_s{sd}")); [p.requires_grad_(False) for v in m.values() for p in v.parameters()]
VERT = TR.VERT; PS = list(VERT); ON = [tuple(v) for v in O.GRID if v[1] > 0]; ALL = ON + list(VERT.values()); im = torch.arange(128, device=dev).repeat(2); use = data.usable["valid"]; VB = [use[j:j + 128] for j in range(0, len(use) - 127, 128)]; tr = D.batches(data, "standard", sd, 500); MODE, LOG = {"v": "pooled"}, []; plain_norm = P.norm


def norm(bn, x):
    """x (rows x preferences, channels, h, w), rows first"""
    q = x.view(-1, MODE["P"], *x.shape[1:]); mu, va = q.mean((0, 3, 4)), q.var((0, 3, 4), unbiased=False)
    if MODE.get("log"): sd_ = (bn.running_var + bn.eps).sqrt(); LOG.append([((mu - bn.running_mean) / sd_).pow(2).mean(1).sqrt().tolist(), (va.sqrt() / sd_).mean(1).tolist()])      # noqa: E701,E702
    if MODE["v"] == "pooled": return plain_norm(bn, x)      # noqa: E701
    c = lambda t: t[None, :, :, None, None]; return ((q - c(mu)) / c((va + bn.eps).sqrt()) * bn.weight.view(1, 1, -1, 1, 1) + bn.bias.view(1, 1, -1, 1, 1)).reshape(x.shape)      # noqa: E731


P.norm = norm


def enc(k, x, lams, v="pooled", raw=False, log=False):
    MODE.update(v=v, P=len(lams), log=log); wr, wu = (torch.tensor([float(q[j]) for q in lams], device=dev) for j in (0, k)); return m[f"enc_m{k}"].many(x[k], wr, wu, not raw)


cen = lambda h: F.normalize(h - h.mean(-2, keepdim=True), dim=-1)      # noqa: E731
ref = lambda k, x: m[f"proj_r{k}"](enc(k, x, [O.C])[0])      # noqa: E731
R = dict(model=a.model, root=a.root)
with torch.no_grad():
    s1 = E.calibrate([ref(2, data.pair("train", tr[t], D.seed_of(sd, 500, t))) for t in range(8)]); T, K = {}, {}
    for k in (1, 2):
        for v in ("pooled", "own"):
            Z = torch.cat([enc(k, data.pair("train", tr[t], D.seed_of(sd, 500, t)), list(VERT.values()), v, True, v == "pooled") for t in range(4)], 1); h = F.normalize(Z, dim=-1); T[f"{v}/M{k}"] = {p: [round(float(1 - h[j].mean(0).pow(2).sum()), 4), round(float(Z[j].norm(dim=1).mean()), 2)] for j, p in enumerate(PS)}
        n = len(m[f"enc_m{k}"].bns); L = np.array(LOG).reshape(4, n, 2, 4).mean(0); LOG.clear(); T[f"layers/M{k}"] = {p: dict(offset=L[:, 0, j].round(2).tolist(), spread=L[:, 1, j].round(2).tolist()) for j, p in enumerate(PS)}
        for t in range(8, 16):
            x = data.pair("train", tr[t], D.seed_of(sd, 500, t)); h = enc(k, x, [O.C, VERT["R"]]); nb = Q.neighbours(ref(3 - k, x), im)
            for kn, f in (("plain", lambda q: q), ("centred", cen)):
                g = f(h); med = Q.median_sqdist(g[0]); V, W, _ = Q.decompose(Q.gram(g[1], med, "combo"), nb, im); K.setdefault(f"{kn}/M{k}", []).append([float(W / V), float(V)])
R["S"], R["K"] = T, {k: np.mean(v, 0).round(4).tolist() for k, v in K.items()}; print(json.dumps(R["S"]), R["K"], f"{time.time() - t0:.0f} s", flush=True)
W_ = torch.tensor([v[1] for v in ON], device=dev, dtype=torch.float32); arms = {}
for n in [f"{v}_{w}" for v in ("pooled", "centred", "own") for w in ("centroid", "joint")]:
    torch.manual_seed(1000 + sd); arms[n] = N.ProjectionHead(N.D, N.PROJ).to(dev)
opt = torch.optim.AdamW([p for q in arms.values() for p in q.parameters()], lr=1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps); step, ep = 0, 600; nc = len(ON)


def inputs(x):
    h = enc(1, x, ALL); return dict(pooled=h, centred=cen(h), own=enc(1, x, ALL, "own"))


while step < a.steps:
    for t, i in enumerate(D.batches(data, "standard", sd, ep)):
        if step == a.steps: break      # noqa: E701
        x = data.pair("train", i, D.seed_of(sd, ep, t))
        with torch.no_grad():
            I = inputs(x); w = E.kernel(ref(2, x), s1)
        l_ = 0
        for n, q in arms.items():
            v, how = n.split("_"); l_ = l_ + (O.l_u(q(I[v][nc:nc + 1]), w).sum() if how == "centroid" else (O.l_u(q(I[v][:nc]), w) * W_).sum() / 15)      # heads are independent: the sum of their losses
        opt.zero_grad(); l_.backward(); opt.step(); sch.step(); step += 1
    ep += 1
B = {}
with torch.no_grad():
    for t, i in enumerate(VB):
        x = data.pair("valid", i, D.seed_of(98, t)); I = inputs(x); w = E.kernel(ref(2, x), s1)
        for n, q in arms.items():
            B.setdefault(n, []).append(O.l_u(q(I[n.split("_")[0]][nc:]), w).tolist())
R["B"] = {n: dict(zip(PS, np.mean(v, 0).round(3).tolist())) for n, v in B.items()}; R["seconds"] = round(time.time() - t0); os.makedirs(a.out, exist_ok=True); json.dump(R, open(os.path.join(a.out, f"b_{a.root.split('/')[0]}_{a.model}.json"), "w"), indent=1); print("B", R["B"], R["seconds"], "s", flush=True)
