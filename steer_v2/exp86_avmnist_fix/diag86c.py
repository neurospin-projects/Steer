"""Exp86, part 1c: what keeps driving the concentration once the penalty is computed on centred outputs? Pilot snapshots, training recordings only, no digit label.
G  gradient of gamma x penalty over gradient of the own acquisition loss, on the base, the R and the U adapters, at R, at Ui and at the centroid (gamma is calibrated on the base only)
V  variance of the normalised outputs: as trained; with the last adapters acting on inputs centred by one pooled mean; with the output centred per preference
    FIX=centred|none python3 diag86c.py --run <folder of the run> --epochs 30,50,70 --out <json>"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

import train86 as T86

P, O, S, Q = T86.P, T86.O, T86.S, T86.Q; N, D, TR, E = P.N, P.TR.D, P.TR, O.E
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--epochs", default="30,50,70"); ap.add_argument("--out", required=True); a = ap.parse_args(); P.install(P.M.BASE); dev = "cuda"; sd = int(a.run.rstrip("/").rsplit("_s", 1)[1]); data = D.Real("avmnist", dev); R = {}
if T86.FIX != "none": T86.install()      # noqa: E701
VERT, im, tr = TR.VERT, torch.arange(128, device=dev).repeat(2), D.batches(data, "standard", sd, 500)
for ep in a.epochs.split(","):
    f = os.path.join(a.run, "snapshots", f"ep{int(ep):03d}") if ep != "end" else a.run
    if not os.path.exists(os.path.join(f, "config.json")): continue      # noqa: E701
    m = N.load(N.make(data, sd, dev, False), f); g = json.load(open(os.path.join(f, "config.json")))["last_gamma"]; med, sb, o = {}, {}, {}
    with torch.no_grad():
        X = [data.pair("train", tr[t], D.seed_of(sd, 500, t)) for t in range(12)]; h = {k: torch.cat([N.encode(m, k, x[k], O.C) for x in X]) for k in (1, 2)}; med = {f"h{k}": Q.median_sqdist(h[k]) for k in (1, 2)}; rf = [{k: m[f"proj_r{k}"](N.encode(m, k, x[k], O.C)) for k in (1, 2)} for x in X]; sb = {k: E.calibrate([q[3 - k] for q in rf[:8]]) for k in (1, 2)}
    for t in range(8):
        x = X[t]; ctx = dict(im=im, med=med, kernel="combo", w={k: E.kernel(rf[t][3 - k], sb[k]) for k in (1, 2)}, nb={k: Q.neighbours(rf[t][3 - k], im) for k in (1, 2)})
        for v, lam in VERT.items():
            acq, _, H = S.terms(m, x[1], x[2], lam, ctx, True)
            for k in (1, 2):
                if v not in ("R", f"U{k}", "C"): continue      # noqa: E701
                L = sum(lam[j] * acq[q] for q, j in (("R", 0), (f"U{k}", k)) if lam[j] > 0); pen = g.get(str(k), 0) * S.encoder_penalty(H[k], k, lam, ctx)
                for n, ps in (("base", S.base(m, k)), ("R", S.family(m, k, "r")), ("U", S.family(m, k, "u"))):
                    ga, gp = S.gr(L, ps), S.gr(pen, ps)
                    if float(ga.norm()) > 0: o.setdefault(f"M{k}/{v[0]}/{n}", []).append([float(gp.norm() / ga.norm()), S.cs(ga, gp)])      # noqa: E701
    V = {}
    with torch.no_grad():
        for k in (1, 2):
            enc = m[f"enc_m{k}"]; inp = []; lin = enc.out.linear.forward; hk = enc.out.linear.register_forward_pre_hook(lambda _, i: inp.append(i[0])); ls = [VERT[v] for v in ("C", "R", f"U{k}")]; w = [torch.tensor([float(l_[j]) for l_ in ls], device=dev) for j in (0, k)]
            Z = torch.cat([enc.many(x[k], *w, False) for x in X], 1); hk.remove(); Xi = torch.cat(inp, 1); mu = Xi.mean((0, 1)); l_ = enc.out; ad = l_.scale * torch.stack([(F.linear(F.linear(mu, l_.B_r), l_.A_r)) * w[0][j] + F.linear(F.linear(mu, l_.B_u), l_.A_u) * w[1][j] for j in range(3)])[:, None]
            var = lambda z: (1 - F.normalize(z, dim=-1).mean(1).pow(2).sum(-1)).cpu().numpy().round(3).tolist(); cz = Z - Z.mean(1, keepdim=True); ev = torch.linalg.eigvalsh(cz.transpose(1, 2) @ cz); er = (ev.sum(-1) ** 2 / (ev ** 2).sum(-1)).cpu().numpy().round(1).tolist()      # noqa: E731
            V[f"M{k}"] = dict(trained=var(Z), last_adapters_centred=var(Z - ad), output_centred=var(cz), participation_ratio=er, mean_over_sd_of_last_input=round(float((mu / Xi.std((0, 1)).clamp(min=1e-6)).mean()), 2), adapter_over_base={f_: [round(float(q.scale * (getattr(q, f"A_{f_}") @ getattr(q, f"B_{f_}")).norm() / q.linear.weight.norm()), 2) for q in enc.modules() if hasattr(q, "A_r")] for f_ in "ru"})
    R[ep] = dict(G={n: np.mean(v, 0).round(2).tolist() for n, v in o.items()}, V=V, gamma=g)
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(R, open(a.out, "w"), indent=1)
for e, r in R.items(): print("epoch", e, "gamma", {k: round(v, 2) for k, v in r["gamma"].items()}, "\n  G", r["G"], "\n  V", json.dumps(r["V"]), flush=True)      # noqa: E701
