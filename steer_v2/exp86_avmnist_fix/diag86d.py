"""Exp86, part 1d: two controls on finished pilots. Training recordings only, no digit label, no training.
S  spectrum of the centred, normalised encoder outputs per batch (what the penalty sees) at the centroid, R and Ui: participation ratio, share of the first direction, share of directions whose eigenvalue is below the shrinkage of 54Ew (0.01 x mean eigenvalue: these are not equalised by the whitening)
L  L_U1 and L_U2 at the centroid: as trained; with every R adapter of the encoder switched off; with only the last one switched off (the reference weights stay those of the trained model)
    FIX=none python3 diag86d.py --run <folder> --epochs 10,end --out <json>"""
import argparse
import json
import os

import numpy as np
import torch

import train86 as T86

P, O, S, Q = T86.P, T86.O, T86.S, T86.Q; N, D, TR, E = P.N, P.TR.D, P.TR, O.E; assert T86.FIX == "none"
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--epochs", default="10,end"); ap.add_argument("--out", required=True); a = ap.parse_args(); P.install(P.M.BASE); dev = "cuda"; sd = int(a.run.rstrip("/").rsplit("_s", 1)[1]); data = D.Real("avmnist", dev); R = {}
VERT, im, tr, T = TR.VERT, torch.arange(128, device=dev).repeat(2), D.batches(data, "standard", sd, 500), 24
for ep in a.epochs.split(","):
    f = os.path.join(a.run, "snapshots", f"ep{int(ep):03d}") if ep != "end" else a.run
    if not os.path.exists(os.path.join(f, "enc_m1.pth")): print("missing", f); continue      # noqa: E701,E702
    m = N.load(N.make(data, sd, dev, False), f); sp, ls = {}, {}
    with torch.no_grad():
        X = [data.pair("train", tr[t], D.seed_of(sd, 500, t)) for t in range(T)]; rf = [{k: m[f"proj_r{k}"](N.encode(m, k, x[k], O.C)) for k in (1, 2)} for x in X]; sb = {k: E.calibrate([q[3 - k] for q in rf[:8]]) for k in (1, 2)}; med = {f"h{k}": Q.median_sqdist(torch.cat([N.encode(m, k, x[k], O.C) for x in X[:12]])) for k in (1, 2)}
        ctx = [dict(im=im, med=med, kernel="combo", w={k: E.kernel(q[3 - k], sb[k]) for k in (1, 2)}, nb={k: Q.neighbours(q[3 - k], im) for k in (1, 2)}) for q in rf]
        for x in X:
            for k in (1, 2):
                for v in ("C", "R", f"U{k}"):
                    h = N.encode(m, k, x[k], VERT[v]).double(); h = h - h.mean(0); ev = torch.linalg.eigvalsh(h.T @ h / len(h)); sp.setdefault(f"M{k}/{v[0]}", []).append([float(ev.sum() ** 2 / (ev ** 2).sum()), float(ev[-1] / ev.sum()), float((ev < T86.SHRINK * ev.mean()).double().mean())])
        ad = {k: [q for q in m[f"enc_m{k}"].modules() if hasattr(q, "A_r")] for k in (1, 2)}
        for name, sel in (("trained", lambda l_: []), ("no_R_adapter", lambda l_: l_), ("no_last_R_adapter", lambda l_: l_[-1:])):
            off = [q for k in (1, 2) for q in sel(ad[k])]; keep = [q.A_r.data.clone() for q in off]
            for q in off: q.A_r.data.zero_()      # noqa: E701
            v = [S.terms(m, x[1], x[2], VERT["C"], c, True)[0] for x, c in zip(X, ctx)]; ls[name] = {u: round(float(np.mean([float(q[u]) for q in v])), 3) for u in ("U1", "U2")}
            for q, w in zip(off, keep): q.A_r.data.copy_(w)      # noqa: E701
    R[ep] = dict(spectrum={n: np.mean(v, 0).round(3).tolist() for n, v in sp.items()}, loss_centroid=ls)
json.dump(R, open(a.out, "w"), indent=1)
for e, r in R.items(): print(a.run[-60:], "epoch", e, "\n  S", r["spectrum"], "\n  L", r["loss_centroid"], flush=True)      # noqa: E701
