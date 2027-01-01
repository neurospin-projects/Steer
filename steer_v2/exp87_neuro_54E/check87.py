"""Exp87 checks on a stored V1 checkpoint and real crops (about one minute).  python3 check87.py --ckpt <V1 run>/prism_neuro_final.pt"""
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

import net87 as N
from extract_embeddings import PairedInferenceDataset, load_model
from paired_dataset import PairedSkeletonDataset, paired_subjects

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); a = ap.parse_args(); O, S, Q, E = N.O, N.S, N.Q, N.E; M, _ = load_model(a.ckpt, "cuda"); m = {"enc_m1": M.enc_champo, "enc_m2": M.enc_alma, "proj_r1": N.Head(M.r_champo), "proj_r2": N.Head(M.r_alma), "proj_u1": N.Head(M.u_champo), "proj_u2": N.Head(M.u_alma)}
sub = paired_subjects(limit=256); ca, cb, aa, ab, _ = next(iter(DataLoader(PairedSkeletonDataset(subjects=sub), batch_size=256, num_workers=16))); X = lambda i: {1: N.trunk(m["enc_m1"], torch.cat([ca[i], cb[i]]).cuda()), 2: N.trunk(m["enc_m2"], torch.cat([aa[i], ab[i]]).cuda())}      # noqa: E731
lams = [tuple(v) for v in N.simplex_grid(4)]; i = list(range(16)); x = X(i); b = N.blocks(m, x, lams); e = 0.
for j, v in enumerate(lams):
    r, u1, u2 = M.embed_blocks(torch.cat([ca[i], cb[i]]).cuda(), torch.cat([aa[i], ab[i]]).cuda(), *v); e = max(e, float((u1 - b["u1"][j]).abs().max()), float((u2 - b["u2"][j]).abs().max()), float((r - torch.nn.functional.normalize(b["r1"][j] + b["r2"][j], dim=-1)).abs().max()))
print(f"OK 1  same heads as V1 at the 15 preferences, largest difference {e:.1e}"); assert e < 2e-4
im = torch.arange(16, device="cuda").repeat(2); R = {k: m[f"proj_r{k}"](N.encode(m, k, x[k], O.C)).detach() for k in (1, 2)}; med = {f"h{k}": Q.median_sqdist(N.unit(N.encode(m, k, x[k], O.C)).detach()) for k in (1, 2)}; s = {k: E.calibrate([R[3 - k]]) for k in (1, 2)}; ctx = dict(im=im, med=med, kernel="combo", w={k: E.kernel(R[3 - k], s[k]) for k in (1, 2)}, nb={k: Q.neighbours(R[3 - k], im) for k in (1, 2)})
G = N.groups(m); P = list(M.adapter_and_head_parameters()); z = lambda: [p.__setattr__("grad", None) for p in P]; nz = lambda ps: sum(float(p.grad.abs().sum()) for p in ps if p.grad is not None)      # noqa: E731
for v, on in (((1., 0., 0.), "R"), ((0., 1., 0.), "U1"), ((0., 0., 1.), "U2")):
    z(); O.step(m, G, [v], x, ctx, {}); assert nz(G[on]) > 0 and all(nz(G[o]) == 0 for o in G if o != on)
print("OK 2  exclusive routing")
with N.base_grad(m): q = S.endpoints(m, x[1], x[2], ctx)      # noqa: E701
g = {k: S.gamma([q[k]]) for k in (1, 2)}; assert all(np.isfinite(v) and v > 0 for v in g.values()) and not any(p.requires_grad for p in N.base(m, 1)); ad = [p for k in (1, 2) for f in "ru" for p in S.family(m, k, f)]; n = {}
for name, v in (("centroid", O.C), ("R", (1., 0., 0.))):
    z(); O.step(m, G, [v], x, ctx, {}); g0 = [p.grad.clone() if p.grad is not None else 0 for p in ad]; z(); O.step(m, G, [v], x, ctx, g); n[name] = float(sum(((p.grad if p.grad is not None else 0) - q0).pow(2).sum() for p, q0 in zip(ad, g0) if p.grad is not None).sqrt())
print("OK 3  gamma", {k: round(v, 3) for k, v in g.items()}, "penalty gradient", {k: f"{v:.1e}" for k, v in n.items()}); assert n["centroid"] < 1e-3 * n["R"]
with torch.no_grad():                                               # does the penalty see cross-modal structure with 16 subjects?
    F_ = X(list(range(256))); H = {k: N.unit(N.encode(m, k, F_[k], O.C)) for k in (1, 2)}; RR = {k: m[f"proj_r{k}"](N.encode(m, k, F_[k], O.C)) for k in (1, 2)}; rg = np.random.default_rng(0)
    for B in (16, 64, 128):
        o = {1: [[], []], 2: [[], []]}
        for _ in range(4096 // B):
            i = rg.choice(256, B, replace=False); ix = torch.as_tensor(np.r_[i, i + 256], device="cuda"); pm = torch.as_tensor(rg.permutation(B), device="cuda"); pm = torch.cat([pm, pm + B]); im = torch.arange(B, device="cuda").repeat(2)
            for k in (1, 2):
                for t, rr in enumerate((RR[3 - k][ix], RR[3 - k][ix][pm])): V, _, W = O.shares(H[k][ix][None], k, dict(im=im, med=med, nb={k: Q.neighbours(rr, im)})); o[k][t].append(float(W / V))      # noqa: E701
        print(f"     batch {B}: share of variance predicted by the other modality (B/V), true reference / shuffled:", {("folding", "tracts")[k - 1]: f"{np.mean(o[k][0]):.4f} / {np.mean(o[k][1]):.4f} (se {np.std(o[k][0]) / len(o[k][0]) ** .5:.4f})" for k in (1, 2)})
