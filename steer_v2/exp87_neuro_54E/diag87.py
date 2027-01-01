"""Exp87 diagnostic: why do the shared and the tractography losses stay near chance? Frozen encoders, UK Biobank training subjects only, no label, no downstream task.
1 cache: outputs of both frozen encoders, 4 augmented views + 1 clean view, 12,000 subjects (10,000 to train, 2,000 held out)
2 spread of these outputs between subjects, and between views of one subject
3 heads only (128 -> 64 as in V1), one objective at a time, 4,000 updates of AdamW 1e-3: input as it is / centred / standardised with fixed training statistics;  batch 16 / 128 / 512.  Held-out loss always with 128 subjects
    python3 diag87.py --cache <file.pt> --out <json>"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import net87 as N
from backbones_lite import ProjectionHead
from extract_embeddings import PairedInferenceDataset
from paired_dataset import PairedSkeletonDataset, paired_subjects

ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=12000); ap.add_argument("--workers", type=int, default=24); a = ap.parse_args(); dev, t0 = "cuda", time.time(); O, E = N.O, N.E
if not os.path.exists(a.cache):
    M, m = N.build(dev); pool = paired_subjects()[:-16]; sub = [pool[i] for i in np.random.default_rng(0).permutation(len(pool))[:a.n]]; enc = {1: M.enc_champo, 2: M.enc_alma}; torch.manual_seed(0); c = {1: [], 2: []}
    with torch.no_grad():
        for p in range(2):
            q = {(k, v): [] for k in (1, 2) for v in range(2)}
            for ca, cb, aa, ab, _ in DataLoader(PairedSkeletonDataset(subjects=sub), batch_size=64, num_workers=a.workers):
                for k, v, x in ((1, 0, ca), (1, 1, cb), (2, 0, aa), (2, 1, ab)): q[k, v].append(enc[k](x.to(dev)).cpu())      # noqa: E701
            for (k, v), z in q.items(): c[k].append(torch.cat(z))      # noqa: E701
        q = {1: [], 2: []}
        for x1, x2, _ in DataLoader(PairedInferenceDataset(sub), batch_size=64, num_workers=a.workers):
            for k, x in ((1, x1), (2, x2)): q[k].append(enc[k](x.to(dev)).cpu())      # noqa: E701
        for k in (1, 2): c[k].append(torch.cat(q[k]))      # noqa: E701
    os.makedirs(os.path.dirname(a.cache), exist_ok=True); torch.save({k: torch.stack(v) for k, v in c.items()}, a.cache); print(f"cache {time.time() - t0:.0f} s", flush=True)
H = {k: v.to(dev) for k, v in torch.load(a.cache).items()}; n = H[1].shape[1]; tr, te = torch.arange(n - 2000, device=dev), torch.arange(n - 2000, n, device=dev); R = {}
for k, name in ((1, "folding"), (2, "tractography")):
    z = H[k][:4, tr]; u = F.normalize(z, dim=-1); mu = z.mean((0, 1)); s = z.flatten(0, 1).std(0); g = (z - mu) / s; w = g.mean(0).var(0).mean() / g.flatten(0, 1).var(0).mean(); ev = torch.linalg.svdvals((z[0] - z[0].mean(0)).double()) ** 2
    R[name] = dict(variance_of_normalised_output=float(1 - u.flatten(0, 1).mean(0).pow(2).sum()), norm_of_mean_over_spread=float(mu.norm() / (z - mu).pow(2).sum(-1).mean().sqrt()), dead_dimensions=int((s < 1e-6).sum()), directions=float(ev.sum() ** 2 / (ev ** 2).sum()), share_of_variance_between_subjects=float(w)); print(name, {q: round(v, 5) for q, v in R[name].items()}, flush=True)
ST = {k: (H[k][:4, tr].mean((0, 1)), H[k][:4, tr].flatten(0, 1).std(0).clamp(min=1e-6)) for k in (1, 2)}; PRE = {"as it is": lambda z, k: z, "centred": lambda z, k: z - ST[k][0], "standardised": lambda z, k: (z - ST[k][0]) / ST[k][1]}; un = lambda z: F.normalize(z, dim=-1)      # noqa: E731


def run(obj, pre, B, steps=4000):
    torch.manual_seed(0); ks = (1, 2) if obj == "R" else (int(obj[1]),); hd = {k: ProjectionHead(H[k].shape[-1], [H[k].shape[-1], 128, 64], activation="relu").to(dev) for k in ks}; opt = torch.optim.AdamW([p for q in hd.values() for p in q.parameters()], lr=1e-3, weight_decay=.01); f = PRE[pre]

    def loss(i, g):
        if obj == "R": r = [un(hd[k](f(H[k][torch.randint(4, (1,), generator=g).item(), i], k))) for k in ks]; return O.l_r(r[0][None], r[1][None])[0]      # noqa: E701,E702
        v = torch.randperm(4, generator=g)[:2].tolist(); return O.l_u(un(hd[ks[0]](f(torch.cat([H[ks[0]][v[0], i], H[ks[0]][v[1], i]]), ks[0])))[None], None)[0]
    g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        l_ = loss(tr[torch.randint(len(tr), (B,), device=dev)], g); opt.zero_grad(set_to_none=True); l_.backward(); opt.step()
    with torch.no_grad():
        g = torch.Generator().manual_seed(2); ho = np.mean([float(loss(te[j:j + 128], g)) for _ in range(4) for j in range(0, 1920, 128)])
    return round(float(ho), 3)


print(f"held-out loss with 128 subjects; chance: R {math.log(128):.2f}, U {math.log(255):.2f}", flush=True); R["held_out"] = {}
for obj in ("R", "U1", "U2"):
    for pre in PRE:
        q = {B: run(obj, pre, B) for B in (16, 128, 512)}; R["held_out"][f"{obj} {pre}"] = q; print(f"{obj:3s}{pre:13s}", q, f"{time.time() - t0:.0f} s", flush=True)
json.dump(R, open(a.out, "w"), indent=1)
