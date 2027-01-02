"""Exp93: rounding error of the gradient against the noise between mini-batches, real training subjects. Reference: full 32 bits. default = PyTorch default of the original TriFeature runs (TF32 in convolutions only)
    python3 precision93.py [checkpoint]"""
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

import net93 as X
from paired_dataset import PairedSkeletonDataset, paired_subjects

N, O, S, C = X.N, X.O, X.S, X.C; B, K = 16, 3; torch.manual_seed(0); np.random.seed(0); s = paired_subjects()[:-16]; s = [s[i] for i in np.random.default_rng(5).permutation(len(s))[:B * K]]; m = X.build("cuda", 4, 5); torch.manual_seed(1)
if len(sys.argv) > 1: X.load(m, torch.load(sys.argv[1], map_location="cpu", weights_only=False)["m"])      # noqa: E701
else:
    for k in (1, 2):
        for n, p in m[f"enc_m{k}"].named_parameters():
            if X.fam(n) in "ru": p.data += 2e-2 * torch.randn_like(p)      # noqa: E701
P = [(.5, .25, .25), (0., 1., 0.), (.25, 0., .75)]; im = torch.arange(B, device="cuda").repeat(2); fam = {id(p): X.fam(n) + k[-1] if k[:3] == "enc" else k for k in X.NETS for n, p in m[k].named_parameters()}


def grad(x, conv, mat):
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = conv, mat
    with torch.no_grad(): H = {k: X.encode(m, k, x[k], C) for k in (1, 2)}; R = {k: m[f"proj_r{k}"](H[k]) for k in (1, 2)}      # noqa: E701,E702
    ctx = dict(im=im, w={k: X.S.E.kernel(R[3 - k], .5) for k in (1, 2)}, nb={k: S.Q.neighbours(R[3 - k], im) for k in (1, 2)}, med={f"h{k}": S.Q.median_sqdist(H[k]) for k in (1, 2)}, kernel="combo"); X.update(m, X.groups(m), P, x, ctx, {1: .3, 2: .3}); g = {}
    for p in X.trained(m): g.setdefault(fam[id(p)], []).append(p.grad.flatten().clone())      # noqa: E701
    return {k: torch.cat(v) for k, v in g.items()}


G = {q: [] for q in ("full", "default", "tf32")}
for ca, cb, aa, ab, _ in DataLoader(PairedSkeletonDataset(subjects=s), batch_size=B, num_workers=6):
    x = {1: torch.cat([ca, cb]).cuda(), 2: torch.cat([aa, ab]).cuda()}
    for q, f in (("full", (False, False)), ("default", (True, False)), ("tf32", (True, True))): G[q].append(grad(x, *f))      # noqa: E701
for f in ("base1", "r1", "u1", "base2", "r2", "u2", "proj_r2", "proj_u2"):
    a = [g[f] for g in G["full"]]; noise = np.mean([float((a[i] - a[j]).norm() / (a[i].norm() * 2 ** .5)) for i in range(K) for j in range(i)]); e = {q: np.mean([float((g[f] - b).norm() / b.norm()) for g, b in zip(G[q], a)]) for q in ("default", "tf32")}; print(f"PREC {f:8s} noise between batches {noise:.3f} | error default {e['default']:.4f} ({100 * (e['default'] / noise) ** 2:.2f} % of the noise variance) | error TF32 everywhere {e['tf32']:.4f}")
