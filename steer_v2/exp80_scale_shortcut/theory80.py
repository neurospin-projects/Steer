"""Exp80, numerical check of the analysis on synthetic points with the implemented kernel.   python3 theory80.py      (CPU, seconds)"""
import os, sys      # noqa: E401

import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "steer_exp50")); import conditional as K; import removal as R      # noqa: E402,E702
torch.manual_seed(0); n = 128; g = torch.randn(n, 8).double(); x = g @ torch.randn(8, 32).double() + torch.randn(n, 32).double() * 1.5 + 2 * torch.randn(1, 32).double(); h = torch.nn.functional.normalize(x, dim=1); h = torch.cat([h, torch.nn.functional.normalize(x + .2 * torch.randn_like(x), dim=1)]); im = torch.arange(n).repeat(2); nb = K.neighbours(torch.cat([g, g]), im); mu = h.mean(0); md = R.median_sqdist(h)


def share(z, m, kernel="combo"):
    V, W, _ = K.decompose(R.gram(z, m, kernel), nb, im); return float(V), float(W / V), [float((a * W + (1 - a) * (V - W)) / (V + R.EPS)) for a in (1., .5, 0.)]


lin = lambda z: (lambda D, ok: float((nb * D).sum(1).mean() / ((D * ok).sum(1) / ok.sum(1)).mean()))(R.sqdist(z), (im[:, None] != im[None]).double())      # noqa: E731
print("version, s, bandwidth: V, W/V, P at weight of R = 1, 0.5, 0");
for v, f in (("magnitude, renormalised", lambda s: torch.nn.functional.normalize(s * h, dim=1)), ("magnitude, not renormalised", lambda s: s * h), ("concentration", lambda s: torch.nn.functional.normalize(mu + s * (h - mu), dim=1))):
    for s in (1., .5, .1, .01):
        z = f(s)
        for b, m in (("kept", md), ("recomputed", R.median_sqdist(z))): V, w, P = share(z, m); print(f"{v:28s} {s:5} {b:10s} V {V:.5f}  W/V {w:.4f}  P {np.round(P, 4)}   ordinary variance share {lin(z):.4f}")      # noqa: E701,E702
