"""quick probes during training (every 10 epochs): what does each encoder and head contain at the centroid and the three vertices?  READ-ONLY: labels are used for this display only, own random streams, no gradient to the model.
linear = ridge classifier, MLP = one hidden layer of 256, 150 full-batch Adam updates; both on the 2,400 original training pairs, scored on the first 1,000 held-out images. NOT the reported probes (eval50.py): use them to follow the run."""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

FAC = {"h1": "U1", "h2": "U2", "r1": "U1", "r2": "U2", "u1": "U1", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; PN = ("C", "R", "U1", "U2")


class Live:
    def __init__(self, data, val, workers, dev):
        from probe_encoders import Imgs
        tr = json.load(open(os.path.join(data, "metadata.json")))[:2400]; he = json.load(open(os.path.join(data, "metadata_heldout.json")))[:1000]; self.n = len(tr); r = tr + he; self.dev = dev
        self.X = {k: torch.cat([x.half() for x in DataLoader(Imgs(data, r, f"M{k}_path"), batch_size=300, num_workers=workers)]).to(dev) for k in (1, 2)}
        self.y = {f: torch.tensor(np.unique([q[f] for q in r], return_inverse=True)[1], device=dev) for f in ("R", "U1", "U2")}

    @torch.no_grad()
    def linear(self, a, b, y, c):
        Y = F.one_hot(y[:self.n], c).float() - 1 / c; G = a.transpose(1, 2) @ a; e = torch.eye(G.shape[-1], device=self.dev) * .01 * self.n; return ((b @ torch.linalg.solve(G + e, a.transpose(1, 2) @ Y)).argmax(2) == y[self.n:]).float().mean(1)

    @torch.enable_grad()
    def mlp(self, a, b, y, c):
        P, _, d = a.shape; g = torch.Generator(self.dev).manual_seed(0); init = lambda i, o: (torch.randn(1, i, o, device=self.dev, generator=g) / i ** .5).repeat(P, 1, 1)      # noqa: E731
        w = [init(d, 256), torch.zeros(P, 1, 256, device=self.dev), init(256, c), torch.zeros(P, 1, c, device=self.dev)]; [t.requires_grad_(True) for t in w]; o = torch.optim.Adam(w, lr=3e-3); f = lambda x: F.relu(x @ w[0] + w[1]) @ w[2] + w[3]      # noqa: E731
        for _ in range(150):
            l_ = F.cross_entropy(f(a).flatten(0, 1), y[:self.n].repeat(P)) * P; gr = torch.autograd.grad(l_, w); o.zero_grad()
            for t, q in zip(w, gr):
                t.grad = q
            o.step()
        with torch.no_grad():
            return (f(b).argmax(2) == y[self.n:]).float().mean(1)

    def __call__(self, features, prefs):
        Z = {p: features(self.X, prefs[p]) for p in PN}; out = {}
        for r, own in FAC.items():
            z = torch.stack([Z[p][r] for p in PN]).float(); a, b = z[:, :self.n], z[:, self.n:]; mu, sd = a.mean(1, keepdim=True), a.std(1, keepdim=True) + 1e-6; a, b = (a - mu) / sd, (b - mu) / sd
            for f in ("R", own):
                c = int(self.y[f].max()) + 1
                for k, v in (("linear", self.linear(a, b, self.y[f], c)), ("mlp", self.mlp(a, b, self.y[f], c))):
                    out |= {f"{r}_{NAME[f]}_{k}/{p}": round(100 * float(q), 1) for p, q in zip(PN, v)}
        return out


def show(o):
    L = ["  live probes (quick, 1,000 held-out images), linear / MLP %, at C | R | U1 | U2"]
    for r, own in FAC.items():
        L.append(f"    {r}: " + "   ".join(f"{NAME[f]} " + " | ".join(f"{o[f'{r}_{NAME[f]}_linear/{p}']:.0f}/{o[f'{r}_{NAME[f]}_mlp/{p}']:.0f}" for p in PN) for f in ("R", own)))
    return "\n".join(L)
