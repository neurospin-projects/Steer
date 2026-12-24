"""following a steer_exp50 C / D run: TensorBoard + one continuously updated CSV (epoch, step, minutes, quantity, value), progress with estimated end, evaluation epochs, and quick probes on VALIDATION data only.
Read-only: labels are used for this display only, no gradient reaches the model, and every random state is restored."""
import csv
import datetime
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

PN = ("C", "R", "U1", "U2")


def eval_epochs(EP, EP_R, RAMP, L, ncal):
    """10, 20, 30, 50, 75, 100 % of training; just before the removal (its first epoch), just after its first applied updates, and once it has full strength"""
    o = {max(1, round(f * EP)): f"{100 * f:.0f} %" for f in (.1, .2, .3, .5, .75, 1.)}
    for e, t in ((EP_R, "just before removal"), (EP_R + ncal // L + 1, "just after removal starts"), (EP_R + RAMP + math.ceil(ncal / L), "removal at full strength")):
        if e <= EP:
            o[e] = f"{o[e]}, {t}" if e in o else t
    return o


class Track:
    def __init__(self, tb, path, step0, total, prev_min, t0):
        self.tb, self.total, self.t0, self.prev, self.step0 = tb, total, time.time(), prev_min, step0; os.makedirs(os.path.dirname(path), exist_ok=True); old = []
        if step0 and os.path.exists(path):                           # continued run: rows after the last saved state are written again
            old = [r for r in csv.reader(open(path)) if r and r[0] != "epoch" and int(r[1]) < step0]
        self.f = open(path, "w", newline=""); self.w = csv.writer(self.f); self.w.writerow(["epoch", "step", "minutes", "quantity", "value"]); self.w.writerows(old); self.f.flush()

    def __call__(self, epoch, step, info):
        m = round(self.prev + (time.time() - self.t0) / 60, 2)
        for k, v in info.items():
            self.tb.add_scalar(k, v, step); self.w.writerow([epoch, step, m, k, f"{v:.6g}"])
        self.f.flush()

    def progress(self, step):
        el = time.time() - self.t0; left = el / max(1, step - self.step0) * (self.total - step); return f"[{100 * step / self.total:.0f} %, {self.prev + el / 60:.0f} min, about {left / 60:.0f} min left, training ends near {(datetime.datetime.now() + datetime.timedelta(seconds=left)).strftime('%H:%M')}]"


class keep_rng:
    def __enter__(self): self.s = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()
    def __exit__(self, *_): random.setstate(self.s[0]); np.random.set_state(self.s[1]); torch.set_rng_state(self.s[2]); torch.cuda.set_rng_state_all(self.s[3])


def ridge(a, Y, b, lam=.01):
    """a (P, n, d), Y (P or 1, n, c), standardised a -> predictions at b"""
    G = a.transpose(-1, -2) @ a; e = torch.eye(G.shape[-1], device=a.device) * lam * a.shape[-2]; return b @ torch.linalg.solve(G + e, a.transpose(-1, -2) @ Y)


def standard(a, b):
    mu, sd = a.mean(-2, keepdim=True), a.std(-2, keepdim=True) + 1e-6; return (a - mu) / sd, (b - mu) / sd


def mlp(a, ya, b, c, steps=150):
    with torch.enable_grad():
        P, _, d = a.shape; g = torch.Generator(a.device).manual_seed(0); init = lambda i, o: (torch.randn(1, i, o, device=a.device, generator=g) / i ** .5).repeat(P, 1, 1)      # noqa: E731
        w = [init(d, 256), torch.zeros(P, 1, 256, device=a.device), init(256, c), torch.zeros(P, 1, c, device=a.device)]; [t.requires_grad_(True) for t in w]; o = torch.optim.Adam(w, lr=3e-3); f = lambda x: F.relu(x @ w[0] + w[1]) @ w[2] + w[3]      # noqa: E731
        for _ in range(steps):
            for t, q in zip(w, torch.autograd.grad(F.cross_entropy(f(a).flatten(0, 1), ya.repeat(P)) * P, w)):
                t.grad = q
            o.step()
    with torch.no_grad():
        return f(b).argmax(2)


class TriProbe:
    """Trifeature: ridge and one-hidden-layer probes, fitted on the 2,400 original training pairs, scored on the 200 VALIDATION pairs (standard error about 3 points)"""
    FAC = {"h1": "U1", "h2": "U2", "r1": "U1", "r2": "U2", "u1": "U1", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}

    def __init__(self, data, n_train, val, workers, dev):
        from probe_encoders import Imgs
        r = json.load(open(os.path.join(data, "metadata.json")))[:n_train] + val; self.n = n_train; self.X = {k: torch.cat([x.half() for x in torch.utils.data.DataLoader(Imgs(data, r, f"M{k}_path"), batch_size=300, num_workers=workers)]).to(dev) for k in (1, 2)}
        self.y = {f: torch.tensor(np.unique([q[f] for q in r], return_inverse=True)[1], device=dev) for f in ("R", "U1", "U2")}

    @torch.no_grad()
    def __call__(self, features, prefs):
        Z = {p: features(self.X, prefs[p]) for p in PN}; o = {}
        for r, own in self.FAC.items():
            z = torch.stack([Z[p][r] for p in PN]).float(); a, b = standard(z[:, :self.n], z[:, self.n:])
            for f in ("R", own):
                y = self.y[f]; c = int(y.max()) + 1; ya, yb = y[:self.n], y[self.n:]
                for k, h in (("linear", ridge(a, F.one_hot(ya, c).float()[None] - 1 / c, b).argmax(2)), ("mlp", mlp(a, ya, b, c))):
                    o |= {f"validation/{r}_{self.NAME[f]}_{k}/{p}": 100 * float(q) for p, q in zip(PN, (h == yb).float().mean(1))}
        return o

    def show(self, o):
        v = lambda r, f, p: f"{o[f'validation/{r}_{f}_linear/{p}']:.0f}/{o[f'validation/{r}_{f}_mlp/{p}']:.0f}"      # noqa: E731
        return "\n".join(["    linear / MLP %, 200 validation pairs, at C | R | U1 | U2"] + [f"    {r}: " + "   ".join(f"{f} " + " | ".join(v(r, f, p) for p in PN) for f in ("shape", self.NAME[own])) for r, own in self.FAC.items()])


def cka(x, y):
    x, y = x - x.mean(0), y - y.mean(0); return float((x.T @ y).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm()))


class RealProbe:
    """MOSEI multitask, UR-FUNNY: on VALIDATION pairs, at C, R, U1, U2: the three acquisition losses (same augmentations, same random draw every time; unique losses = plain SimCLR), R2 of predicting u from r of the other modality
    (ridge fitted on training pairs), linear CKA between vertices, and ridge balanced accuracy of the tasks from h1+h2 (fitted on training pairs)"""

    def __init__(self, train, ytrain, valid, yvalid, views, dev, n_max=5000):
        k = max(1, sum(len(v) for v, _ in train) // n_max); self.tr, self.va = train[::k], valid; ix = torch.cat([torch.arange(i * 256, i * 256 + len(train[i][0])) for i in range(0, len(train), k)]); self.y = ytrain[ix].to(dev), yvalid.to(dev); self.views = views; self.dev = dev

    @torch.no_grad()
    def __call__(self, features, encode_all, prefs):
        import train48 as E
        o = {}; H = {}
        for p in PN:
            a, b = (features(s, prefs[p]) for s in (self.tr, self.va)); H[p] = b; L = []
            for v1, v2 in self.views:
                z, w = encode_all(v1, prefs[p]), encode_all(v2, prefs[p]); L.append([float(E.infonce_cross(z["r1"], z["r2"])), float(E.cond_simclr(z["u1"], w["u1"])), float(E.cond_simclr(z["u2"], w["u2"]))])
            o |= {f"validation/L_{n}/{p}": float(v) for n, v in zip(("R", "U1", "U2"), np.mean(L, 0))}
            for u, r in (("u1", "r2"), ("u2", "r1")):
                x, xv = standard(a[r].double(), b[r].double()); mu = a[u].double().mean(0); y = b[u].double(); o[f"validation/R2_{u}_from_{r}/{p}"] = 1 - float(((y - mu - ridge(x, a[u].double() - mu, xv)) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
            x, xv = standard(torch.cat([a["h1"], a["h2"]], 1).double(), torch.cat([b["h1"], b["h2"]], 1).double()); ba = []
            for t in range(self.y[0].shape[1]):
                y, yv = self.y[0][:, t].double(), self.y[1][:, t] > 0; f = y.mean(); w = torch.where(y > 0, .5 / f, .5 / (1 - f)).sqrt()[:, None]; one = lambda q: torch.cat([q, torch.ones_like(q[:, :1])], 1)      # noqa: E731
                q = ridge(one(x) * w, (2 * y - 1)[:, None] * w, one(xv))[:, 0] > 0; ba.append(50 * (float(q[yv].double().mean()) + float((~q[~yv]).double().mean())))
            o[f"validation/tasks_balanced_accuracy/{p}"] = float(np.mean(ba))
        for h in ("h1", "h2"):
            o |= {f"validation/CKA_{h}/{p}-{q}": cka(H[p][h].double(), H[q][h].double()) for p, q in (("U1", "U2"), ("R", "U1"), ("R", "U2"), ("C", "R"), ("C", "U1"), ("C", "U2"))}
        return o

    def show(self, o):
        r = lambda k, f=".3f": " | ".join(format(o[f"validation/{k}/{p}"], f) for p in PN)      # noqa: E731
        return "\n".join(["    validation pairs, at C | R | U1 | U2", "    losses: " + "   ".join(f"L_{n} {r('L_' + n)}" for n in ("R", "U1", "U2")), f"    R2 of u1 from r2 {r('R2_u1_from_r2')}   u2 from r1 {r('R2_u2_from_r1')}", f"    tasks, balanced accuracy {r('tasks_balanced_accuracy', '.1f')}   CKA U1-U2: h1 {o['validation/CKA_h1/U1-U2']:.3f}, h2 {o['validation/CKA_h2/U1-U2']:.3f}"])
