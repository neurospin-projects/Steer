"""Exp53 Stage B: do the specialists reach lower losses than the joint model, and do the objectives disagree? Encoders are frozen.
native    each model's own heads (meaningful only for the objectives it was trained on)
refitted  identical fresh heads (same start, batches, 1,500 updates of Adam 1e-3) trained on every frozen encoder: the fair comparison
transfer  the refitted heads of `joint` applied to the other encoders
Fixed augmented views of validation and test; conditional weights from the frozen Stage A reference for all; equal-length batches, and random batches in brackets.
    python3 stageb53.py --dataset humor"""
import argparse
import json
import os

import numpy as np
import torch

import data53 as D
import enc53 as N
import obj53 as O
import train53 as T

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--updates", type=int, default=1500); a = ap.parse_args(); ds, dev, E = a.dataset, "cuda", O.E; RUN = lambda x, c: os.path.join(T.OUT, x, "runs", ds, f"{c}_s42"); REF = os.path.join(RUN("exp53", "shared_standard"), "snapshots", "ep010") if ds == "humor" else os.path.join(RUN("exp53", "shared_controlled"), "snapshots", "ep120")      # noqa: E731
data = D.Real(ds, dev); mk = lambda s=42: N.make(data, s, dev, True); ref = N.load(mk(), REF); MOD = {"untrained": mk(), "shared": N.load(mk(), RUN("exp53", "shared_controlled" if ds != "humor" else "shared_standard"))} | {c: N.load(mk(), RUN("exp53", c)) for c in ("vision", "text", "joint")} | {"P": N.load(mk(), RUN("exp58", "P"))}; [N.mode(m, False) for m in (*MOD.values(), ref)]; NAT = {"shared": ("R",), "vision": ("U1",), "text": ("U2",), "joint": O.OBJ, "P": O.OBJ}; O_ = {}
im = torch.arange(D.B, device=dev).repeat(2)


@torch.no_grad()
def enc(m, x): return {k: N.encode(m, k, x[k], O.C) for k in (1, 2)}


def weights(x, s):
    with torch.no_grad():
        h = enc(ref, x); return {k: E.kernel(ref[f"proj_r{3 - k}"](h[3 - k]), s[k - 1]) for k in (1, 2)}


def losses(H, heads, w):
    n = D.B; return {"R": O.l_r(heads["proj_r1"](H[1][:n])[None], heads["proj_r2"](H[2][:n])[None])[0]} | {f"U{k}": O.l_u(heads[f"proj_u{k}"](H[k])[None], w[k])[0] for k in (1, 2)}


B = [i for e in range(1 + a.updates // len(D.batches(data, "controlled", 7, 0))) for i in D.batches(data, "controlled", 7, e)][:a.updates]
with torch.no_grad():
    buf = [enc(ref, data.pair("train", i, D.seed_of(5, t))) for t, i in enumerate(D.batches(data, "standard", 7, 0)[:8])]; s = tuple(E.calibrate([ref[f"proj_r{k}"](h[k]) for h in buf]) for k in (2, 1))
heads = {c: {k: v for k, v in mk(1).items() if k.startswith("proj")} for c in MOD}; opt = torch.optim.Adam([p for h in heads.values() for v in h.values() for p in v.parameters()], lr=1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(B)); [v.train() for h in heads.values() for v in h.values()]
for t, i in enumerate(B):
    x = data.pair("train", i, D.seed_of(6, t)); w = weights(x, s); opt.zero_grad(); L = {c: losses(enc(m, x), heads[c], w) for c, m in MOD.items()}; sum(v for l_ in L.values() for v in l_.values()).backward(); opt.step(); sch.step()
[v.eval() for h in heads.values() for v in h.values()]; res = {}
with torch.no_grad():
    for sp in ("valid", "test"):
        for mode in ("controlled", "standard"):
            q = {}
            for e in range(3):
                for t, i in enumerate(D.batches(data, mode, 11, e, sp)):
                    x = data.pair(sp, i, D.seed_of(12, e, t)); w = weights(x, s)
                    for c, m in MOD.items():
                        H = enc(m, x)
                        for kind, h, keep in (("native", m, NAT.get(c, ())), ("refitted", heads[c], O.OBJ), ("transfer", heads["joint"], O.OBJ)):
                            [q.setdefault((kind, c, k), []).append(float(v)) for k, v in losses(H, h, w).items() if k in keep]
            res |= {f"{sp}|{mode}|" + "|".join(k): [float(np.mean(v)), float(np.std(v) / len(v) ** .5), len(v)] for k, v in q.items()}
    F = {c: T.features(m, data, "test", O.C) for c, m in MOD.items()}; RF = T.features(ref, data, "test", O.C)


def cka(x, y):
    x, y = (z.double() - z.double().mean(0) for z in (x, y)); return float((x.T @ y).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm()))


res["cka"] = {h: {c: {d: round(cka(F[c][h], F[d][h]), 3) for d in F} for c in F} for h in ("h1", "h2")}; res["erank"] = {c: {k: round(T.erank(z), 1) for k, z in f.items()} for c, f in F.items()}
ln = torch.as_tensor(np.asarray(data.len["test"]), device=dev).float(); g = torch.as_tensor(np.unique(np.asarray(data.group["test"]), return_inverse=True)[1], device=dev); y = torch.as_tensor(np.asarray(data.y["test"]).T, device=dev).float().T if False else torch.as_tensor(np.asarray(data.y["test"]), device=dev).float(); y = y if y.shape[0] == len(ln) else y.T; res["neighbours"] = {}
for k in (1, 2):
    z = RF[f"r{k}"]; K = z @ z.T; K.fill_diagonal_(-9); nb = K.topk(8, 1).indices; rnd = torch.randint(len(z), nb.shape, device=dev, generator=torch.Generator(dev).manual_seed(0)); f = lambda ix: dict(length_gap=float((ln[ix] - ln[:, None]).abs().mean()), same_group=100 * float((g[ix] == g[:, None]).float().mean()), same_label=[round(100 * float((y[ix][..., t] == y[:, None, t]).float().mean()), 1) for t in range(y.shape[1])]); res["neighbours"][f"r{k}"] = dict(nearest=f(nb), random=f(rnd))      # noqa: E731
G = {}
for x, c in (("exp53", "joint"), ("exp58", "P")):
    S = [r for r in json.load(open(os.path.join(RUN(x, c), "train_log.json"))) if r["kind"] == "step"]; n = max(r["step"] for r in S); keys = sorted({k for r in S for k in r if "gradient_base" in k or "update_norm" in k}); G[c] = {f"{lo:.0%}-{hi:.0%}": {k.replace("loss/", ""): round(float(np.mean([r[k] for r in S if k in r and lo * n <= r["step"] <= hi * n])), 4) for k in keys} for lo, hi in ((0, .15), (.2, .6), (.6, 1))}
    G[c]["clipped"] = float(np.mean([r["gradient_norm"] > 1 for r in S]))
res["gradients"] = G; os.makedirs(os.path.join(T.OUT, "exp53", "analysis"), exist_ok=True); json.dump(res, open(os.path.join(T.OUT, "exp53", "analysis", f"stageb_{ds}.json"), "w"), indent=1)
for mode in ("controlled",):
    for kind in ("native", "refitted", "transfer"):
        for c in MOD:
            print(kind, c, {k: " ".join(f"{res[f'{sp}|{m_}|{kind}|{c}|{k}'][0]:.3f}" for sp in ("valid", "test") for m_ in ("controlled", "standard")) for k in O.OBJ if f"valid|{mode}|{kind}|{c}|{k}" in res})
print(json.dumps(res["cka"])); print(json.dumps(res["neighbours"])); print(json.dumps(res["gradients"])); print(json.dumps(res["erank"]))
