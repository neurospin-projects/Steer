"""Exp96 checks before any launch.   python3 check96.py [vtf|vtp]"""
import sys, time      # noqa: E401

import numpy as np
import torch

import data96 as M
import pipe96 as P

ds = (sys.argv + ["vtf"])[1]; ok = lambda n, c, t="": print("ok  " if c else "FAIL", n, t, flush=True) or c      # noqa: E731
d = M.VT(ds); T = {s: set(d.group[s]) for s in M.SPLITS}; ok("trajectories disjoint", not (T["train"] & T["valid"] or T["train"] & T["test"] or T["valid"] & T["test"]), {s: (len(T[s]), len(d.row[s])) for s in T}); ok("steps of probes", d.row["test"][:, 1].max() == 36)
r = d.row["test"][[3, 777]]; g = lambda n: np.load(f"{M.ROOT}/{n}.npy", mmap_mode="r"); ok("targets one and ten steps ahead", all(np.allclose(d.target["ee1"][f, t], g("proprio")[f, t + 1, :4]) and np.allclose(d.target["disp10"][f, t], g("proprio")[f, t + 10, :4].astype(float) - g("proprio")[f, t, :4]) and d.target["contact10"][f, t] == g("contact")[f, t + 10] for f, t in r))
print("    share of contact", d.y["train"].mean(0).round(3), d.y["test"].mean(0).round(3), "yaw range", g("proprio")[..., 3].min().round(2), g("proprio")[..., 3].max().round(2), "var of ee1", d.target["ee1"][:, :40].reshape(-1, 4).var(0).round(5))
i = np.arange(64) * 100; a, b = d.pair("train", i, 5), d.pair("train", i, 5); ok("views reproducible, two views differ", all(torch.equal(a[k], b[k]) and not torch.equal(a[k][:64], a[k][64:]) for k in (1, 2)) and all(bool(torch.isfinite(a[k]).all()) for k in a), {k: (tuple(v.shape), round(float(v.mean()), 2), round(float(v.std()), 2)) for k, v in a.items()})
P.install("/tmp/none"); P.AMP[0] = False; torch.backends.cuda.matmul.allow_tf32 = False; m = P.N.make(d, 0, "cuda", False); L = [(1., 0., 0.), (0., .6, .4), (.3, .3, .4)]
for k in (1, 2):
    e = m[f"enc_m{k}"]; n = [q for q in e.modules() if isinstance(q, P.Ad)]; maps = sum(isinstance(q, (torch.nn.Conv2d, torch.nn.Conv1d, torch.nn.Linear)) for q in e.modules()); [torch.nn.init.normal_(getattr(q, f"A_{f}"), std=.05) for q in n for f in "ru"]; ok(f"modality {k}: every map has adapters", len(n) == maps, f"{maps} maps"); e.eval(); x = d.clean("valid", k, np.arange(16)).double(); e.double(); z = e.many(x, *(torch.tensor([l_[j] for l_ in L]).cuda().double() for j in (0, k)))
    dif, keep = [], [q.linear.weight.detach().clone() for q in n]
    for j, l_ in enumerate(L):
        for q, w in zip(n, keep): q.linear.weight.data = w + q.scale * (l_[0] * q.A_r @ q.B_r + l_[k] * q.A_u @ q.B_u).view_as(w)      # noqa: E701
        dif.append(float((e(x) - z[j]).abs().max()))
    ok(f"modality {k}: all preferences in one pass = merged weights one at a time", max(dif) < 1e-5, f"{max(dif):.1e}; preferences differ by {float((z[0] - z[1]).norm(dim=-1).mean()):.2f}")
m = P.N.make(d, 0, "cuda", False); P.N.mode(m, True); G = P.O.groups(m, True); x = d.pair("train", np.arange(128) * 7, 1); ctx = dict(im=torch.arange(128).cuda().repeat(2), w={1: None, 2: None}, med={"h1": 1., "h2": 1.}, kernel="combo")
with torch.no_grad(): ctx["nb"] = {k: P.TR.Q.neighbours(m[f"proj_r{3 - k}"](P.encode(m, 3 - k, x[3 - k], P.O.C)), ctx["im"]) for k in (1, 2)}      # noqa: E701
pr = [tuple(v) for v in P.TR.S.X.schedule_prefs("palora", P.TR.S.GRID, 10, 100)]; ps = [p for v in m.values() for p in v.parameters()]; print("    preferences per update", len(pr))
for amp in (False, True):
    P.AMP[0] = amp; torch.cuda.reset_peak_memory_stats()
    for it in range(8):
        if it == 2: torch.cuda.synchronize(); t = time.time()      # noqa: E701,E702
        [setattr(p, "grad", None) for p in ps]; q = P.O.step(m, G, pr, x, ctx, {1: .1, 2: .1})
    torch.cuda.synchronize(); print(f"    bf16 {amp}: {(time.time() - t) / 6:.3f} s per full 54E update, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", {k: round(v, 4) for k, v in q.items()})
    gr = torch.cat([p.grad.flatten() for p in ps if p.grad is not None]); old = gr if not amp else old; amp and print("    cosine of the two gradients", float(torch.cosine_similarity(old.double(), gr.double(), 0)), flush=True)
t = time.time(); [d.pair("train", np.arange(128), q) for q in range(20)]; torch.cuda.synchronize(); print(f"    data {(time.time() - t) / 20:.4f} s per batch")
