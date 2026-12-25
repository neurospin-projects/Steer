"""Exp70 on real sequences: same checks on one batch, no training.   python3 verify70real.py --dataset humor"""
import argparse, os, sys      # noqa: E401

import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "exp53_realdata"))
import data53 as D, enc53 as N, obj53 as O, iso70      # noqa: E401,E402

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="humor"); a = ap.parse_args(); dev = "cuda"; bad = []; data = D.Real(a.dataset, dev); m = N.make(data, 42, dev, False); N.mode(m, False); S, Q, E = O.S, O.Q, O.E
with torch.no_grad():
    [q.normal_(0, .03) for v in m.values() for n, q in v.named_parameters() if n.split(".")[-1].startswith("A_")]
x = data.pair("train", D.batches(data, "controlled", 42, 0)[0], 3); im = torch.arange(D.B, device=dev).repeat(2)
with torch.no_grad():
    R = {k: m[f"proj_r{k}"](N.encode(m, k, x[k], O.C)) for k in (1, 2)}
ctx = dict(im=im, kernel="combo", w={k: .3 + .7 * E.kernel(R[3 - k], .4) for k in (1, 2)}, nb={k: Q.neighbours(R[3 - k], im) for k in (1, 2)}, med=dict(h1=.6, h2=.7)); prefs = [tuple(v) for v in S.X.schedule_prefs("palora", S.GRID, 700, 1000)]; G = O.groups(m, True); gam = {1: .8, 2: 1.3}; P = {f"{k}.{n}": q for k, v in m.items() for n, q in v.named_parameters()}


def run(g):
    [setattr(p, "grad", None) for p in P.values()]; O.step(m, G, prefs, x, ctx, g); return {k: torch.zeros_like(p) if p.grad is None else p.grad.clone() for k, p in P.items()}


rel = lambda u, v, ks: max(float((u[k] - v[k]).norm() / (v[k].norm() + 1e-9)) for k in ks); AD = [k for k in P if k.startswith("enc") and N.is_ad(k)]; BA = [k for k in P if k.startswith("enc") and not N.is_ad(k) and P[k].requires_grad]; HD = [k for k in P if k.startswith("proj")]; T = 2e-3; a1, e54 = run({}), run(gam); iso70.install(S, O); e70 = run(gam)      # noqa: E731
for t, ok in ((f"54E today: penalty in the base ({rel(e54, a1, BA):.2f})", rel(e54, a1, BA) > 1e-2), (f"Exp70: base = A1 ({rel(e70, a1, BA):.1e})", rel(e70, a1, BA) < T), (f"Exp70: adapters = 54E ({rel(e70, e54, AD):.1e})", rel(e70, e54, AD) < T), ("Exp70: heads = A1", rel(e70, a1, HD) < T), ("calibration runs", all(torch.isfinite(torch.tensor(list(v.values()))).all() for v in S.endpoints(m, x[1], x[2], ctx).values()))):
    print("OK   " if ok else "WRONG", t); bad += [] if ok else [t]
print("VERIFY70REAL", a.dataset, "FAIL" if bad else "PASS"); sys.exit(bool(bad))
