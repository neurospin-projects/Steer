"""steer_exp50 C and D on real data: numerical checks on random inputs, double precision, without dropout.    python3 steer_v2/steer_exp50/verify50mbc.py --dataset humor"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train50mbc as M                                              # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ds = ap.parse_args().dataset; X, TR, dev, bad = M.X, M.TR, "cuda" if torch.cuda.is_available() else "cpu", []; torch.manual_seed(0)


def check(name, ok, info=""):
    print("OK   " if ok else "WRONG", name, info, flush=True); bad.extend([] if ok else [name])


m, models = M.make(ds, 42, dev); [v.double().eval() for v in m.values()]; G = M.routing(m); n = 24
dims = [next(p for q, p in m[f"enc_m{k}"].named_parameters() if q.endswith("inp_proj.linear.weight")).shape[1] for k in (1, 2)]; x = {k: torch.randn(2 * n, 12, dims[k - 1], device=dev, dtype=torch.float64) for k in (1, 2)}
with torch.no_grad():
    for e in ("enc_m1", "enc_m2"):
        for q, p in m[e].named_parameters():
            if "A_r" in q or "A_u" in q or "B_r" in q or "B_u" in q:
                p.normal_(0, 0.05)
P = {f"{k}.{q}": p for k, v in m.items() for q, p in v.named_parameters() if p.requires_grad}; check("every trainable parameter is routed", {id(p) for g in G.values() for p in g} == {id(p) for p in P.values()}, f"inputs {dims}")


def grads(f):
    for p in P.values():
        p.grad = None
    f(); return {k: torch.zeros_like(p) if p.grad is None else p.grad.clone() for k, p in P.items()}


gap = lambda a, b: max(float((a[k] - b[k]).norm() / (b[k].norm() + 1e-3 * max(float(v.norm()) for v in b.values()))) for k in a)      # noqa: E731
prefs = X.schedule_prefs("palora", X.GRID, 100, 3600); ctx = dict(n=n, rho=0.0, kernel="combo"); a_ = argparse.Namespace(lam_club=0.0, loss_weight="pref")
new = grads(lambda: X.accumulate(m, G, prefs, x[1], x[2], ctx, {}, {}, False, False)); H = models[2]; old = grads(lambda: TR.step_accumulate((models[0], models[1], H, None, None), (x[1][:n], x[2][:n], x[1][n:], x[2][n:]), prefs, TR.groups(models[0], models[1], H), a_, "exclusive")); check("without the new terms: gradient = earlier real-data STEER without CLUB (Exp39 B)", gap(new, old) < 1e-8, f"{gap(new, old):.1e}")
i = torch.arange(n, device=dev)
with torch.no_grad():
    R = {k: m[f"proj_r{k}"](M.encode(m, k, x[k], M.C)) for k in (1, 2)}
full = ctx | dict(nb={1: M.Q.neighbours(R[2], torch.cat([i, i]), .2), 2: M.Q.neighbours(R[1], torch.cat([i, i]), .2)}, rho=1.0, im=torch.cat([i, i]), w={1: M.E.kernel(R[2], .5), 2: M.E.kernel(R[1], .5)}, med={k: 1.0 for k in M.HEADS}); co = dict(r1=.7, r2=1.3, u1=2., u2=.4)
fam = lambda k: k.split(".")[0] + ("" if k.startswith("proj") else "/R" if ("A_r" in k or "B_r" in k) else "/U" if ("A_u" in k or "B_u" in k) else "/base"); want = {"R": {"enc_m1/base", "enc_m2/base", "enc_m1/R", "enc_m2/R", "proj_r1", "proj_r2"}, "U1": {"enc_m1/base", "enc_m1/U", "proj_u1"}, "U2": {"enc_m2/base", "enc_m2/U", "proj_u2"}}      # noqa: E731
for o, v in (("R", (1., 0., 0.)), ("U1", (0., 1., 0.)), ("U2", (0., 0., 1.))):
    g = grads(lambda: X.accumulate(m, G, [v], x[1], x[2], full, co, co, True, False)); got = {fam(k) for k, t in g.items() if float(t.abs().sum()) > 0}; check(f"preference {o}: only L_{o} and its penalties, on its own parameters", got == want[o])
lam = (.5, .3, .2); g = grads(lambda: X.accumulate(m, G, [lam], x[1], x[2], full, co, co, True, False)); acq, pen = M.terms(m, x[1], x[2], lam, full, True); ref = {k: torch.zeros_like(p) for k, p in P.items()}
for o, l_ in (("R", lam[0] * (acq["R"] + co["r1"] * pen["r1"] + co["r2"] * pen["r2"])), ("U1", lam[1] * (acq["U1"] + co["u1"] * pen["u1"])), ("U2", lam[2] * (acq["U2"] + co["u2"] * pen["u2"]))):
    for (k, p), t in zip(P.items(), torch.autograd.grad(l_, list(P.values()), retain_graph=True, allow_unused=True)):
        if t is not None and fam(k) in want[o]:
            ref[k] += t
check("complete routed gradient = the written objective, routed by hand", gap(g, ref) < 1e-8, f"{gap(g, ref):.1e}"); ms = {}
c0, c1 = grads(lambda: X.accumulate(m, G, [lam], x[1], x[2], full, {}, {}, False, False)), grads(lambda: X.accumulate(m, G, [lam], x[1], x[2], full, {}, {}, True, False, ms)); check("measuring the penalties does not change the update", gap(c1, c0) < 1e-8 and len(ms) == 16, f"{gap(c1, c0):.1e}")
cH = dict(r1=1.5, r2=.6, u1=.9, u2=2.2); c_ = grads(lambda: X.accumulate(m, G, prefs, x[1], x[2], full, co, co, True, False)); sd = []; d_ = grads(lambda: X.accumulate(m, G, prefs, x[1], x[2], full, co, cH, True, True, shadow=sd)); ke, kh = ([k for k in P if k.startswith(q)] for q in ("enc", "proj")); sub = lambda g, ks: {k: g[k] for k in ks}      # noqa: E731
check("ENCODERS: the gradient of D is the gradient of C", gap(sub(d_, ke), sub(c_, ke)) < 1e-9, f"{gap(sub(d_, ke), sub(c_, ke)):.1e}"); check("HEADS: they differ", gap(sub(d_, kh), sub(c_, kh)) > 1e-2)
hp = [P[k] for k in kh]; all_ = list(P.values())
def after(g, head, shadow):                                         # noqa: E302
    for k, p in P.items():
        p.grad = g[k].clone()
    f = M.clip(all_, head, shadow, .01); return f, {k: P[k].grad.clone() for k in P}
(fc, gc), (fd, gd) = after(c_, [], []), after(d_, hp, sd)
for k, p in P.items():
    p.grad = c_[k].clone()
torch.nn.utils.clip_grad_norm_(all_, .01); check("clipping: C as in B; D uses the factor of C, encoder step identical", gap(gc, {k: P[k].grad for k in P}) < 1e-6 and abs(fc - fd) < 1e-12 and gap(sub(gd, ke), sub(gc, ke)) < 1e-9, f"factor {fc:.3g} {fd:.3g}")
print("VERIFY", "FAIL: " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
