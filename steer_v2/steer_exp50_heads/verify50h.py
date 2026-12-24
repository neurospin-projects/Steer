"""steer_exp50_heads: numerical checks before training (no data needed).    python3 steer_v2/steer_exp50_heads/verify50h.py"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train50h as X                                               # noqa: E402
import conditional as Q                                            # noqa: E402
import train50 as OLD                                              # noqa: E402
import removal as HARD                                             # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"; bad = []


def check(name, ok, info=""):
    print("OK   " if ok else "WRONG", name, info, flush=True); bad.extend([] if ok else [name])


torch.manual_seed(0); unit = lambda x: F.normalize(x, dim=1); N = lambda *s: torch.randn(*s, device=dev, dtype=torch.float64)      # noqa: E731
# 1. continuous conditioning
im = torch.arange(128, device=dev).repeat(2); g = (torch.arange(128, device=dev) % 8).repeat(2); z = unit(N(256, 32) + 1.5 * N(8, 32)[g]); K = Q.gram(z, 1.0, "combo"); hard = ((g[:, None] == g[None]) & (im[:, None] != im[None])).double(); hard = hard / hard.sum(1, keepdim=True)
V, W, B = Q.decompose(K, hard, im); V0, W0, B0 = HARD.decompose(K, g, im); check("hard groups: W equals the penalty of steer_exp50, V close", abs(float(W - W0)) < 1e-12 and abs(float(V - V0)) < 0.02, f"W {float(W):.4f} {float(W0):.4f}, V {float(V):.4f} {float(V0):.4f}")
c = unit(N(8, 16)[g] + .1 * N(256, 16)).requires_grad_(True); p = Q.neighbours(c, im, Q.median_sqdist(c.detach())); check("weights: rows sum to 1, none on the own image, no gradient", bool((p.sum(1) - 1).abs().max() < 1e-12) and float(p[im[:, None] == im[None]].abs().max()) == 0 and not p.requires_grad)
check("clustered conditions: close to the hard groups", abs(float(Q.decompose(K, p, im)[2] - B)) < 0.1 * float(B), f"B {float(Q.decompose(K, p, im)[2]):.4f}, hard {float(B):.4f}")
r = []
for _ in range(300):
    y = unit(N(128, 16)); y = torch.cat([y, y]); r.append(float(Q.decompose(K, Q.neighbours(y, im, Q.median_sqdist(y)), im)[2]))
r = torch.tensor(r); check("unrelated conditions: B is zero on average", abs(float(r.mean())) < 4 * float(r.std()) / 300 ** .5 + 1e-3, f"{float(r.mean()):+.5f} (with structure {float(B):.4f})")
x = N(24, 6).requires_grad_(True); i2 = torch.arange(12, device=dev).repeat(2); p2 = Q.neighbours(unit(N(24, 5)), i2, 1.0)
for kind in "WB":
    check(f"{kind}: gradient equals finite differences", torch.autograd.gradcheck(lambda t: Q.penalty(unit(t), p2, i2, .8, "combo", kind)[0], (x,), eps=1e-6, atol=1e-6))
# 2. routing, double precision, 15 real preferences late in training (some weights exactly zero, some tiny)
m = {k: v.double() for k, v in X.make(42, dev).items()}; gr = X.T.exclusive_groups(m); n = 12; x1, x2 = N(3 * n, 3, 224, 224), N(2 * n, 3, 224, 224)
with torch.no_grad():
    for e in ("enc_m1", "enc_m2"):                                  # adapters start at zero output: give them a value so that routing errors cannot hide
        for nm, q in m[e].named_parameters():
            if "A_r" in nm or "A_u" in nm:
                q.normal_(0, 0.02)
params = {f"{k}.{nm}": q for k in X.NETS for nm, q in m[k].named_parameters()}; enc, hd = X.split(m, gr)
check("encoder and head parameters split every routing group", all({id(q) for q in enc[o]} | {id(q) for q in hd[o]} == {id(q) for q in gr[o]} and not {id(q) for q in enc[o]} & {id(q) for q in hd[o]} for o in gr) and all(id(params[k]) in {id(q) for v in hd.values() for q in v} for k in params if k.startswith("proj")))


def grads(f):
    for q in params.values():
        q.grad = None
    f(); return {k: torch.zeros_like(q) if q.grad is None else q.grad.clone() for k, q in params.items()}


def gap(a, b, keys):
    s_ = max(float(b[k].norm()) for k in keys); return max(float((a[k] - b[k]).norm() / (b[k].norm() + 1e-8 + 1e-3 * s_)) for k in keys)


ke, kh = [k for k in params if k.startswith("enc")], [k for k in params if k.startswith("proj")]; prefs = X.schedule_prefs("palora", X.GRID, 2500, 3600); i = torch.arange(n, device=dev); im = torch.cat([i, i]); s = (0.5, 0.5)
R1, R2 = X.reference(m, x1[:2 * n], torch.cat([x2, x2[:n].flip(0)])); ctx = dict(n=n, rho=1.0, s=s, kernel="combo", R2=R2[:2 * n], R2p=R2[2 * n:], i=i, p=i + 100, w2=X.E.kernel(R1, s[1]), im=im, med={k: 1.0 for k in X.HEADS}, nb={1: Q.neighbours(R2[:2 * n], im, .1), 2: Q.neighbours(R1, im, .1)})
cE, cH = dict(r1=.7, r2=1.3, u1=2.0, u2=.4), dict(r1=.5, r2=2.0, u1=3.0, u2=1.1); run = lambda *a, **k: grads(lambda: X.accumulate(m, gr, prefs, x1, x2, ctx, *a, **k))      # noqa: E731
o_ = grads(lambda: OLD.accumulate(m, gr, prefs, x1, x2, ctx, {}, False)); n_ = run({}, {}, False, False); check("A without removal = the training step of steer_exp50", gap(n_, o_, params) < 1e-9, f"{gap(n_, o_, params):.1e}")
A = run(cE, cE, True, False); B_ = run(cE, cH, True, True); check("ENCODERS: the gradient of B is the gradient of A", gap(B_, A, ke) < 1e-9, f"{gap(B_, A, ke):.1e}"); check("HEADS: the gradients of A and B differ", gap(B_, A, kh) > 1e-2, f"{gap(B_, A, kh):.2f}")
refA, refB = ({k: torch.zeros_like(q) for k, q in params.items()} for _ in range(2)); act = {o: sum(l_[j] > 0 for l_ in prefs) + 1 for j, o in enumerate(("R", "U1", "U2"))}; fam = {o: {id(q) for q in gr[o]} for o in gr}
for lam in [*prefs, X.C]:                                             # both objectives written by hand
    centre = lam is X.C; acq, pen = X.terms(m, x1, x2, lam, ctx, True)
    for j, o in enumerate(("R", "U1", "U2")):
        if lam[j] > 0:
            for co, ref, ks, wt in ((cE, refA, [*params], 0 if centre else lam[j] / 15), (cH, refB, kh, 1 / act[o])):
                l_ = wt * (acq[o] + sum(co[k] * pen[k] for k in pen if X.OF[k] == o)); sel = [k for k in ks if id(params[k]) in fam[o]]
                for k, t in zip(sel, torch.autograd.grad(l_, [params[k] for k in sel], retain_graph=True, allow_unused=True) if wt else []):
                    ref[k] += 0 if t is None else t
check("A = the preference-weighted objective by hand, all parameters", gap(A, refA, params) < 1e-9, f"{gap(A, refA, params):.1e}"); check("B, encoders = the preference-weighted objective by hand", gap(B_, refA, ke) < 1e-9, f"{gap(B_, refA, ke):.1e}")
check("B, heads = equal weights over the active preferences and the centroid, by hand", gap(B_, refB, kh) < 1e-9, f"{gap(B_, refB, kh):.1e}, active preferences {act}")
one = lambda lam: grads(lambda: X.accumulate(m, gr, [lam], x1, x2, ctx, {}, cH, True, True))      # noqa: E731
for lam, off in (((1., 0., 0.), ("proj_u1", "proj_u2")), ((0., 1., 0.), ("proj_r1", "proj_r2", "proj_u2"))):
    G, only = one(lam), grads(lambda: X.accumulate(m, gr, [], x1, x2, ctx, {}, cH, True, True)); n1 = [k for k in kh if k.split(".")[0] in off]; check(f"preference {lam}: heads with weight zero receive nothing from it", gap(G, only, n1) < 1e-12)
check("centroid pass alone: no gradient in any encoder parameter", max(float(only[k].abs().max()) for k in ke) == 0 and min(float(only[k].abs().sum()) for k in kh) > 0)
ma, mb, da, db = {}, {}, {}, {}; a2 = run(cE, cE, True, False, meas=ma, detail=da); b2 = run(cE, cH, True, True, meas=mb, detail=db); check("measuring does not change the update", max(gap(a2, A, params), gap(b2, B_, params)) < 1e-9)
check("encoder coefficients are calibrated on the same numbers in A and B", all(abs(ma[k] - mb[k]) < 1e-9 * (1 + ma[k]) for k in ma if k[0] == "E") and all(abs(ma[f"H{k[1:]}"] - ma[k]) < 1e-12 for k in ma if k[0] == "E"))
check("per-preference strength: 10 active preferences per head, plus the centroid in B", len(da) == 40 and len(db) == 44 and all(v == v and abs(v) < 1e9 for d in db.values() for v in d.values()))
print("VERIFY", "FAIL: " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
