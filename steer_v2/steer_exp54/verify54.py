"""steer_exp54: numerical checks in double precision (no data)"""
import sys

import torch

import train54 as Y

X, Q, C = Y.X, Y.Q, Y.C; dev = "cuda"; bad = []


def check(n, ok, info=""):
    print("OK   " if ok else "WRONG", n, info, flush=True); bad.extend([] if ok else [n])


torch.manual_seed(0); N = lambda *s: torch.randn(*s, device=dev, dtype=torch.float64); m = {k: v.double() for k, v in X.make(42, dev).items()}; n = 12; x1, x2 = N(3 * n, 3, 224, 224), N(2 * n, 3, 224, 224)      # noqa: E731
with torch.no_grad():
    for e in ("enc_m1", "enc_m2"):
        for k, q in m[e].named_parameters():
            if "A_r" in k or "A_u" in k:
                q.normal_(0, .02)
i = torch.arange(n, device=dev); im = torch.cat([i, i]); s = (.5, .5); R1, R2 = X.reference(m, x1[:2 * n], torch.cat([x2, x2[:n].flip(0)])); P = {f"{k}.{q}": p for k in X.NETS for q, p in m[k].named_parameters()}; g_ = X.T.exclusive_groups(m); prefs = X.schedule_prefs("palora", X.GRID, 1500, 3600)
ctx = dict(n=n, rho=1.0, s=s, kernel="combo", R2=R2[:2 * n], R2p=R2[2 * n:], i=i, p=i + 100, w2=X.E.kernel(R1, s[1]), im=im, med={k: 1.0 for k in X.HEADS + ("h1", "h2")}, nb={1: Q.neighbours(R2[:2 * n], im, .2), 2: Q.neighbours(R1, im, .2)}); cf = dict(r1=.7, r2=1.3, u1=2.0, u2=.4); gm = {1: 1.7, 2: .6}


def grads(f):
    for p in P.values():
        p.grad = None
    f(); return {k: torch.zeros_like(p) if p.grad is None else p.grad.clone() for k, p in P.items()}


rel = lambda a, b, ks=None: max(float((a[k] - b[k]).norm() / (b[k].norm() + 1e-9)) for k in (ks or P)); run = lambda lams, co, ga: grads(lambda: Y.accumulate(m, g_, lams, x1, x2, ctx, co, ga, True))      # noqa: E731
c1 = grads(lambda: X.accumulate(m, g_, prefs, x1, x2, ctx, cf, cf, True, False)); check("without the encoder penalty: the step of C1", rel(run(prefs, cf, {}), c1) < 1e-10, f"{rel(run(prefs, cf, {}), c1):.1e}")
a1 = grads(lambda: X.accumulate(m, g_, prefs, x1, x2, ctx, {}, {}, False, False)); check("without both: the step of A1", rel(run(prefs, {}, {}), a1) < 1e-10)
both, enc = run(prefs, cf, gm), run(prefs, {}, gm); ref = {k: torch.zeros_like(p) for k, p in P.items()}
for lam in prefs:                                               # the encoder penalty written out separately: own forward pass, ordinary backpropagation, loops over i for W
    for k, x in ((1, x1[:2 * n]), (2, x2)):
        if lam[0] or lam[k]:
            K = Q.gram(X.encode(m, k, x, lam), 1.0, "combo"); p = ctx["nb"][k]; ok = im[:, None] != im[None]; V = 1 - torch.stack([K[j][ok[j]].mean() for j in range(2 * n)]).mean(); W = 1 - torch.stack([(p[j] * K[j]).sum() for j in range(2 * n)]).mean(); l_ = gm[k] / 15 * (lam[0] * W + lam[k] * (V - W)) / (V + Q.EPS)
            for (nm, q), t in zip([z for z in P.items()], torch.autograd.grad(l_, list(P.values()), allow_unused=True)):
                ref[nm] += 0 if t is None else t
pe = {k: both[k] - c1[k] for k in P}; ke = [k for k in P if k.startswith("enc") and float(ref[k].norm()) > 0]; check("both - C1 = the penalty written by hand, all encoder parameters", rel(pe, ref, ke) < 1e-8, f"{rel(pe, ref, ke):.1e}"); check("encoder only - A1 = the same penalty", rel({k: enc[k] - a1[k] for k in P}, ref, ke) < 1e-8)
kh = [k for k in P if k.startswith("proj")]; check("the penalty updates no projection head", max(float((both[k] - c1[k]).abs().max()) for k in kh) < 1e-13 and max(float(ref[k].abs().max()) for k in kh) == 0); check("the references carry no gradient", not any(t.requires_grad for t in (R1, R2, ctx["nb"][1], ctx["nb"][2])))
only = lambda lam, k, ga=1.0: (lambda H: Y.encoder_penalty(H, k, lam, ctx))(X.encode(m, k, (x1[:2 * n], x2)[k - 1], lam))      # noqa: E731
fam = lambda k: {"base": Y.base(m, k), "R adapters": Y.family(m, k, "r"), "U adapters": Y.family(m, k, "u")}      # noqa: E731
for k in (1, 2):
    for nm, lam in (("centroid", C), ("R-U edge middle", (.5, .5, 0.) if k == 1 else (.5, 0., .5))):
        h = X.encode(m, k, (x1[:2 * n], x2)[k - 1], lam); V, W, B = Y.shares(h, k, ctx); r = {f: float(Y.gr(Y.encoder_penalty(h, k, lam, ctx), q).norm() / Y.gr(lam[0] * W / (V + Q.EPS), q).norm()) for f, q in fam(k).items()}; ana = [lam[0] * Q.EPS / (V + Q.EPS) ** 2 * g for g in torch.autograd.grad(V, Y.base(m, k), retain_graph=True)]; d = float((Y.gr(Y.encoder_penalty(h, k, lam, ctx), Y.base(m, k)) - X.flat(ana)).norm() / X.flat(ana).norm())
        check(f"encoder {k}, {nm}: the combined gradient vanishes on base and both adapter families", max(r.values()) < 1e-4, " ".join(f"{f} {v:.1e}" for f, v in r.items())); check("   what is left is l eps grad V / (V + eps)^2", d < 1e-3, f"relative difference {d:.1e}")
        sp = {f: float(Y.gr(lam[0] * (W if f[0] == "R" else B) / (V + Q.EPS), q).norm() / Y.gr(lam[0] * W / (V + Q.EPS), q).norm()) for f, q in list(fam(k).items())[1:]}; print(f"      if W went only to the R adapters and B only to the U adapters, nothing would cancel there: {sp}")
    for v, lam in (("R", (1., 0., 0.)), ("U", (0., 1., 0.) if k == 1 else (0., 0., 1.))):      # one small step down the penalty gradient on the base
        def sh():
            with torch.no_grad():
                V, W, B = Y.shares(X.encode(m, k, (x1[:2 * n], x2)[k - 1], lam), k, ctx); return float(W / V)
        q = Y.base(m, k); w0 = sh(); g = torch.autograd.grad(only(lam, k), q); t = 1e-3 / float(X.flat(g).norm())
        with torch.no_grad():
            [z.sub_(t * y) for z, y in zip(q, g)]; w1 = sh(); [z.add_(t * y) for z, y in zip(q, g)]
        check(f"encoder {k} at {v}: a step reduces the {'within' if v == 'R' else 'between'} share", (w1 < w0) if v == "R" else (w1 > w0), f"within share {w0:.6f} -> {w1:.6f}")
other = {1: (0., 0., 1.), 2: (0., 1., 0.)}
for k, lam in other.items():
    d = {q: v for q, v in run([lam], {}, gm).items()}; z = run([lam], {}, {}); check(f"encoder {k}, both weights zero: contribution exactly zero", all(torch.equal(d[q], z[q]) for q in P if q.startswith(f"enc_m{k}")))
G = run([(1., 0., 0.)], {}, gm); check("at R the U adapters receive nothing", max(float(G[k].abs().max()) for k in P if "A_u" in k or "B_u" in k) == 0)
mk = lambda aR, pR, aU, pU: [dict(acq_R=aR, pen_R=pR, acq_U=aU, pen_U=pU)] * 5; check("gamma: 0.5 when both ends agree; geometric mean; never above 1 at an end; x2 and x10 limits", abs(Y.gamma(mk(2, 1, 2, 1)) - 1) < 1e-6 and abs(Y.gamma(mk(2, 1, 1, 1)) - .5 * 2 ** .5) < 1e-6 and abs(Y.gamma(mk(100, 1, 1, 1)) - 1) < 1e-6 and Y.gamma(mk(9, 1, 9, 1), 1., 1.) == 2 and Y.gamma(mk(99, 1, 99, 1), 9., 1.) == 10 and Y.gamma(mk(1, 0, 1, 1)) <= 1)
b4 = {k: p.detach().clone() for k, p in P.items()}; grads(lambda: None); ends = Y.endpoints(m, x1, x2, ctx); rs = Y.residual(m, x1, x2, ctx); check("measuring writes no gradient and changes no weight", all(p.grad is None for p in P.values()) and all(torch.equal(b4[k], p) for k, p in P.items()))
hh = X.encode(m, 1, x1[:2 * n], (1., 0., 0.)); V, W, B = Y.shares(hh, 1, ctx); check("endpoint norms by hand; encoder output has length 1", abs(ends[1]["pen_R"] / float(Y.gr(W / (V + Q.EPS), Y.base(m, 1)).norm()) - 1) < 1e-6 and float((hh.norm(dim=1) - 1).abs().max()) < 1e-6)
dt = {}; me = {}; y = grads(lambda: Y.accumulate(m, g_, prefs, x1, x2, ctx, cf, gm, True, me, dt)); check("measuring inside the step does not change it", rel(y, both) < 1e-10); print("VERIFY", "FAIL: " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
