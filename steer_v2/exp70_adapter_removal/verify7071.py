"""Exp70, Exp71: gradient checks in double precision on random images, no training. Reference: the unmodified functions of train54."""
import importlib, os, sys      # noqa: E401

import torch

HERE = os.path.dirname(os.path.abspath(__file__)); [sys.path.insert(0, os.path.join(HERE, "..", q)) for q in ("steer_exp50", "steer_exp54", "exp71_head_removal")]
import iso70, iso71      # noqa: E401,E402
import train54 as Y      # noqa: E402

X, Q, C = Y.X, Y.Q, Y.C; dev = "cuda"; bad = []; torch.manual_seed(0); N = lambda *s: torch.randn(*s, device=dev, dtype=torch.float64); m = {k: v.double() for k, v in X.make(42, dev).items()}; n = 12; x1, x2 = N(3 * n, 3, 224, 224), N(2 * n, 3, 224, 224)      # noqa: E731


def check(t, ok, info=""):
    print("OK   " if ok else "WRONG", t, info, flush=True); bad.extend([] if ok else [t])


with torch.no_grad():
    [q.normal_(0, .02) for e in ("enc_m1", "enc_m2") for k, q in m[e].named_parameters() if "A_r" in k or "A_u" in k]
i = torch.arange(n, device=dev); im = torch.cat([i, i]); R1, R2 = X.reference(m, x1[:2 * n], torch.cat([x2, x2[:n].flip(0)])); P = {f"{k}.{q}": p for k in X.NETS for q, p in m[k].named_parameters()}; g_ = X.T.exclusive_groups(m); prefs = X.schedule_prefs("palora", X.GRID, 1500, 3600)
ctx = dict(n=n, rho=1.0, s=(.5, .5), kernel="combo", R2=R2[:2 * n], R2p=R2[2 * n:], i=i, p=i + 100, w2=X.E.kernel(R1, .5), im=im, med={k: 1.0 for k in X.HEADS + ("h1", "h2")}, nb={1: Q.neighbours(R2[:2 * n], im, .2), 2: Q.neighbours(R1, im, .2)}); cf, gm = dict(r1=.7, r2=1.3, u1=2.0, u2=.4), {1: 1.7, 2: .6}
AD = [k for k in P if k.startswith("enc") and Y.is_ad(k)]; BA = [k for k in P if k.startswith("enc") and not Y.is_ad(k)]; HD = [k for k in P if k.startswith("proj")]


def run(co, ga, lams=prefs):
    [setattr(p, "grad", None) for p in P.values()]; Y.accumulate(m, g_, lams, x1, x2, ctx, co, ga, True); return {k: torch.zeros_like(p) if p.grad is None else p.grad.clone() for k, p in P.items()}


rel = lambda a, b, ks: max(float((a[k] - b[k]).norm() / (b[k].norm() + 1e-12)) for k in ks if float(b[k].norm()) > 0 or float(a[k].norm()) > 0); T = 1e-9      # noqa: E731
a1, e54, c1 = run({}, {}), run({}, gm), run(cf, {}); ends0 = Y.endpoints(m, x1, x2, ctx)
check("54E today: the penalty changes the base gradient", rel(e54, a1, BA) > 1e-3, f"largest relative change {rel(e54, a1, BA):.2f}"); check("54E today: and the adapters, not the heads", rel(e54, a1, AD) > 1e-3 and rel(e54, a1, HD) < T)
iso70.install(Y); e70 = run({}, gm); a70 = run({}, {}); check("Exp70: base gradient = A1", rel(e70, a1, BA) < T, f"{rel(e70, a1, BA):.1e}"); check("Exp70: adapter gradient = 54E", rel(e70, e54, AD) < T, f"{rel(e70, e54, AD):.1e}"); check("Exp70: heads = A1", rel(e70, a1, HD) < T); check("Exp70 without penalty = A1", rel(a70, a1, P) < T)
r = {k: v for k, v in Y.residual(m, x1, x2, ctx).items() if "residual" in k}; check("Exp70: the penalty cancels at the centroid (measure and threshold of verify54: over its within-group part alone)", max(r.values()) < 1e-4, f"{max(r.values()):.1e}"); v1, v0 = run({}, gm, [C]), run({}, {}, [C]); check("Exp70: what is left at the centroid does not reach the base", rel(v1, v0, BA) < T)
for v, lam, on in (("R", (1., 0., 0.), "r"), ("U1", (0., 1., 0.), "u"), ("U2", (0., 0., 1.), "u")):
    d, z = run({}, gm, [lam]), run({}, {}, [lam]); mv = {k.rsplit(".", 1)[1] for k in P if float((d[k] - z[k]).norm()) > 0}; check(f"Exp70 at {v}: only the {on.upper()} adapters receive removal", bool(mv) and all(s in (f"A_{on}", f"B_{on}") for s in mv), str(sorted(mv)))
ends = Y.endpoints(m, x1, x2, ctx); h = X.encode(m, 1, x1[:2 * n], (1., 0., 0.)); hand = float(Y.gr(Y.encoder_penalty(h, 1, (1., 0., 0.), ctx), Y.family(m, 1, "r")).norm()); check("Exp70: gamma is calibrated on the adapters", abs(ends[1]["pen_R"] - hand) < 1e-9 * hand and abs(ends0[1]["pen_R"] - hand) > 1e-3 * hand); g = lambda e: {k: round(Y.gamma([e[k]]), 4) for k in (1, 2)}; print("      gamma, calibrated on the base / on the adapters (random network, not informative for training):", g(ends0), g(ends))      # noqa: E731
importlib.reload(Y); iso71.install(Y, "heads"); h71 = run(cf, {}); check("Exp71 heads: encoder gradient = A1", rel(h71, a1, BA + AD) < T); check("Exp71 heads: head gradient = C1", rel(h71, c1, HD) < T, f"{rel(h71, c1, HD):.1e}")
importlib.reload(Y); iso71.install(Y, "adapters"); a71 = run(cf, {}); check("Exp71 adapters: base = A1", rel(a71, a1, BA) < T); check("Exp71 adapters: adapters and heads = C1", rel(a71, c1, AD + HD) < T, f"{rel(a71, c1, AD + HD):.1e}")
print("VERIFY7071", "FAIL: " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
