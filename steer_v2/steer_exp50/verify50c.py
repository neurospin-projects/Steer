"""steer_exp50 C and D: numerical checks before training (no data needed).    python3 steer_v2/steer_exp50/verify50c.py"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train50c as X                                               # noqa: E402
import conditional as Q                                            # noqa: E402
import train50 as OLD                                              # noqa: E402
import removal as HARD                                             # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"; bad = []


def check(name, ok, info=""):
    print("OK   " if ok else "WRONG", name, info, flush=True); bad.extend([] if ok else [name])


torch.manual_seed(0); unit = lambda x: F.normalize(x, dim=1); N = lambda *s: torch.randn(*s, device=dev, dtype=torch.float64)      # noqa: E731
# 1. continuous conditioning
im = torch.arange(128, device=dev).repeat(2); g = (torch.arange(128, device=dev) % 8).repeat(2); z = unit(N(256, 32) + 1.5 * N(8, 32)[g]); K = Q.gram(z, 1.0, "combo"); hard = ((g[:, None] == g[None]) & (im[:, None] != im[None])).double(); hard = hard / hard.sum(1, keepdim=True)
V, W, B = Q.decompose(K, hard, im); V0, W0, B0 = HARD.decompose(K, g, im); check("hard groups: W equals the penalty of steer_exp50 B, V close", abs(float(W - W0)) < 1e-12 and abs(float(V - V0)) < 0.02, f"W {float(W):.4f} {float(W0):.4f}, V {float(V):.4f} {float(V0):.4f}")
c = unit(N(8, 16)[g] + .1 * N(256, 16)).requires_grad_(True); p = Q.neighbours(c, im); check("weights: rows sum to 1, none on the own image, no gradient", bool((p.sum(1) - 1).abs().max() < 1e-9) and float(p[im[:, None] == im[None]].abs().max()) == 0 and not p.requires_grad)
for nm, y in (("clustered", c.detach()), ("spread out", unit(N(256, 128))), ("nearly collapsed", unit(N(1, 32) + 1e-3 * N(256, 32))), ("one outlier", torch.cat([unit(N(1, 32) + .05 * N(255, 32)), unit(N(1, 32))]))):
    e = 1 / Q.neighbours(y.float(), im).pow(2).sum(1); check(f"bandwidth, {nm}: every row has 254/16 = 15.9 effective neighbours", float((e - 254 / 16).abs().max()) < 0.1, f"{float(e.min()):.2f} to {float(e.max()):.2f}")
check("clustered conditions: close to the hard groups", abs(float(Q.decompose(K, p, im)[2] - B)) < 0.1 * float(B), f"B {float(Q.decompose(K, p, im)[2]):.4f}, hard {float(B):.4f}")
v_, w_, b_ = Q.decompose(K, p, im); byhand = 1 - sum(float((p[q] * K[q]).sum()) for q in range(256)) / 256; check("V = W + B, and W by an explicit loop", abs(float(v_ - w_ - b_)) < 1e-12 and abs(float(w_) - byhand) < 1e-12)
sg = torch.Generator(dev).manual_seed(5); sh = torch.tensor([float(Q.decompose(K, Q.shuffled(p, 128, sg), im)[2]) for _ in range(300)]); check("shuffled reference: B is zero on average", abs(float(sh.mean())) < 4 * float(sh.std()) / 300 ** .5 + 1e-3, f"{float(sh.mean()):+.5f} +- {float(sh.std()):.5f} (true reference {float(b_):.4f})")
r = []
for _ in range(300):
    y, t = unit(N(128, 16)), unit(N(128, 32)); r.append(float(Q.decompose(Q.gram(torch.cat([t, t]), 1.0, "combo"), Q.neighbours(torch.cat([y, y]), im), im)[2]))
r = torch.tensor(r); check("unrelated variables: B is zero on average", abs(float(r.mean())) < 4 * float(r.std()) / 300 ** .5 + 1e-3, f"{float(r.mean()):+.5f} +- {float(r.std()):.5f}")
def sample(n_, k_):                                                 # noqa: E302    15 conditions, z depends on them; two views per image
    me = torch.Generator(dev).manual_seed(9); mu, nu = (torch.randn(15, 16, device=dev, dtype=torch.float64, generator=me) for _ in range(2)); q = torch.randint(0, 15, (n_,), device=dev).repeat(2); j = torch.arange(n_, device=dev).repeat(2); d_ = Q.decompose(Q.gram(unit(.6 * mu[q] + N(2 * n_, 16)), 1.0, "combo"), Q.neighbours(unit(nu[q] + .15 * N(2 * n_, 16)), j, k_), j); return [float(t) for t in d_]
small = torch.tensor([sample(128, 1 / 16) for _ in range(200)]); big = torch.tensor([sample(2048, 1 / 16) for _ in range(5)]).mean(0); bias = (small.mean(0) - big) / big; check("finite batches: mean of V, W, B at 128 images within 10 % of 2,048 images", bool((bias.abs() < .1).all()), " ".join(f"{n_} {100 * float(q):+.1f} %" for n_, q in zip("VWB", bias)))
x = N(24, 6).requires_grad_(True); i2 = torch.arange(12, device=dev).repeat(2); p2 = Q.neighbours(unit(N(24, 5)), i2, .3)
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
R1, R2 = X.reference(m, x1[:2 * n], torch.cat([x2, x2[:n].flip(0)])); ctx = dict(n=n, rho=1.0, s=s, kernel="combo", R2=R2[:2 * n], R2p=R2[2 * n:], i=i, p=i + 100, w2=X.E.kernel(R1, s[1]), im=im, med={k: 1.0 for k in X.HEADS}, nb={1: Q.neighbours(R2[:2 * n], im, .2), 2: Q.neighbours(R1, im, .2)})
cE, cH = dict(r1=.7, r2=1.3, u1=2.0, u2=.4), dict(r1=.5, r2=2.0, u1=3.0, u2=1.1); run = lambda *a, **k: grads(lambda: X.accumulate(m, gr, prefs, x1, x2, ctx, *a, **k))      # noqa: E731
o_ = grads(lambda: OLD.accumulate(m, gr, prefs, x1, x2, ctx, {}, False)); n_ = run({}, {}, False, False); check("C without removal = the training step of steer_exp50 A", gap(n_, o_, params) < 1e-9, f"{gap(n_, o_, params):.1e}")
A = run(cE, cE, True, False); B_ = run(cE, cH, True, True); check("ENCODERS: the gradient of D is the gradient of C", gap(B_, A, ke) < 1e-9, f"{gap(B_, A, ke):.1e}"); check("HEADS: the gradients of C and D differ", gap(B_, A, kh) > 1e-2, f"{gap(B_, A, kh):.2f}")
refA, refB = ({k: torch.zeros_like(q) for k, q in params.items()} for _ in range(2)); act = {o: sum(l_[j] > 0 for l_ in prefs) for j, o in enumerate(("R", "U1", "U2"))}; total = {o: sum(l_[j] for l_ in prefs) / 15 for j, o in enumerate(("R", "U1", "U2"))}; fam = {o: {id(q) for q in gr[o]} for o in gr}
for lam in prefs:                                             # both objectives written by hand
    acq, pen = X.terms(m, x1, x2, lam, ctx, True)
    for j, o in enumerate(("R", "U1", "U2")):
        if lam[j] > 0:
            for co, ref, ks, wt in ((cE, refA, [*params], lam[j] / 15), (cH, refB, kh, total[o] / act[o])):
                l_ = wt * (acq[o] + sum(co[k] * pen[k] for k in pen if X.OF[k] == o)); sel = [k for k in ks if id(params[k]) in fam[o]]
                for k, t in zip(sel, torch.autograd.grad(l_, [params[k] for k in sel], retain_graph=True, allow_unused=True)):
                    ref[k] += 0 if t is None else t
check("C = the preference-weighted objective by hand, all parameters", gap(A, refA, params) < 1e-9, f"{gap(A, refA, params):.1e}"); check("D, encoders = the preference-weighted objective by hand", gap(B_, refA, ke) < 1e-9, f"{gap(B_, refA, ke):.1e}")
check("D, heads = equal weights over the active preferences, total weight of C, by hand", gap(B_, refB, kh) < 1e-9, f"{gap(B_, refB, kh):.1e}, active {act}, total weight per head { {o: round(v_, 4) for o, v_ in total.items()} }")
one = lambda lam: grads(lambda: X.accumulate(m, gr, [lam], x1, x2, ctx, {}, cH, True, True))      # noqa: E731
for lam, off in (((1., 0., 0.), ("proj_u1", "proj_u2")), ((0., 1., 0.), ("proj_r1", "proj_r2", "proj_u2"))):
    G = one(lam); n1 = [k for k in kh if k.split(".")[0] in off]; check(f"preference {lam}: heads with weight zero receive nothing from it", max(float(G[k].abs().max()) for k in n1) == 0)
sd = []; Ds = run(cE, cH, True, True, shadow=sd); ch = [q for o in hd for q in hd[o]]; ref = {id(q): A[k] for k, q in params.items()}; check("the clipping reference of D is the head gradient of C and changes nothing", gap(Ds, B_, params) < 1e-9 and abs(float(torch.stack([t.norm() for t in sd]).norm()) - float(torch.stack([ref[id(q)].norm() for q in ch]).norm())) < 1e-9)
ma, mb, da, db = {}, {}, {}, {}; a2 = run(cE, cE, True, False, meas=ma, detail=da); b2 = run(cE, cH, True, True, meas=mb, detail=db); check("measuring does not change the update", max(gap(a2, A, params), gap(b2, B_, params)) < 1e-9)
check("encoder coefficients are calibrated on the same numbers in C and D", all(abs(ma[k] - mb[k]) < 1e-9 * (1 + ma[k]) for k in ma if k[0] == "E") and all(abs(ma[f"H{k[1:]}"] - ma[k]) < 1e-12 for k in ma if k[0] == "E"))
check("per-preference strength: 10 active preferences per head", len(da) == 40 and len(db) == 40 and all(v == v and abs(v) < 1e9 for d in db.values() for v in d.values()))
# 3. E: eta multiplies the complete unique objectives, nothing else
et = {"U1": .5, "U2": 3.0}; G = run(cE, cE, True, False, eta=et); ref = {k: torch.zeros_like(q) for k, q in params.items()}
for lam in prefs:                                             # by hand
    acq, pen = X.terms(m, x1, x2, lam, ctx, True); l_ = sum(lam[j] / 15 * et.get(o, 1.0) * (acq[o] + sum(cE[k] * pen[k] for k in pen if X.OF[k] == o)) for j, o in enumerate(("R", "U1", "U2")) if lam[j] > 0)
    for o in gr:
        if o in acq:
            part = lam[("R", "U1", "U2").index(o)] / 15 * et.get(o, 1.0) * (acq[o] + sum(cE[k] * pen[k] for k in pen if X.OF[k] == o)); sel = [k for k in params if id(params[k]) in {id(q) for q in gr[o]}]
            for k, t in zip(sel, torch.autograd.grad(part, [params[k] for k in sel], retain_graph=True, allow_unused=True)):
                ref[k] += 0 if t is None else t
check("E = lambda_R L_R + eta_i lambda_Ui L_Ui by hand, complete objectives", gap(G, ref, params) < 1e-9, f"{gap(G, ref, params):.1e}"); check("eta = 1 gives C", gap(run(cE, cE, True, False, eta={"U1": 1.0, "U2": 1.0}), A, params) < 1e-12)
mc, me_, dc, de = {}, {}, {}, {}; run(cE, cE, True, False, meas=mc, detail=dc); run(cE, cE, True, False, meas=me_, detail=de, eta=et)
check("E: removal / acquisition is unchanged, in every head and at every preference in the encoder", all(abs(mc[f"E/rem/{k}"] / mc[f"E/acq/{k}"] - me_[f"E/rem/{k}"] / me_[f"E/acq/{k}"]) < 1e-9 for k in X.HEADS) and all(abs(dc[q]["encoder_ratio"] - de[q]["encoder_ratio"]) < 1e-9 for q in dc))
check("E: the same factor at every preference", all(abs(de[q]["head_acquisition_applied"] / dc[q]["head_acquisition_applied"] - et.get(X.OF[q[0]], 1.0)) < 1e-9 for q in dc if dc[q]["head_acquisition_applied"] > 0))
before = grads(lambda: None); nb_ = X.base_norms(m, x1, x2, ctx); acq = X.terms(m, x1, x2, X.C, ctx, False)[0]; kb = [k for k in ke if k.startswith("enc_m2") and not any(q in k for q in ("A_r", "B_r", "A_u", "B_u"))]; hand = [torch.cat([(torch.zeros_like(params[k]) if t is None else t).flatten() for k, t in zip(kb, torch.autograd.grad(acq[o], [params[k] for k in kb], retain_graph=True, allow_unused=True))]).norm() for o in ("R", "U2")]
check("E: measured norms = gradients on the base only, and no .grad is written", abs(nb_[2][0] / float(hand[0]) - 1) < 1e-9 and abs(nb_[2][1] / float(hand[1]) - 1) < 1e-9 and all(q.grad is None for q in params.values()))
check("E: eta is the ratio of medians, with limits x2 and [1/4, 4]", abs(X.new_eta([(1, 2, 0), (3, 2, 0), (2, 2, 0)], 1.0) - 1) < 1e-6 and X.new_eta([(9, 1, 0)], 1.0) == 2 and X.new_eta([(9, 1, 0)], 3.0) == 4 and X.new_eta([(1, 90, 0)], .3) == .25)
# 4. AN, CN: no routing
fg = X.free_groups(m); ids = lambda ks: {id(params[k]) for k in ks}; pre = lambda *q: [k for k in params if k.startswith(q)]      # noqa: E731
check("no routing: L_R reaches both encoders and r1, r2; L_Ui encoder i and u_i; nothing else", {o: {id(q) for q in v_} for o, v_ in fg.items()} == {"R": ids(pre("enc_", "proj_r")), "U1": ids(pre("enc_m1", "proj_u1")), "U2": ids(pre("enc_m2", "proj_u2"))})
def plain(co):                                                      # noqa: E302    the whole objective, one ordinary backward pass, no list of parameters anywhere
    def f():
        for lam in prefs:
            acq, pen = X.terms(m, x1, x2, lam, ctx, True); sum(lam[("R", "U1", "U2").index(o)] / 15 * (acq[o] + sum(co.get(k, 0.0) * pen[k] for k in pen if X.OF[k] == o)) for o in acq).backward()
    return grads(f)
fr = lambda co, pen_: grads(lambda: X.accumulate(m, fg, prefs, x1, x2, ctx, co, co, pen_, False)); GA, GC = fr({}, False), fr(cE, True)      # noqa: E731
for nm, a_, co in (("AN", GA, {}), ("CN", GC, cE)):
    pb = plain(co); check(f"{nm} = ordinary backpropagation of the whole preference-weighted objective, all parameters", gap(a_, pb, params) < 1e-9, f"{gap(a_, pb, params):.1e}")
kad = [k for k in ke if any(q in k for q in ("A_r", "B_r", "A_u", "B_u"))]; same_ = [k for k in params if k not in kad]
for nm, a_, b_ in (("AN against A", GA, n_), ("CN against C", GC, A)):
    check(f"{nm}: same gradient on the base and on the four heads; only the adapters differ", gap(a_, b_, same_) < 1e-9 and min(float((a_[k] - b_[k]).norm() / b_[k].norm()) for k in kad) > 1e-3, f"base and heads {gap(a_, b_, same_):.1e}, adapters differ by {np.median([float((a_[k] - b_[k]).norm() / b_[k].norm()) for k in kad]):.2f} (median, relative)")
for lam, off in (((1., 0., 0.), ("A_u", "B_u")), ((0., .5, .5), ("A_r", "B_r"))):
    G = grads(lambda: X.accumulate(m, fg, [lam], x1, x2, ctx, {}, {}, False, False)); check(f"preference {lam}: adapters with coefficient zero receive nothing", max(float(G[k].abs().max()) for k in ke if any(q in k for q in off)) == 0)
before = {k: q.detach().clone() for k, q in params.items()}; grads(lambda: None); fn_ = X.family_norms(m, x1, x2, ctx); check("gradient monitoring writes no gradient and changes no weight", all(q.grad is None for q in params.values()) and all(torch.equal(before[k], q) for k, q in params.items()) and len(fn_) == 18)
print("VERIFY", "FAIL: " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
