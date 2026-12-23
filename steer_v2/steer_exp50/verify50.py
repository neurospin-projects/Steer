"""steer_exp50: numerical checks before training (no data needed).    python3 steer_v2/steer_exp50/verify50.py"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train50 as X                                                # noqa: E402
import removal as Q                                                # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"; bad = []


def check(name, ok, info=""):
    print("OK   " if ok else "WRONG", name, info, flush=True); bad.extend([] if ok else [name])


torch.manual_seed(0); unit = lambda x: F.normalize(x, dim=1); N = lambda *s: torch.randn(*s, device=dev, dtype=torch.float64)      # noqa: E731
# 1. the decomposition
g = torch.arange(1500, device=dev) % 15; ctr = N(15, 32); z = unit(N(1500, 32) + 1.0 * ctr[g]); im = torch.arange(1500, device=dev); med = Q.median_sqdist(z)
for kern in ("gauss", "combo"):
    K = Q.gram(z, med, kern); V, W, B = Q.decompose(K, g, im); A = F.one_hot(g).double(); s = torch.zeros(15, 15, device=dev, dtype=torch.float64)
    for a in range(15):
        for b in range(15):
            q = K[g == a][:, g == b]; s[a, b] = q.mean() if a != b else (q.sum() - q.diagonal().sum()) / (len(q) * (len(q) - 1))
    ref = float((s.diagonal()[:, None] + s.diagonal()[None] - 2 * s).mean() / 2); check(f"{kern}: B = unbiased squared MMD by explicit loops", abs(ref - float(B)) < 1e-10, f"{float(B):.5f}")
    old = float(((A.T @ K @ A).diagonal() / A.sum(0)).sum() / 1500 - K.mean()); check(f"{kern}: large-sample value close to the Exp51BAL formula", abs(old - float(B)) < 0.1 * old + 0.01, f"Exp51BAL {old:.4f}, here {float(B):.4f}")
    t = []; r = []; o = []
    for _ in range(400):
        i = torch.randperm(1500, device=dev)[:128]; k2 = K[i][:, i]; t.append(float(Q.decompose(k2, g[i], im[i])[2])); h = torch.randint(0, 15, (128,), device=dev); r.append(float(Q.decompose(k2, h, im[i])[2])); A = F.one_hot(h, 15).double(); o.append(float(((A.T @ k2 @ A).diagonal() / A.sum(0).clamp(min=1)).sum() / 128 - k2.mean()))
    t, r, o = map(torch.tensor, (t, r, o)); check(f"{kern}: batches of 128 estimate the full value", abs(float(t.mean()) - float(B)) < 0.08 * float(B), f"{float(t.mean()):.4f} vs {float(B):.4f}")
    check(f"{kern}: random groups give zero on average", abs(float(r.mean())) < 4 * float(r.std()) / 20, f"{float(r.mean()):+.5f} (Exp51BAL formula at this batch size: {float(o.mean()):+.4f})")
x = N(24, 6).requires_grad_(True); gg, ii = torch.arange(24, device=dev) % 3, torch.arange(12, device=dev).repeat(2); gg = gg[:12].repeat(2)
for kern in ("gauss", "combo"):
    for kind in "WB":
        check(f"{kern} {kind}: gradient equals finite differences", torch.autograd.gradcheck(lambda y: Q.penalty(unit(y), gg, ii, .8, kern, kind)[0], (x,), eps=1e-6, atol=1e-6))
y = unit(N(32, 6)); check("two views of one image do not count as group structure", abs(float(Q.decompose(Q.gram(torch.cat([y, y]), 1.0, "combo"), torch.zeros(64, device=dev).long(), torch.arange(32, device=dev).repeat(2))[2])) < 1e-12)
c = Q.coefficient([2.0] * 5, [0.1] * 5); check("coefficient: first value, x2 limit, /2 limit, cap", abs(c - 10) < 1e-4 and Q.coefficient([2.], [1e-9], c, c) == 2 * c and Q.coefficient([2.], [100.], c, c) == c / 2 and Q.coefficient([2.], [1e-9], 9 * c, c) == 10 * c)

# 2. the model and the original STEER objective (double precision, so that rounding cannot hide an error)
m = {k: v.double() for k, v in X.make(42, dev).items()}; gr = X.T.exclusive_groups(m); n = 16; x1, x2 = N(3 * n, 3, 224, 224), N(2 * n, 3, 224, 224)
with torch.no_grad():
    for e in ("enc_m1", "enc_m2"):                                  # adapters start at zero output: give them a value so that routing errors cannot hide
        for nm, p in m[e].named_parameters():
            if "A_r" in nm or "A_u" in nm:
                p.normal_(0, 0.02)
params = {f"{k}.{nm}": p for k in X.NETS for nm, p in m[k].named_parameters()}; check("every parameter is trainable and in a routing group", all(p.requires_grad for p in params.values()) and {id(p) for q in gr.values() for p in q} == {id(p) for p in params.values()})
check("sizes: encoders 256, heads 128", X.encode(m, 1, x1[:2], X.C).shape[1] == 256 and all(m[f"proj_{k}"].net[-1].out_features == 128 and m[f"proj_{k}"].net[0].out_features == 256 for k in X.HEADS))


def grads(f):
    for p in params.values():
        p.grad = None
    f(); return {k: torch.zeros_like(p) if p.grad is None else p.grad.clone() for k, p in params.items()}


def gap(a, b):
    return max(float((a[k] - b[k]).norm() / (b[k].norm() + 1e-8 + 1e-3 * max(float(v.norm()) for v in b.values()))) for k in a)


prefs = X.schedule_prefs("palora", X.GRID, 100, 3600); ctx = dict(n=n, rho=0.0, s=None, kernel="combo"); X.T.CLUB_OFF = True
new = grads(lambda: X.accumulate(m, gr, prefs, x1, x2, ctx, {}, False)); views = ([x1[:n], x1[n:2 * n]], [x2[:n], x2[n:]]); old = grads(lambda: X.T.exclusive_step(m, views, prefs, False, dev, gr, 1.0 / len(prefs)))
check("without the new terms: gradient = exclusive step of Exp27 D (CLUB off), 15 preferences", gap(new, old) < 1e-8, f"largest relative difference {gap(new, old):.1e}")
i = torch.arange(n, device=dev); R1, R2 = X.reference(m, x1[:2 * n], torch.cat([x2, x2[:n].flip(0)])); s = (0.5, 0.5); full = ctx | dict(rho=1.0, s=s, R2=R2[:2 * n], R2p=R2[2 * n:], i=i, p=i + 100, w2=X.E.kernel(R1, s[1]), im=torch.cat([i, i]), g={1: (i % 4).repeat(2), 2: (i % 3).repeat(2)}, med={k: 1.0 for k in X.HEADS}); check("negative weights and groups carry no gradient", not R1.requires_grad and not R2.requires_grad)
co = dict(r1=.7, r2=1.3, u1=2.0, u2=.4); lam = (.5, .3, .2)

# 3. routing of every term, one at a time
fam = lambda k: k.split(".")[0] + ("" if k.startswith("proj") else "/R" if ("A_r" in k or "B_r" in k) else "/U" if ("A_u" in k or "B_u" in k) else "/base")      # noqa: E731
want = {"R": {"enc_m1/base", "enc_m2/base", "enc_m1/R", "enc_m2/R", "proj_r1", "proj_r2"}, "U1": {"enc_m1/base", "enc_m1/U", "proj_u1"}, "U2": {"enc_m2/base", "enc_m2/U", "proj_u2"}}
for o, v in (("R", (1., 0., 0.)), ("U1", (0., 1., 0.)), ("U2", (0., 0., 1.))):
    G = grads(lambda: X.accumulate(m, gr, [v], x1, x2, full, co, True)); got = {fam(k) for k, t in G.items() if float(t.abs().sum()) > 0}
    dead = set() if o == "R" else {f"enc_m{o[1]}/R"}; check(f"preference {o}: only L_{o} and its penalties, on its own parameters", got <= want[o] and want[o] - got == set() and not (got & dead), str(sorted(got)))
acq, pen = X.terms(m, x1, x2, lam, full, True)
for k, p in pen.items():
    o = X.OF[k]; t = torch.autograd.grad(p, list(params.values()), retain_graph=True, allow_unused=True); got = {fam(nm) for nm, v in zip(params, t) if v is not None and float(v.abs().sum()) > 0}; hd = {q for q in got if q.startswith("proj")}
    check(f"D({k}) reaches head {k} and encoder M{k[1]} only", hd == {f"proj_{k}"} and all(q.startswith("proj") or f"m{k[1]}/" in q for q in got))
G = grads(lambda: X.accumulate(m, gr, [lam], x1, x2, full, co, True)); acq, pen = X.terms(m, x1, x2, lam, full, True); L = {"R": lam[0] * (acq["R"] + co["r1"] * pen["r1"] + co["r2"] * pen["r2"]), "U1": lam[1] * (acq["U1"] + co["u1"] * pen["u1"]), "U2": lam[2] * (acq["U2"] + co["u2"] * pen["u2"])}; ref = {k: torch.zeros_like(p) for k, p in params.items()}
for o, l_ in L.items():
    for (k, p), t in zip(params.items(), torch.autograd.grad(l_, list(params.values()), retain_graph=True, allow_unused=True)):
        if t is not None and fam(k) in want[o]:
            ref[k] += t
check("complete routed gradient = the written objective, routed by hand", gap(G, ref) < 1e-8, f"{gap(G, ref):.1e}")
zero = grads(lambda: X.accumulate(m, gr, [lam], x1, x2, full, {}, True)); ctl = grads(lambda: X.accumulate(m, gr, [lam], x1, x2, full, {}, False)); ms = {}; mea = grads(lambda: X.accumulate(m, gr, [lam], x1, x2, full, {}, True, ms))
check("A: measuring the penalties does not change the update", max(gap(zero, ctl), gap(mea, ctl)) < 1e-8, f"{max(gap(zero, ctl), gap(mea, ctl)):.1e}"); check("both gradient norms measured for the four heads", len(ms) == 8 and min(ms.values()) > 0)
q = X.conflicts(m, gr, x1, x2, full, co); check("conflict diagnostics are finite", all(abs(v) < 1e6 for v in q.values()))
print("VERIFY", "FAIL: " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
