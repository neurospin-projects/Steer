"""Exp70 and Exp71 on MM-IMDb: gradient checks on one real batch, no training. Reference: the unmodified step of obj53 (A1 = no penalty, 54E = encoder penalty)."""
import os, sys      # noqa: E401

import torch

HERE = os.path.dirname(os.path.abspath(__file__)); [sys.path.insert(0, os.path.join(HERE, "..", q)) for q in ("exp70_adapter_removal", "exp67_mmimdb")]; sys.path.insert(0, HERE)
import pipe67 as P, iso70, iso71real as I      # noqa: E401,E402
import tempfile      # noqa: E402

P.install(tempfile.mkdtemp()); O, TR = P.O, P.TR; D, N, S, Q, E = TR.D, TR.N, O.S, O.Q, O.E; dev = "cuda"; bad = []; torch.backends.cuda.matmul.allow_tf32 = False; data = D.Real("mmimdb", dev); m = N.make(data, 42, dev, False); N.mode(m, False)
with torch.no_grad():
    [q.normal_(0, .03) for v in m.values() for n, q in v.named_parameters() if n.split(".")[-1].startswith("A_")]
x = data.pair("train", D.batches(data, "standard", 42, 0)[0], 3); im = torch.arange(D.B, device=dev).repeat(2)
with torch.no_grad():
    R = {k: m[f"proj_r{k}"](N.encode(m, k, x[k], O.C)) for k in (1, 2)}
ctx = dict(im=im, kernel="combo", w={k: .3 + .7 * E.kernel(R[3 - k], .4) for k in (1, 2)}, nb={k: Q.neighbours(R[3 - k], im) for k in (1, 2)}, med=dict(h1=.6, h2=.7, r1=.8, r2=.9, u1=1., u2=1.1)); prefs = [tuple(v) for v in S.X.schedule_prefs("palora", S.GRID, 700, 1000)]; G = O.groups(m, True); gam, cf = {1: .8, 2: 1.3}, dict(r1=.7, r2=1.3, u1=2., u2=.4); PA = {f"{k}.{n}": q for k, v in m.items() for n, q in v.named_parameters()}


def run(step, g):
    [setattr(p, "grad", None) for p in PA.values()]; step(m, G, prefs, x, ctx, g); return {k: torch.zeros_like(p) if p.grad is None else p.grad.clone() for k, p in PA.items()}


def check(t, ok, i=""):
    print("OK   " if ok else "WRONG", t, i, flush=True); bad.extend([] if ok else [t])


rel = lambda u, v, ks: max(float((u[k] - v[k]).norm() / (v[k].norm() + 1e-9)) for k in ks); AD = [k for k in PA if k.startswith("enc") and N.is_ad(k)]; BA = [k for k in PA if k.startswith("enc") and not N.is_ad(k) and PA[k].requires_grad]; HD = [k for k in PA if k.startswith("proj")]; T = 2e-3; old = O.step; a1, e54 = run(old, {}), run(old, gam)      # noqa: E731
acq, w, H, ix = O.acquisition(m, x, prefs, ctx); PQ = I.penalties(O, m, H, ix, prefs, ctx); e = []      # the batched head penalty against the penalty of TriFeature, one preference at a time
for q in I.HEADS:
    k = int(q[1]); j = 0 if q[0] == "r" else k; ref = sum(float(l_[j]) * float(Q.penalty(m[f"proj_{q}"](N.encode(m, k, x[k], l_)), ctx["nb"][k], im, ctx["med"][q], "combo", Q.KIND[q])[0]) for l_ in prefs if l_[j] > 0) / len(prefs); e.append(abs(ref - float(PQ[q])) / abs(ref))
check("Exp71: head penalty = the function used on TriFeature", max(e) < 1e-4, f"{max(e):.1e}")
I.install(O, TR); h = run(O.step, cf); check("Exp71: no penalty = A1", rel(run(O.step, {}), a1, PA) < T); check("Exp71: base = A1", rel(h, a1, BA) < T, f"{rel(h, a1, BA):.1e}"); check("Exp71: adapters = A1", rel(h, a1, AD) < T, f"{rel(h, a1, AD):.1e}")
d = {q: max(float((h[k] - a1[k]).norm() / (a1[k].norm() + 1e-9)) for k in HD if k.startswith(f"proj_{q}")) for q in I.HEADS}; check("Exp71: each of the four heads receives its penalty", min(d.values()) > 1e-3, str({k: round(v, 3) for k, v in d.items()})); one = run(O.step, dict(u1=2.)); check("Exp71: the penalty of u1 reaches u1 only", rel(one, a1, [k for k in PA if not k.startswith("proj_u1")]) < T)
M_ = TR.MEASURE71(m, x, 700, 1000, ctx); c = {q: TR.COEF71([M_[q]], None, None) for q in I.HEADS}; r = {q: c[q] * M_[q]["rem"] / M_[q]["acq"] for q in I.HEADS}; check("Exp71: coefficient gives ratio 0.5 on every head", all(abs(v - .5) < 1e-3 for v in r.values()), str({k: round(v, 3) for k, v in c.items()}))
O.step = old; iso70.install(S, O); e70 = run(O.step, gam); check("54E today: penalty in the base", rel(e54, a1, BA) > 1e-2, f"{rel(e54, a1, BA):.2f}"); check("Exp70: base = A1", rel(e70, a1, BA) < T, f"{rel(e70, a1, BA):.1e}"); check("Exp70: adapters = 54E", rel(e70, e54, AD) < T, f"{rel(e70, e54, AD):.1e}"); check("Exp70: heads = A1", rel(e70, a1, HD) < T); check("Exp70: adapters differ from A1", rel(e70, a1, AD) > 1e-3)
print("VERIFY71MM", "FAIL: " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
