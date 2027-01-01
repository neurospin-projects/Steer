"""Exp88, technical checks of the specification (step 4) on synthetic inputs, real architectures.   STD=pref|fixed DS=av|mm|tri python3 std88.py run check88.py"""
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

import std88 as Z

DS, KIND, dev = Z.DS, Z.KIND, "cuda"; torch.manual_seed(0); bad = []; B = 64; C = (1 / 3,) * 3; GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)]; LAMS = [C, (1., 0., 0.), (0., 1., 0.), (0., 0., 1.), (.5, .25, .25)]


def ck(n, ok, info=""): print("OK   " if ok else "WRONG", n, info, flush=True); bad.extend([] if ok else [n])      # noqa: E702


if DS == "tri":
    import train50c as X; import train54 as S; import conditional as Q      # noqa: E401,E702
    m = X.make(42, dev); enc = lambda k, x, ls: torch.stack([X.encode(m, k, x, l_) for l_ in ls]); raw = lambda k, x, ls: m[f"enc_m{k}"].std_raw(x, [(l_[0], l_[k]) for l_ in ls]); G = X.T.exclusive_groups(m); x = {k: torch.randn(2 * B, 3, 224, 224, device=dev) for k in (1, 2)}      # noqa: E731
    sub = lambda n: {k: torch.randn(n, 3, 224, 224, device=dev) for k in (1, 2)}      # noqa: E731
    save = lambda p: [torch.save(v.state_dict(), f"{p}/{k}.pth") for k, v in m.items()]; load = lambda p: [v.load_state_dict(torch.load(f"{p}/{k}.pth", weights_only=True)) for k, v in m.items()]      # noqa: E731
else:
    import importlib; P = importlib.import_module(dict(av="pipe72", mm="pipe67")[DS]); P.install(tempfile.mkdtemp()); N, O, S, Q = P.N, P.O, P.TR.S, P.O.Q      # noqa: E702

    def sub(n):
        if DS == "av": return {1: torch.rand(n, 1, 28, 28, device=dev), 2: torch.rand(n, 1, 112, 112, device=dev)}      # noqa: E701
        q = {k: torch.cat([torch.randn(n, 30, 768, device=dev), torch.ones(n, 30, 1, device=dev)], 2) for k in (1, 2)}; q[2][:, 20:, -1] = 0; return q
    D = type("D", (), dict(dim={1: 3, 2: 5} if DS == "av" else {1: 768, 2: 768})); m = N.make(D, 42, dev, False); enc = lambda k, x, ls: P.encode_many(m, k, x, ls); raw = lambda k, x, ls: m[f"enc_m{k}"].std_raw(x, [(l_[0], l_[k]) for l_ in ls]); G = O.groups(m, True); x = sub(2 * B); save, load = (lambda p: N.save(m, p)), (lambda p: N.load(m, p))      # noqa: E731
for n, p in [(n, p) for k in (1, 2) for n, p in m[f"enc_m{k}"].named_parameters()]:      # adapters are zero at the start: give them a size
    if any(f"A_{f}" in n for f in "ru"): torch.nn.init.normal_(p, std=.02)      # noqa: E701
def dbl(f):
    """f() with weights and inputs in double precision: rounding vanishes, a true dependence between rows or preferences stays"""
    [v.double() for v in m.values()]; y = {k: x[k].double() for k in (1, 2)}; r = f(y); [v.float() for v in m.values()]; return r


CL = sub(600); Z.DATA.update({k: (lambda k=k: iter(CL[k].split(200))) for k in (1, 2)}); Z.TRAIN = True; im = torch.arange(B, device=dev).repeat(2); [v.train(False) for v in m.values()]
with torch.no_grad():
    for k in (1, 2):
        h, e = raw(k, x[k], LAMS), enc(k, x[k], LAMS); mu, var = Z.moments(h[0] if KIND == "fixed" else h); w = F.normalize((h - mu) / (var + 1e-3 * var.mean(-1, keepdim=True)).sqrt(), dim=-1); ck(f"equation of net87 M{k}", (w - e).abs().max() < 2e-4, float((w - e).abs().max()))
        z = Z.output(m[f"enc_m{k}"], x[k], [(l_[0], l_[k]) for l_ in LAMS]); q = slice(0, 1) if KIND == "fixed" else slice(None); ck(f"mean 0, variance var/(var+eps) M{k}", z[q].mean(1).abs().max() < 1e-3 and (z[q].var(1, unbiased=False) - (var / (var + 1e-3 * var.mean(-1, keepdim=True))).view(z[q].shape[0], -1)).abs().max() < 1e-3, (float(z[q].mean(1).abs().max()), float(z[q].var(1, unbiased=False).min())))
        one = torch.cat([enc(k, x[k], [l_]) for l_ in LAMS]); q = dbl(lambda y: float((torch.cat([enc(k, y[k], [l_]) for l_ in LAMS]) - enc(k, y[k], LAMS)).abs().max())); ck(f"a preference alone = together with others M{k}", q < 1e-6, ("double", q, "single", float((one - e).abs().max()), "largest |mean|/sd", float((mu.abs() / (var + 1e-3 * var.mean(-1, keepdim=True)).sqrt()).max())))
        o = m[f"enc_m{k}"]; f = o.std_raw
        if DS != "tri": o.std_off = True; a = enc(k, x[k], LAMS); o.std_off = False; ck(f"switched off = original output M{k}", torch.equal(a, F.normalize(h, dim=-1)))      # noqa: E701,E702
        else: ck(f"raw output normalised = original output M{k}", torch.equal(type(o).head_mix_from_feat(o, x[k], .5, .25), F.normalize(f(x[k], [(.5, .25)])[0], dim=-1)))      # noqa: E701
        hh = h[:1].clone(); hh[..., 0] = 3.; hh[..., 1] = 3 + 1e-7 * torch.randn(hh.shape[1], device=dev); z = Z.z_(hh, *Z.moments(hh)); ck(f"dimension without variance stays finite and small M{k}", torch.isfinite(z).all() and z[..., :2].abs().max() < 1e-2, float(z[..., :2].abs().max()))

ctx = dict(im=im, kernel="combo", w={1: None, 2: None}); R = {}
with torch.no_grad(): R = {k: m[f"proj_r{k}"](enc(k, x[k], [C])[0]) for k in (1, 2)}; ctx["med"] = {f"h{k}": Q.median_sqdist(enc(k, x[k], [C])[0]) for k in (1, 2)}      # noqa: E701,E702
ctx["nb"] = {k: Q.neighbours(R[3 - k], im) for k in (1, 2)}; ck("references carry no gradient", not any(r.requires_grad for r in R.values()) and not any(q.requires_grad for q in ctx["nb"].values()))
for k in (1, 2):
    e = m[f"enc_m{k}"]; ps = list(e.named_parameters()); pen = lambda l_: S.encoder_penalty(enc(k, x[k], [l_])[0], k, l_, ctx); ad = lambda f: [p for n, p in ps if f"_{f}" in n.rsplit(".", 1)[-1] and n.rsplit(".", 1)[-1][0] in "AB"]; no = lambda g: max([float(v.abs().max()) for v in g if v is not None] + [0.])      # noqa: E731
    for v, l_, f, off in (("R", (1., 0., 0.), "r", "u"), (f"U{k}", tuple(float(j == k) for j in range(3)), "u", "r")):
        p = pen(l_); ga = torch.autograd.grad(p, [q for _, q in ps], allow_unused=True); g = dict(zip([n for n, _ in ps], ga)); on, of = no([g[n] for n, q in ps if any(q is a for a in ad(f))]), no([g[n] for n, q in ps if any(q is a for a in ad(off))]); ck(f"penalty at {v} M{k}: finite, reaches the active adapters only", bool(torch.isfinite(p)) and all(t is None or torch.isfinite(t).all() for t in ga) and on > 0 and of == 0, (round(float(p), 4), on, of))
    base = [q for n, q in ps if not S.is_ad(n)] if hasattr(S, "is_ad") else None; norm = lambda g: float(sum(v.double().pow(2).sum() for v in g if v is not None).sqrt()); a = norm(torch.autograd.grad(pen(C), base, allow_unused=True)); V, W, _ = S.shares(enc(k, x[k], [C])[0], k, ctx); b = norm(torch.autograd.grad(C[0] * W / (V + Q.EPS), base, allow_unused=True)); ck(f"the two parts cancel at the centroid M{k}", a < 1e-3 * b, (a, b))
    h0 = raw(k, x[k][:32], [(1., 0., 0.)])[0].detach().double().requires_grad_(True); mk = im[:32] * 0 + torch.arange(16, device=dev).repeat(2); nb = Q.neighbours(R[3 - k][:32], mk); c2 = dict(im=mk, med=ctx["med"], nb={k: nb}, kernel="combo"); fn = lambda h: S.encoder_penalty(F.normalize(Z.z_(h, *(Z.moments(h) if KIND == "pref" else [t.detach() for t in Z.moments(h0)])), dim=-1), k, (1., 0., 0.), c2); g, = torch.autograd.grad(fn(h0), h0); d = torch.randn_like(h0); d = d / d.norm() * h0.norm() * 1e-5; num = float(fn(h0 + d) - fn(h0 - d)) / 2; ck(f"penalty gradient against finite differences M{k}", abs(num - float((g * d).sum())) < 1e-4 * abs(num) + 1e-12, (num, float((g * d).sum())))      # noqa: E731
if DS != "tri":
    for p in [p for v in m.values() for p in v.parameters()]: p.grad = None      # noqa: E701
    O.step(m, G, [(1., 0., 0.)], x, ctx, {}); z = {n: float(p.grad.abs().max()) if p.grad is not None else 0. for k in (1, 2) for n, p in ((f"M{k}." + n, p) for n, p in m[f"enc_m{k}"].named_parameters())}; u = {h: max([float(p.grad.abs().max()) for p in m[f"proj_{h}"].parameters() if p.grad is not None] + [0.]) for h in ("r1", "r2", "u1", "u2")}; ck("routing: L_R changes bases, R adapters, r heads only", max(v for n, v in z.items() if "_u" in n.rsplit(".", 1)[-1]) == 0 and min(max(v for n, v in z.items() if n[:2] == q and "_r" in n.rsplit(".", 1)[-1]) for q in ("M1", "M2")) > 0 and u["u1"] == u["u2"] == 0 < u["r1"], u)
else:
    acq = X.terms(m, x[1], x[2], (.5, .25, .25), ctx | dict(rho=0., s=None, R2=R[2], R2p=None, i=im[:B], p=im[:B], w2=None, n=B), False)[0]; ids = {id(p) for p in G["R"]}; g = torch.autograd.grad(acq["R"], G["R"], allow_unused=True); ad_u = [n for k in (1, 2) for n, p in m[f"enc_m{k}"].named_parameters() if id(p) in ids and "_u" in n.rsplit(".", 1)[-1]]; ck("routing: the group of L_R holds no U adapter, its gradient is finite", not ad_u and all(v is None or torch.isfinite(v).all() for v in g))
t = tempfile.mkdtemp(); save(t); Z.TRAIN = False; [v.train(False) for v in m.values()]
with torch.no_grad():
    for k in (1, 2):
        L = [*GRID, C]; a = enc(k, x[k], L); q = dbl(lambda y: float((enc(k, y[k][:7], L) - enc(k, y[k], L)[:, :7]).abs().max())); ck(f"stored statistics: a row does not depend on its batch M{k}", q < 1e-6, ("double", q, "single", float((enc(k, x[k][:7], L) - a[:, :7]).abs().max()))); h = raw(k, CL[k], [C])[0].double(); ck(f"stored statistics = clean training samples M{k}", (m[f"enc_m{k}"].std_mean[15] - h.mean(0)).abs().max() < 1e-3 * h.std() + 1e-5); globals()[f"a{k}"] = a
    for v in m.values():
        for p in v.parameters(): p.add_(1.)      # noqa: E701
        if hasattr(v, "std_mean"): v.std_mean.zero_(); v.std_var.zero_(); v.std_ready.zero_()      # noqa: E701,E702
    load(t); ck("save and reload: same outputs", all(torch.equal(enc(k, x[k], [*GRID, C]), globals()[f"a{k}"]) for k in (1, 2)))
    try: enc(1, x[1], [(.4, .3, .3)]); ck("a preference without statistics is refused", KIND == "fixed")      # noqa: E701,E702
    except StopIteration: ck("a preference without statistics is refused", KIND == "pref")      # noqa: E701
    v = torch.randn(200, 2 * B, 40, device=dev).double(); z = F.normalize(Z.z_(v, *Z.moments(v)), dim=-1); s = z @ z.transpose(1, 2) / .1; s.diagonal(dim1=1, dim2=2).fill_(-1e9); l_ = F.cross_entropy(s.flatten(0, 1), ((torch.arange(2 * B, device=dev) + B) % (2 * B)).repeat(200)); u = F.normalize(v, dim=-1); s = u @ u.transpose(1, 2) / .1; s.diagonal(dim1=1, dim2=2).fill_(-1e9); l0 = F.cross_entropy(s.flatten(0, 1), ((torch.arange(2 * B, device=dev) + B) % (2 * B)).repeat(200)); ck("batch statistics give no shortcut: unrelated 'pairs' have the same loss as without them", abs(float(l_ - l0)) < .03, (round(float(l_), 3), round(float(l0), 3)))
print("ALL CHECKS PASSED" if not bad else f"FAILED: {bad}", DS, KIND); sys.exit(bool(bad))
