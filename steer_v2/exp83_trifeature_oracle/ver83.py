"""Exp83 A, B: the variance decomposition of 54E against the true factors of TriFeature, frozen checkpoints (forward passes, and gradients that are never applied).
python3 ver83.py --seed 42 --models P A1 54E E70 E71 [--fast]   -> icml_outputs/exp83/<model>_s<seed>.pkl
A  V, W for {learned, shape, random, own private, other private} neighbours x 4 kernels x {h, g} x 16 preferences x 2 encoders, per batch; global within-factor variances on all held-out images
B  perfect shape neighbours corrupted from 0 to 100 %: estimate, penalty, gradient on the encoder parameters"""
import argparse, os, pickle, sys, time      # noqa: E401

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--fast", action="store_true"); A = ap.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp74_heldout_losses"))
sys.argv = ["loss74.py", "--source", "tri", "--models", f"A1@{A.seed}"]; import loss74 as L      # noqa: E402,E702
Q, dev, PF, C, CEN = L.O.S.Q, L.dev, L.PF, L.C, 15; from removal import SCALES      # noqa: E402,E702
nz = lambda x: F.normalize(x, dim=-1); t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:.0f} s]", *a, flush=True); KN = ("linear", "gauss", "poly2", "combo"); NB, NG, DR = (3, 2, 2) if A.fast else (23, 8, 5); LV = (0., .05, .1, .2, .3, .4, .5, .75, 1.)      # noqa: E731
rows = L.XT.rows(); lab = {f: torch.as_tensor(np.unique([int(q[c]) for q in rows["heldout"]], return_inverse=True)[1], device=dev) for f, c in (("shape", "R"), ("deformation", "U1"), ("texture", "U2"))}; OWN, OTH = {1: "deformation", 2: "texture"}, {1: "texture", 2: "deformation"}; BT = L.cut("test", 0)[:NB]


def raw(enc, k, x, ps):
    st, f = [], F.normalize
    def spy(q, *a, **b): st.append(q); return f(q, *a, **b)      # noqa: E306,E702
    F.normalize = spy
    try: h = enc(k, x, ps)      # noqa: E701
    finally: F.normalize = f      # noqa: E701
    g = torch.stack(st); assert g.shape == h.shape and torch.allclose(f(g, dim=-1), h, atol=1e-5); return g


def med_(z): D = torch.cdist(z.double(), z.double()) ** 2; i = torch.triu_indices(len(z), len(z), 1, device=dev); return float(D[i[0], i[1]].median())      # noqa: E302,E702


def grams(z, m, names=KN):
    z = z.double(); p = z @ z.transpose(-1, -2); n = p.diagonal(dim1=-2, dim2=-1); o = {}
    if set(names) & {"gauss", "combo"}: d = (n[..., None] + n[..., None, :] - 2 * p).clamp(min=0); G = sum(torch.exp(-d / (2 * s * m)) for s in SCALES) / len(SCALES)      # noqa: E701,E702
    for k in names: o[k] = {"linear": lambda: p, "gauss": lambda: G, "poly2": lambda: p ** 2, "combo": lambda: .5 * p ** 2 + .5 * G}[k]()      # noqa: E701
    return o


def vw(K, p, ok):
    """implemented estimator with the diagonal of the kernel written explicitly (1 for our kernel on normalised outputs). rows without a neighbour are left out of W"""
    dg = K.diagonal(dim1=-2, dim2=-1); r = p.sum(1) > .5; V = (dg - (K * ok).sum(-1) / ok.sum(1)).mean(-1); W = (dg - (p * K).sum(-1))[..., r].mean(-1); return torch.stack([V, W], -1)


def group(K, y, ok):
    """exact conditional variance given a label: every pair of different images with the same label"""
    s = (y[:, None] == y[None]).to(K.dtype) * ok; return vw(K, s / s.sum(1, keepdim=True).clamp(min=1), ok)


def shuffle(p, gen): n = len(p) // 2; q = torch.randperm(n, generator=gen, device=dev); q = torch.cat([q, q + n]); return p[q][:, q]      # noqa: E302,E702


def corrupt(same, wrong, q, gen):
    """each row keeps its number of neighbours m; q m of them (random rounding) are replaced from `wrong`. equal weights"""
    n = len(same); m = same.sum(1); r = torch.floor(q * m + torch.rand(n, generator=gen, device=dev)).clamp(max=m); r = torch.minimum(r, wrong.sum(1)); rk = lambda M: torch.rand(n, n, generator=gen, device=dev).masked_fill(~M, 9.).argsort(1).argsort(1)      # noqa: E731
    P = (same & (rk(same) < (m - r)[:, None])) | (wrong & (rk(wrong) < r[:, None])); return P.double() / P.sum(1, keepdim=True).clamp(min=1)


for name in A.models:
    plain, enc, m = L.load(f"{name}@{A.seed}"); ps = [C] if plain else PF; ce = 0 if plain else CEN; hd = lambda q, h: m[f"proj_{q}"](h.flatten(0, 1)).view(*h.shape[:2], -1); gen = torch.Generator(dev).manual_seed(83); out = dict(prefs=ps, A={}, glob={}, purity={}, B={}, grad={})      # noqa: E731
    with torch.no_grad():
        I = {k: torch.cat(list(torch.utils.data.DataLoader(L.XT.W.Imgs(L.XT.W.DATA, rows["train"][:3000], f"M{k}_path"), batch_size=250, num_workers=10))) for k in (1, 2)}; gc = {k: torch.cat([raw(enc, k, I[k][i:i + 250].float().to(dev), [C])[0] for i in range(0, 3000, 250)]) for k in (1, 2)}; MD = {("h", k): med_(nz(gc[k])) for k in gc} | {("g", k): med_(gc[k]) for k in gc} | {(q, k): med_(m[f"proj_{q}{k}"](nz(gc[k]))) for q in "ru" for k in gc}; out["median"] = MD
        G, RF, IM = {1: [], 2: []}, {1: [], 2: []}, []
        for t, i in enumerate(BT):
            x = L.data.pair("test", i, 0); im = torch.as_tensor(i, device=dev).repeat(2); IM.append(im); ok = (im[:, None] != im[None]).double()
            for k in (1, 2): G[k].append(raw(enc, k, x[k], ps)); RF[k].append(m[f"proj_r{k}"](nz(G[k][-1][ce])))      # noqa: E701
        for t, im in enumerate(IM):
            ok = (im[:, None] != im[None]).double()
            for k in (1, 2):
                eq = lambda f: ((lab[f][im][:, None] == lab[f][im][None]) & (ok > 0)).double(); nrm = lambda s: s / s.sum(1, keepdim=True).clamp(min=1); p = Q.neighbours(RF[3 - k][t], im); PS = {"learned": p, "shape": nrm(eq("shape")), "random": shuffle(p, gen), "own private": nrm(eq(OWN[k])), "other private": nrm(eq(OTH[k]))}; g = G[k][t]; h = nz(g)      # noqa: E731
                for q, v in PS.items(): out["purity"].setdefault((q, k), []).append([float((v * (lab[f][im][:, None] == lab[f][im][None])).sum(1)[v.sum(1) > .5].mean()) for f in ("shape", OWN[k], OTH[k])] + [float((1 / (v ** 2).sum(1).clamp(min=1e-12))[v.sum(1) > .5].mean())])      # noqa: E701
                for rep, z, kn in (("h", h, KN), ("g", g, KN), ("r", hd(f"r{k}", h), ("combo",)), ("u", hd(f"u{k}", h), ("combo",))):
                    for kk, K in grams(z, MD[rep, k], kn).items():
                        for q, v in PS.items(): out["A"].setdefault((rep, k, kk, q), []).append(vw(K, v, ok).cpu().numpy())      # noqa: E701
        out["A"] = {q: np.stack(v) for q, v in out["A"].items()}      # batch, preference, (V, W)
        im = torch.cat(IM); ok = (im[:, None] != im[None]).double(); say(name, "batches done")
        for k in (1, 2):
            R = torch.cat(RF[3 - k]); big = {"learned, all images": Q.neighbours(R, im), "learned, all images, 16 neighbours": Q.neighbours(R, im, 16 / len(im))}; Y = {"shape": lab["shape"][im], "own private": lab[OWN[k]][im], "other private": lab[OTH[k]][im]}; Y["shape and own"] = Y["shape"] * 100 + Y["own private"]
            for q, v in big.items(): out["purity"][q, k] = [[float((v * (y[:, None] == y[None])).sum(1).mean()) for y in (Y["shape"], Y["own private"], Y["other private"])]]      # noqa: E701
            for rep in ("h", "g"):
                Z = torch.cat([g if rep == "g" else nz(g) for g in G[k]], 1)
                for p in range(len(ps)):
                    for kk, K in grams(Z[p], MD[rep, k]).items():
                        for q, y in Y.items(): out["glob"].setdefault((rep, k, kk, q), []).append(group(K, y, ok).cpu().numpy())      # noqa: E701
                        for q, v in big.items(): out["glob"].setdefault((rep, k, kk, q), []).append(vw(K, v, ok).cpu().numpy())      # noqa: E701
        out["glob"] = {q: np.stack(v) for q, v in out["glob"].items()}; say(name, "global done; combo, encoder 1, centroid: B/V shape", *(round(float(1 - v[ce, 1] / v[ce, 0]), 3) for v in (out["glob"]["h", 1, "combo", "shape"], out["A"]["h", 1, "combo", "shape"].mean(0), out["A"]["h", 1, "combo", "learned"].mean(0))))
    # ---------------------------------------------------------------- B
    if name in ("P", "A1", "54E"):
        for k in (1, 2):
            pr = [q for q in m[f"enc_m{k}"].parameters() if q.requires_grad]
            for v, lam in (("C", C),) if plain else (("R", (1., 0., 0.)), ("U", tuple(float(j == k) for j in range(3)))):
                P_, first = {}, []
                for t, i in enumerate(BT[:NG]):
                    x = L.data.pair("test", i, 0)[k]; im = torch.as_tensor(i, device=dev).repeat(2); ok = (im[:, None] != im[None]); s, y = lab["shape"][im], lab[OWN[k]][im]; same = (s[:, None] == s[None]) & ok; bad = {"random": (s[:, None] != s[None]) & ok, "same private factor": (s[:, None] != s[None]) & (y[:, None] == y[None]) & ok}; okd = ok.double()
                    with torch.enable_grad():
                        h = enc(k, x, [lam])[0]; hh = h.detach().double().requires_grad_(); K = grams(hh, MD["h", k], ("combo",))["combo"]; pl = Q.neighbours(RF[3 - k][t], im); n1 = lambda s_: s_.double() / s_.sum(1, keepdim=True).clamp(min=1); T = {("oracle", 0., 0): n1(same), ("learned", 0., 0): pl, ("random weights", 0., 0): shuffle(pl, gen), ("own private", 0., 0): n1((y[:, None] == y[None]) & ok)}      # noqa: E731
                        for kd, w in bad.items(): T |= {(kd, q, d): corrupt(same, w, q, gen) for q in LV for d in range(DR)}      # noqa: E701
                        ref = None
                        for key, p in T.items():
                            V, W = vw(K, p, okd); gh, = torch.autograd.grad(W / (V + Q.EPS), hh, retain_graph=True); ga = torch.cat([(torch.zeros_like(q) if g is None else g).flatten() for q, g in zip(pr, torch.autograd.grad(h, pr, grad_outputs=gh.to(h.dtype), retain_graph=True, allow_unused=True))]).float()
                            if ref is None: ref = ga; first.append(ga)      # noqa: E701,E702
                            f = p.sum(1) > .5; pu = float((p * (s[:, None] == s[None])).sum(1)[f].mean()); out["B"].setdefault((k, v), []).append((t, *key, pu, float(V), float(W), float(ga.norm()), float(F.cosine_similarity(ga, ref, 0)))); P_[key[:2]] = P_.get(key[:2], 0) + ga
                O_ = P_["oracle", 0.]; out["grad"][k, v] = dict(pooled_cos={q: float(F.cosine_similarity(g, O_, 0)) for q, g in P_.items()}, pooled_norm={q: float(g.norm() / NG / (1 if q[0] in ("oracle", "learned", "random weights", "own private") else DR)) for q, g in P_.items()}, between_batches=[float(F.cosine_similarity(first[a], first[b], 0)) for a in range(len(first)) for b in range(a)])
                say(name, "encoder", k, "at", v, "pooled cosine with the oracle:", {f"{q[0]} {q[1]:g}": round(c, 2) for q, c in out["grad"][k, v]["pooled_cos"].items() if q[1] in (0., .3, 1.)})
    od = os.path.join(L.BASE, "exp83_smoke" if A.fast else "exp83"); os.makedirs(od, exist_ok=True); pickle.dump(out, open(os.path.join(od, f"{name}_s{A.seed}.pkl"), "wb")); say("saved", name)
