"""Exp91 section 4: gradients of the proposed overlap penalty on frozen TriFeature checkpoints. No optimiser, no weight is changed (EXP91_PROTOCOL.md).
python3 grad91.py --seed 42 --models P A1 54E [--fast]   -> icml_outputs/exp91/grad/<model>_s<seed>.pkl
For every preference and encoder: gradients of L_R, L_U, the share B/V of 54E and the overlap (four estimators, learned and true groups) on training batches, and of quantities measured on other, held-out images; stored as inner products per parameter group"""
import argparse, os, pickle, sys, time      # noqa: E401

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--fast", action="store_true"); A = ap.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp74_heldout_losses"))
sys.argv = ["loss74.py", "--source", "tri", "--models", f"A1@{A.seed}"]; import loss74 as L      # noqa: E402,E702
Q, O, E, dev, PF, C = L.O.S.Q, L.O, L.E, L.dev, L.PF, L.C; t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:.0f} s]", *a, flush=True); NB, NQ = (2, 2) if A.fast else (6, 6)      # noqa: E731
rows = L.XT.rows(); lab = {s: {f: torch.as_tensor(np.unique([int(q[c]) for q in rows[r]], return_inverse=True)[1], device=dev) for f, c in (("shape", "R"), ("deformation", "U1"), ("texture", "U2"))} for s, r in (("train", "train"), ("test", "heldout"))}; OWN, OTH = {1: "deformation", 2: "texture"}, {1: "texture", 2: "deformation"}
EPSV = (0., 1e-6, 1e-4, 1e-3, 1e-2, 1e-1); ad = lambda n: "r" if "A_r" in n or "B_r" in n else "u" if "A_u" in n or "B_u" in n else "base"      # noqa: E731
SEP = ("graph", "projection", "projection corrected", "projection, kernel"); CLIP = {"graph+": "graph", "projection corrected+": "projection corrected"}; LOSS = ("L_R", "L_U", "share") + tuple(f"{q} | {s}" for s in ("learned", "oracle") for q in SEP + tuple(CLIP)); QUANT = ("overlap", "shape", "own", "other", "variance", "log participation", "overlap shape-own")
one_hot = lambda y: F.one_hot(torch.unique(y, return_inverse=True)[1]).double()      # noqa: E731


def projector(y): D = one_hot(y); return D @ torch.diag(1 / D.sum(0)) @ D.T - 1 / len(y)      # noqa: E302,E702


def mats(P, im, Qp=None):
    """(M_B, M_W) of the estimators; the noise correction counts images, the two views of an image are one draw"""
    n = len(P); I = torch.eye(n, dtype=torch.double, device=dev); J = I - 1 / n; S = (P + P.T) / 2; ok = (im[:, None] != im[None]).double(); U = ok / ok.sum(1, keepdim=True)
    if Qp is None: w, V = torch.linalg.eigh(J @ S @ J); V = V[:, w > .5]; Qp = V @ V.T      # noqa: E701,E702
    q = float(Qp.trace()); N = len(torch.unique(im)); c = q / max(N - 1 - q, 1); return {"graph": (S - U, I - S), "projection": (Qp, J - Qp), "projection corrected": (Qp - c * (J - Qp), (1 + c) * (J - Qp)), "projection, kernel": (Qp, J - Qp)}, q


def overlap(K, b, w, eps=0.):
    Kb, Kw = K @ b, K @ w; t = lambda x, y: (x * y.T).sum(); d = (t(Kb, Kb).clamp(min=1e-300) * t(Kw, Kw).clamp(min=1e-300)).sqrt() / len(K) ** 2; return t(Kb, Kw) / len(K) ** 2 / (d + eps), d      # noqa: E731


def clipped(z, b, w):
    """overlap with the positive part of Sigma_B, value and gradient for centred rows z. The positive part is differentiated with divided differences, finite also for equal eigenvalues"""
    n = len(z); B, W = z.T @ b @ z / n, z.T @ w @ z / n; l_, V = torch.linalg.eigh((B + B.T) / 2); r = l_.clamp(min=0); P = (V * r) @ V.T; nb, nw, x = (P * P).sum(), (W * W).sum(), (P * W).sum(); d = (nb * nw).sqrt(); o = x / d; cb, cw = W / d - o * P / nb, P / d - o * W / nw
    D_ = l_[:, None] - l_[None]; eq = D_.abs() < 1e-14; F_ = torch.where(eq, (l_[:, None] > 0).double().expand_as(D_), (r[:, None] - r[None]) / torch.where(eq, torch.ones_like(D_), D_)); cb = V @ (F_ * (V.T @ cb @ V)) @ V.T; g = 2 / n * (b @ z @ cb + w @ z @ cw); return o, g - g.mean(0)


def quantities(h, k, i):
    """label-based values on one view per image: corrected one-way components as shares of the total variance"""
    z = h.double(); z = z - z.mean(0); n = len(z); S = z.T @ z / n; V = S.trace(); J = torch.eye(n, dtype=torch.double, device=dev) - 1 / n; o, M = {}, {}
    for f in ("shape", OWN[k], OTH[k]): y = lab["test"][f][i]; P = projector(y); q = float(P.trace()); c = q / (n - 1 - q); M[f] = (P - c * (J - P), (1 + c) * (J - P)); o[f] = (z.T @ (M[f][0] @ z)).trace() / n / V      # noqa: E701,E702
    K = z @ z.T; return dict(zip(QUANT, (overlap(K, *M["shape"])[0], o["shape"], o[OWN[k]], o[OTH[k]], V, (V ** 2 / (S * S).sum()).log(), overlap(K, M["shape"][0], M[OWN[k]][0])[0])))


def timed(f):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); b, t = torch.cuda.memory_allocated(), time.perf_counter(); r = f(); torch.cuda.synchronize(); return r, 1e3 * (time.perf_counter() - t), (torch.cuda.max_memory_allocated() - b) / 2 ** 20


for name in A.models:
    plain, enc, m = L.load(f"{name}@{A.seed}"); ps = [C] if plain else PF; BT, QT = L.cut("train", 0)[:NB], np.array_split(np.random.default_rng(91).permutation(3000)[:256 * NQ], NQ); before = {k: float(sum(p.detach().double().abs().sum() for p in m[f"enc_m{k}"].parameters())) for k in (1, 2)}
    X = [L.data.pair("train", i, 0) for i in BT]; XQ = [{k: v[:len(i)] for k, v in L.data.pair("test", i, 0).items()} for i in QT]; IM = [torch.as_tensor(np.asarray(i), device=dev).repeat(2) for i in BT]; out = dict(prefs=ps, losses=LOSS, quantities=QUANT, nb=NB, nq=NQ, gram={}, value={}, eps={}, hcos={}, hnorm={}, float32={}, cost={}, q={}, groups={})
    with torch.no_grad():
        R = [{k: m[f"proj_r{k}"](enc(k, x[k], [C])[0]) for k in (1, 2)} for x in X]; s = {1: E.calibrate([r[2] for r in R]), 2: E.calibrate([r[1] for r in R])}; med = {k: Q.median_sqdist(torch.cat([enc(k, x[k], [C])[0] for x in X[:4]])) for k in (1, 2)}
        PL = [{k: Q.neighbours(r[3 - k], im) for k in (1, 2)} for r, im in zip(R, IM)]; W_ = [{k: E.kernel(r[3 - k], s[k]) for k in (1, 2)} for r in R]; MT = []
        for t, im in enumerate(IM):
            y = lab["train"]["shape"][im]; same = ((y[:, None] == y[None]) & (im[:, None] != im[None])).double(); po = same / same.sum(1, keepdim=True).clamp(min=1); MT.append({k: dict(learned=mats(PL[t][k], im), oracle=mats(po, im, projector(y))) for k in (1, 2)})
        out["q"] = {k: [v[k]["learned"][1] for v in MT] for k in (1, 2)}
    for k in (1, 2):
        nm = [(n, p) for n, p in m[f"enc_m{k}"].named_parameters() if p.requires_grad]; pr = [p for _, p in nm]; gp = {g: [j for j, (n, _) in enumerate(nm) if ad(n) == g] for g in ("base", "r", "u")}; gp = {g: v for g, v in gp.items() if v}; out["groups"][k] = {g: sum(pr[j].numel() for j in v) for g, v in gp.items()}; size = [p.numel() for p in pr]; off = np.cumsum([0] + size)
        for ip, lam in enumerate(ps):
            Gs, vals = [], {}

            def push(h, g): Gs.append(torch.cat([(torch.zeros_like(q) if z is None else z).flatten() for q, z in zip(pr, torch.autograd.grad(h, pr, grad_outputs=g.to(h.dtype), retain_graph=True, allow_unused=True))]).float())      # noqa: E306
            for t, x in enumerate(X):
                with torch.no_grad(): other = enc(3 - k, x[3 - k], [lam])[0]      # noqa: E701
                h = enc(k, x[k], [lam])[0]; hh = h.detach().double().requires_grad_(); n = len(h) // 2; im = IM[t]; hf = hh.float(); z = {k: m[f"proj_r{k}"](hf)[:n], 3 - k: m[f"proj_r{3 - k}"](other)[:n].detach()}; hz = hh - hh.mean(0); K1 = hz @ hz.T; Kc = Q.gram(hh, med[k], "combo"); ls = {"L_R": O.l_r(z[1][None], z[2][None])[0], "L_U": O.l_u(m[f"proj_u{k}"](hf)[None], W_[t][k])[0]}; V, W, B = Q.decompose(Kc, PL[t][k], im); ls["share"] = B / (V + Q.EPS)
                for sr in ("learned", "oracle"):
                    for q in SEP: ls[f"{q} | {sr}"] = overlap(Kc if "kernel" in q else K1, *MT[t][k][sr][0][q])[0]      # noqa: E701
                g = {q: torch.autograd.grad(v, hh, retain_graph=True)[0] for q, v in ls.items()}
                with torch.no_grad():
                    for sr in ("learned", "oracle"):
                        for q, q0 in CLIP.items(): ls[f"{q} | {sr}"], g[f"{q} | {sr}"] = clipped(hz, *MT[t][k][sr][0][q0])      # noqa: E701
                    if t == 0 and ip == len(ps) - 1: e = torch.randn(hz.shape, dtype=hz.dtype, device=dev, generator=torch.Generator(dev).manual_seed(0)); c_ = lambda a: (lambda y: y - y.mean(0))(hz + a * e); b_, w_ = MT[t][k]["learned"][0]["graph"]; nu = (clipped(c_(1e-6), b_, w_)[0] - clipped(c_(-1e-6), b_, w_)[0]) / 2e-6; an = (g["graph+ | learned"] * e).sum(); say("gradient of graph+: numerical", float(nu), "formula", float(an)); assert abs(nu - an) < 1e-3 * abs(nu) + 1e-9      # noqa: E701,E731
                [push(h, g[q]) for q in LOSS]; vals[t] = [float(ls[q]) for q in LOSS]; fl = torch.stack([g[q].flatten() for q in LOSS]); out["hnorm"][k, ip, t] = fl.norm(dim=1).cpu().numpy(); out["hcos"][k, ip, t] = (F.normalize(fl, dim=1) @ F.normalize(fl, dim=1).T).cpu().numpy()
                if t == 0:
                    b_, w_ = MT[t][k]["learned"][0]["projection"]; r = []
                    for e in EPSV: v, d = overlap(K1, b_, w_, e); r.append((e, float(v), float(d), float(torch.autograd.grad(v, hh, retain_graph=True)[0].norm())))      # noqa: E701,E702
                    out["eps"][k, ip] = r; h3 = h.detach().clone().requires_grad_(); K3 = h3 @ h3.T; b3, w3 = b_.float(), w_.float(); kb, kw = K3 @ b3, K3 @ w3; v3 = (kb * kw.T).sum() / ((kb * kb.T).sum() * (kw * kw.T).sum()).sqrt(); g3 = torch.autograd.grad(v3, h3)[0].double(); out["float32"][k, ip] = float((g3 - g["projection | learned"]).norm() / g["projection | learned"].norm())
                if t == 1 and ip in (0, len(ps) - 1):      # cost of one evaluation with its gradient at the encoder output
                    def sep(kind):
                        a = h.detach().double().requires_grad_(); S_, q_ = mats(Q.neighbours(R[t][3 - k], im), im); K_ = Q.gram(a, med[k], "combo") if kind == "projection, kernel" else a @ a.T; torch.autograd.grad(overlap(K_, *S_[kind])[0], a)
                    def var(): a = h.detach().double().requires_grad_(); V, W, B = Q.decompose(Q.gram(a, med[k], "combo"), Q.neighbours(R[t][3 - k], im), im); torch.autograd.grad(B / (V + Q.EPS), a)      # noqa: E306,E702
                    def acq(): a = enc(k, x[k], [lam])[0]; torch.autograd.grad(O.l_u(m[f"proj_u{k}"](a)[None], W_[t][k])[0], pr, allow_unused=True)      # noqa: E306,E702
                    for c, f in (("graph", lambda: sep("graph")), ("projection", lambda: sep("projection")), ("projection, kernel", lambda: sep("projection, kernel")), ("variance penalty", var), ("one unique loss through the encoder", acq)): f(); out["cost"][k, ip, c] = timed(f)[1:]      # noqa: E701
                del h
            qv = []
            for i, x in zip(QT, XQ):
                h = enc(k, x[k], [lam])[0]; hh = h.detach().double().requires_grad_(); qs = quantities(hh, k, torch.as_tensor(i, device=dev)); [push(h, torch.autograd.grad(qs[q], hh, retain_graph=True)[0]) for q in QUANT]; qv.append([float(qs[q]) for q in QUANT]); del h
            G = torch.stack(Gs); out["gram"][k, ip] = {g: sum((G[:, off[j]:off[j + 1]].double() @ G[:, off[j]:off[j + 1]].double().T) for j in v).cpu().numpy() for g, v in gp.items()}; out["value"][k, ip] = (np.array([vals[t] for t in range(NB)]), np.array(qv)); del G, Gs
        g = out["gram"][k, len(ps) - 1]["base"]; N = len(LOSS); d = np.sqrt(np.diag(g)); c = g / d[:, None] / d[None]; say(name, "encoder", k, out["groups"][k], "centroid, base: cosine learned-oracle per batch", {q: np.round([c[t * N + LOSS.index(f"{q} | learned"), t * N + LOSS.index(f"{q} | oracle")] for t in range(NB)], 2).tolist() for q in SEP})
    after = {k: float(sum(p.detach().double().abs().sum() for p in m[f"enc_m{k}"].parameters())) for k in (1, 2)}; assert before == after, "weights changed"; out["peak GB"] = torch.cuda.max_memory_allocated() / 2 ** 30
    od = os.path.join(L.BASE, "exp91_smoke" if A.fast else "exp91", "grad"); os.makedirs(od, exist_ok=True); pickle.dump(out, open(os.path.join(od, f"{name}_s{A.seed}.pkl"), "wb")); say("saved", name, "| cost (ms, MB)", {c[2]: np.round(v, 1).tolist() for c, v in out["cost"].items() if c[0] == 1})
