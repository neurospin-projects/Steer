"""Exp80 (EXP80_PROTOCOL.md): scale, concentration and direction of the encoder outputs of A1 and 54E. Existing checkpoints, no training of any network; only linear probes are fitted.
    python3 scale80.py --source tri|mm|av --seed 42 [--fast]        -> icml_outputs/exp80/<source>_s<seed>.pkl"""
import argparse, os, pickle, sys, time      # noqa: E401

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser(); ap.add_argument("--source", choices=["tri", "mm", "av"], required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--fast", action="store_true", help="TEST ONLY"); A = ap.parse_args(); t0 = time.time()
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp74_heldout_losses")); MODELS = ("A1", "54E")
sys.argv = ["loss74.py", "--source", A.source, "--models", *[f"{m}@{A.seed}" for m in MODELS]]; import loss74 as L      # noqa: E402,E702      the losses of Exp74 (computed here if missing), its data, loaders and objectives
O, Q, PF, CEN, dev = L.O, L.O.Q, L.PF, L.CEN, "cuda"; P = len(PF); SC = (1., .5, .1, .01); NB = 4 if A.fast else 24; CS = (1e-4, 1e-3, 1e-2, .1, 1., 10., 1e2, 1e3, 1e5, 1e7); CS = CS[2::3] if A.fast else CS; IT = 200 if A.fast else 1500; say = lambda *a: print(f"[{time.time() - t0:.0f} s]", *a, flush=True)      # noqa: E731,E702
nz = lambda x: F.normalize(x, dim=-1)      # noqa: E731


def raw(enc, k, x, ps):
    """g, the encoder output before its final normalisation: the input of the last F.normalize"""
    st, f = [], F.normalize
    def spy(q, *a, **b): st.append(q); return f(q, *a, **b)      # noqa: E306,E702
    F.normalize = spy
    try: h = enc(k, x, ps)      # noqa: E701
    finally: F.normalize = f      # noqa: E701
    g = torch.stack(st) if A.source == "tri" else st[-1]; assert len(st) == (P if A.source == "tri" else 1) and g.shape == h.shape and torch.allclose(f(g, dim=-1), h, atol=1e-6); return g


# ------------------------------------------------------------------ clean samples and labels
def clean():
    if A.source == "tri":
        R = L.XT.rows(); R = {"train": R["train"], "valid": R["val"], "test": R["heldout"], "test200": R["test"]}; V = {c: np.unique([int(q[c]) for q in R["train"]]) for c in ("R", "U1", "U2")}; assert all({int(q[c]) for q in r} <= set(V[c].tolist()) for r in R.values() for c in V), V; I = {(s, k): torch.cat(list(torch.utils.data.DataLoader(L.XT.W.Imgs(L.XT.W.DATA, r, f"M{k}_path"), batch_size=250, num_workers=10))).half() for s, r in R.items() for k in (1, 2)}
        return {s: len(r) for s, r in R.items()}, (lambda s, k, i: I[s, k][torch.as_tensor(i)].float().to(dev)), {s: {f: torch.as_tensor(np.searchsorted(V[c], [int(q[c]) for q in r]), device=dev) for f, c in (("shape", "R"), ("deformation", "U1"), ("texture", "U2"))} for s, r in R.items()}
    if A.source == "mm":
        import data67 as M; d = M.MMIMDB(dev, M.SPLITS, train=False); return {s: len(d.len[s]) for s in M.SPLITS}, d.clean, {s: {"genres": torch.as_tensor(np.asarray(d.Y[s]), device=dev).double()} for s in M.SPLITS}      # noqa: E702
    d = L.data; return {s: len(d.label[s]) for s in ("train", "valid", "test")}, d.clean, {s: {"digit": torch.as_tensor(d.label[s], device=dev)} for s in ("train", "valid", "test")}


N, clean_x, Y = clean(); say(A.source, N, "labels", list(Y["train"]))


@torch.no_grad()
def feats(enc, splits, cap=None):
    """{(split, k): g (preferences, rows, width)}"""
    r = {}
    for s in splits:
        n = min(N[s], cap or N[s])
        for k in (1, 2): r[s, k] = torch.cat([raw(enc, k, clean_x(s, k, np.arange(i, min(n, i + 256))), PF) for i in range(0, n, 256)], 1)      # noqa: E701
    return r


# ------------------------------------------------------------------ geometry
def eigh(S):
    """cuSOLVER sometimes fails on a nearly singular matrix: the same decomposition on the CPU"""
    try: return torch.linalg.eigh(S)      # noqa: E701
    except RuntimeError: e, U = torch.linalg.eigh(S.cpu()); return e.to(S.device), U.to(S.device)      # noqa: E701,E702


def cov(x): x = x.double(); x = x - x.mean(-2, keepdim=True); return x.transpose(-1, -2) @ x / x.shape[-2]      # noqa: E702
def spread(a, b, w): q = torch.log(a / b); m = (w * q).sum() / w.sum(); return float(((w * (q - m) ** 2).sum() / w.sum()).sqrt()), float(m)      # noqa: E302,E702
def erank(e): s = e.clamp(min=0).sqrt(); s = s / s.sum(); return float(torch.exp(-(s * torch.log(s + 1e-30)).sum()))      # noqa: E302,E702


def explained(x, y):
    """share of the total variance explained by a label (adjusted), and that variance"""
    x = x.double(); x = x - x.mean(0); D = F.one_hot(y).double()[:, 1:] if y.dim() == 1 else y; D = D - D.mean(0); n, p = D.shape; b = torch.linalg.lstsq(D, x).solution; tot = (x * x).sum(); r = 1 - ((x - D @ b) ** 2).sum() / tot; r = float(1 - (1 - r) * (n - 1) / (n - p - 1)); return r, r * float(tot) / n


def geometry(G):
    o = {}
    for k in (1, 2):
        g, gt = G["test", k], G["train", k]; h, ht = nz(g), nz(gt); nr = g.double().norm(dim=-1); Sg, Sh, St = cov(g), cov(h), cov(ht); eg, eh = (torch.stack([eigh(z)[0] for z in q]).flip(-1).clamp(min=0) for q in (Sg, Sh)); half = cov(h[:, ::2]), cov(h[:, 1::2])
        _, U = eigh(St[CEN]); d = lambda S: torch.einsum("id,ij,jd->d", U, S, U).clamp(min=1e-30); c = d(Sh[CEN]); w = c / c.sum(); w = torch.where(w > 1e-5, w, torch.zeros_like(w)); hf = [torch.stack([d(S) for S in q]) for q in half]      # noqa: E731
        o[k] = dict(norm_mean=nr.mean(1).tolist(), offset_norm=g.double().mean(1).norm(dim=-1).tolist(), norm_sd=nr.std(1).tolist(), var_g=eg.sum(1).tolist(), var_g_relative=(eg.sum(1) / (nr ** 2).mean(1)).tolist(), var_h=eh.sum(1).tolist(), erank_h=[erank(e) for e in eh], erank_g=[erank(e) for e in eg], spectrum_h=(eh / eh.sum(1, keepdim=True)).cpu().numpy(), spectrum_g=(eg / eg.sum(1, keepdim=True)).cpu().numpy(),
                    direction_spread=[spread(d(S), c, w) for S in Sh], direction_noise=[spread(hf[0][p], hf[1][p], w)[0] for p in range(P)], direction_log_ratio=torch.stack([torch.log(d(S) / c) for S in Sh]).cpu().numpy(), direction_weight=w.cpu().numpy(),
                    explained={t: [explained(h[p], y) for p in range(P)] for t, y in Y["test"].items()})
        if A.source == "mm": o[k]["explained_genre"] = [[explained(h[p], Y["test"]["genres"][:, [j]]) for j in range(Y["test"]["genres"].shape[1])] for p in range(P)]      # noqa: E701
    return o


def cka(Gs):
    """linear CKA on centred test outputs, all preferences of both models"""
    o = {}
    for k in (1, 2):
        X = [nz(G["test", k][p]).double() for G in Gs for p in range(P)]; X = [x - x.mean(0) for x in X]; X = [x / (x.T @ x).norm().sqrt() for x in X]; o[k] = np.array([[float((a.T @ b).norm() ** 2) for b in X] for a in X])
    return o


# ------------------------------------------------------------------ probes: exact convex optimum (quadratic upper bound, accelerated)
def fit(X, y, cs=CS):
    """minimum of mean loss + |w|^2 / (2 C n), bias free; softmax if y is an index, one sigmoid per column otherwise -> (C, d + 1, outputs)"""
    X = X.double(); n, d = X.shape; mu = X.mean(0); X1 = torch.cat([X - mu, torch.ones(n, 1, dtype=X.dtype, device=dev)], 1); soft = y.dim() == 1; T = F.one_hot(y, int(y.max()) + 1).double() if soft else y; f = (lambda z: z.softmax(-1)) if soft else torch.sigmoid; e, U = eigh(X1.T @ X1 / n * (.5 if soft else .25)); r = 1 / (torch.tensor(cs, dtype=X.dtype, device=dev) * n)[:, None, None]; reg = torch.ones(d + 1, 1, dtype=X.dtype, device=dev); reg[-1] = 0; den = e.clamp(min=0)[None, :, None] + r; w = v = torch.zeros(len(cs), d + 1, T.shape[1], dtype=X.dtype, device=dev); t = torch.ones_like(r)
    for it in range(IT):
        g = X1.T @ (f(X1 @ v) - T) / n + r * reg * v; st = U @ ((U.T @ g) / den); new = v - st; up = ((v - new) * (new - w)).sum((1, 2), keepdim=True) > 0; s = (1 + torch.sqrt(1 + 4 * t * t)) / 2; v = new + torch.where(up, 0., (t - 1) / s) * (new - w); w = new; t = torch.where(up, 1., s)
        if it % 25 == 24 and float((st * g).sum((1, 2)).max()) < 1e-9: break      # noqa: E701
    w = w.clone(); w[:, -1] -= torch.einsum("d,cdq->cq", mu, w[:, :-1]); return w


def ap(z, y):
    """average precision per column"""
    i = z.argsort(0, descending=True); t = y.gather(0, i); c = t.cumsum(0) / torch.arange(1, len(t) + 1, device=dev, dtype=t.dtype)[:, None]; return (c * t).sum(0) / t.sum(0)


def score(w, X, y):
    z = X.double() @ w[:, :-1] + w[:, -1:]; return (z.argmax(-1) == y).double().mean(1, keepdim=True).cpu().numpy() * 100 if y.dim() == 1 else torch.stack([ap(q, y) for q in z]).cpu().numpy() * 100


def pick(w, V, y): s = score(w, V, y); return s.mean(1).argmax(), s      # noqa: E702


PRE = {"none (g)": lambda g, r: g, "one global scale (g)": lambda g, r: g / r.norm(dim=-1).mean(), "standardised (g)": lambda g, r: (g - r.mean(0)) / (r.std(0) + 1e-12), "L2 (h)": lambda g, r: nz(g), "centred, one global scale (h)": lambda g, r: (nz(g) - nz(r).mean(0)) / nz(r).var(0).sum().sqrt(), "standardised (h)": lambda g, r: (nz(g) - nz(r).mean(0)) / (nz(r).std(0) + 1e-12)}


def probes(G):
    o = {}; te = [s for s in N if s.startswith("test")]
    for nm, f in PRE.items():
        for p in range(P) if not A.fast else (0, CEN):
            X = {s: torch.cat([f(G[s, k][p].double(), G["train", k][p].double()) for k in (1, 2)], 1) for s in N}
            for t in Y["train"]:
                w = fit(X["train"], Y["train"][t]); c, v = pick(w, X["valid"], Y["valid"][t]); o[nm, p, t] = dict(C=CS[c], valid=v[c], fixed_C1=score(w[CS.index(1.) if 1. in CS else 0][None], X["test"], Y["test"][t])[0], **{s: score(w[c][None], X[s], Y[s][t])[0] for s in te})
        say("  probes", nm, {t: round(float(o[nm, CEN, t]["test"].mean()), 1) for t in Y["train"]}, "C", {t: o[nm, CEN, t]["C"] for t in Y["train"]})
    return o


# ------------------------------------------------------------------ concentration
def conc(h, mu, s): return nz(mu + s * (h - mu))      # noqa: E302
def total(h): return float(h.double().var(0, unbiased=False).sum())      # noqa: E302


def match(h, mu, target):
    """s such that the total variance of conc(h, mu, s) is the target"""
    lo, hi = -14., 9.
    for _ in range(50):
        m = (lo + hi) / 2; lo, hi = (m, hi) if total(conc(h, mu, np.exp(m))) < target else (lo, m)
    return float(np.exp((lo + hi) / 2))


def undo(tr, tr2):
    """affine map, constant for all samples, that gives tr2 back the training mean and total variance of tr"""
    m, m2, c = tr.mean(-2, keepdim=True), tr2.mean(-2, keepdim=True), (tr.var(-2).sum(-1) / tr2.var(-2).sum(-1)).sqrt()[..., None, None]; return lambda h: (m + c * (h - m2)).to(h.dtype)


@torch.no_grad()
def tests(enc, m, G, other):
    """losses and penalty of every version of the encoder outputs, on the same batches"""
    tr = {k: nz(G["train", k]) for k in (1, 2)}; sub = np.random.default_rng(0).choice(tr[1].shape[1], min(3000, tr[1].shape[1]), replace=False); tr = {k: v[:, sub].double() for k, v in tr.items()}; mu = {k: v.mean(1, keepdim=True) for k, v in tr.items()}; med = {k: Q.median_sqdist(tr[k][CEN]) for k in tr}
    V = {("s", 1.): {k: (lambda h, g, k=k: h) for k in tr}}
    for s in SC[1:]:
        V["a magnitude", s] = {k: (lambda h, g, s=s: nz(s * g)) for k in tr}; V["b no renormalisation", s] = {k: (lambda h, g, s=s: s * h) for k in tr}; V["c concentration", s] = {k: (lambda h, g, k=k, s=s: conc(h, mu[k].to(h.dtype), s)) for k in tr}
    if other: S = {k: torch.tensor([match(tr[k][p], mu[k][p], other[k][p]) for p in range(P)], device=dev)[:, None, None] for k in tr}; V["matched variance", 0.] = {k: (lambda h, g, k=k: conc(h.double(), mu[k], S[k]).to(h.dtype)) for k in tr}      # noqa: E701,E702
    T = {v: {k: f[k](tr[k], tr[k]) for k in tr} for v, f in V.items()}; MD = {v: {k: Q.median_sqdist(T[v][k][CEN]) for k in tr} for v in V}; U = {v: {k: undo(tr[k], T[v][k]) for k in tr} for v in V}; hd = lambda q, h: m[f"proj_{q}"](h.flatten(0, 1)).view(*h.shape[:2], -1)      # noqa: E731
    std = {k: tr[k].std(1, keepdim=True) for k in tr}; out = {}
    for sp in ("test", "train"):
        B = L.cut(sp, 0)[:NB]; X = [L.data.pair(sp, i, L.D.seed_of(74, 0, t)) for t, i in enumerate(L.cut(sp, 0)[:8])]; Rs = [L.losses(enc, m, x, [L.C], None, True) for x in X]; cal = (L.E.calibrate([r[2] for r in Rs]), L.E.calibrate([r[1] for r in Rs])); acc = {}
        for t, i in enumerate(B):
            x = L.data.pair(sp, i, L.D.seed_of(74, 0, t)); n = len(x[1]) // 2; g = {k: raw(enc, k, x[k], PF) for k in (1, 2)}; h = {k: nz(v) for k, v in g.items()}; R = {k: m[f"proj_r{k}"](h[k][CEN]) for k in (1, 2)}; im = torch.arange(n, device=dev).repeat(2); nb = {k: L.O.S.Q.neighbours(R[3 - k], im) for k in (1, 2)}; w = {k: L.E.kernel(R[3 - k], cal[k - 1]) for k in (1, 2)}
            for v, f in V.items():
                q = {k: f[k](h[k], g[k]) for k in (1, 2)}; o = acc.setdefault(v, {})
                for nm, z in (("loss", q), ("loss, head undoes it", {k: U[v][k](q[k]) for k in q})): o.setdefault(nm, []).append(torch.stack([O.l_r(hd("r1", z[1])[:, :n], hd("r2", z[2])[:, :n]), O.l_u(hd("u1", z[1]), w[1]), O.l_u(hd("u2", z[2]), w[2])], 1).cpu())      # noqa: E701
                for nm, md in (("kept", med), ("recomputed", MD[v])):
                    r = []
                    for k in (1, 2):
                        vv, ww, bb = O.shares(q[k], k, dict(med={f"h{k}": md[k]}, im=im, nb=nb)); r.append(torch.stack([torch.stack([(l_[0] * ww[p] + l_[k] * bb[p]) / (vv[p] + Q.EPS) for p, l_ in enumerate(PF)]), ww / vv, vv], 1).cpu())
                    o.setdefault(f"penalty, bandwidth {nm}", []).append(torch.stack(r, 1))      # preferences, encoder, (P, W / V, V)
            for nm, f in (("centred", lambda h, k: nz(h - mu[k])), ("standardised", lambda h, k: nz((h - mu[k]) / (std[k] + 1e-12)))):
                r = []
                for k in (1, 2):
                    z = f(h[k].double(), k); c = (z @ z.transpose(1, 2)).masked_fill(torch.eye(2 * n, dtype=torch.bool, device=dev), -9); r.append(torch.stack([O.l_u(z, w[k].double()), O.l_u(z, None), (c.argmax(-1) == (torch.arange(2 * n, device=dev) + n) % (2 * n)).double().mean(1) * 100], 1).cpu())
                acc.setdefault(("encoder without head", 0.), {}).setdefault(nm, []).append(torch.stack(r, 1))      # preferences, encoder, (conditional, ordinary, top-1 %)
        out[sp] = {v: {nm: torch.stack(z).double().mean(0).numpy() for nm, z in o.items()} for v, o in acc.items()}
    if other: out["matched_s"] = {k: v.flatten().tolist() for k, v in S.items()}      # noqa: E701
    return out


def downstream(G):
    """probe trained at s = 1 and applied to the changed outputs; the same with the statistics of the changed training outputs; probes trained again"""
    o = {}; t = list(Y["train"])[0]
    for t in Y["train"]:
        for p, pn in ((CEN, "C"), (4, "U1")):
            h = {(s, k): nz(G[s, k][p].double()) for s in N for k in (1, 2)}; mu = {k: h["train", k].mean(0) for k in (1, 2)}; st = lambda q, r: {s: torch.cat([(q[s, k] - r["train", k].mean(0)) / (r["train", k].std(0) + 1e-12) for k in (1, 2)], 1) for s in N}; X = st(h, h); w = fit(X["train"], Y["train"][t]); c = pick(w, X["valid"], Y["valid"][t])[0]; w = w[c][None]      # noqa: E731
            for v, f in (("b no renormalisation", lambda q, k, s: s * q), ("c concentration", lambda q, k, s: conc(q, mu[k], s))):
                for s in SC:
                    q = {(a, k): f(z, k, s) for (a, k), z in h.items()}; r = dict(same_probe=score(w, st(q, h)["test"], Y["test"][t])[0].mean(), same_weights_new_statistics=score(w, st(q, q)["test"], Y["test"][t])[0].mean())
                    for nm, Z in (("new_probe_standardised", st(q, q)), ("new_probe_not_standardised", {a: torch.cat([q[a, 1], q[a, 2]], 1) for a in N})): u = fit(Z["train"], Y["train"][t]); j = pick(u, Z["valid"], Y["valid"][t])[0]; r[nm] = score(u[j][None], Z["test"], Y["test"][t])[0].mean()      # noqa: E701,E702
                    o[t, pn, v, s] = {a: float(b) for a, b in r.items()}
    return o


# ------------------------------------------------------------------
res = dict(source=A.source, seed=A.seed, prefs=PF, C_grid=CS); G, ENC = {}, {}
for m in MODELS: _, enc, mod = L.load(f"{m}@{A.seed}"); ENC[m] = (enc, mod); G[m] = feats(enc, N); say(m, "features")      # noqa: E701,E702
VT = {m: {k: [total(nz(G[m]["train", k][p])) for p in range(P)] for k in (1, 2)} for m in MODELS}
for m in MODELS:
    old = np.load(os.path.join(L.OD, f"{m}@{A.seed}.npz")); r = res[m] = dict(geometry=geometry(G[m]), exp74={s: old[s].mean((0, 1))[..., 0] for s in ("test", "train")}, var_train=VT[m]); say(m, "geometry", {k: [round(v, 4) for v in (r["geometry"][k]["var_h"][CEN], r["geometry"][k]["var_h"][4], r["geometry"][k]["norm_mean"][CEN], r["geometry"][k]["norm_mean"][4])] for k in (1, 2)})
    r["tests"] = tests(*ENC[m], G[m], VT[MODELS[1 - MODELS.index(m)]]); e = np.abs(r["tests"]["test"]["s", 1.]["loss"] - old["test"][0][:NB].mean(0)[..., 0]).max(); say(m, "losses; largest difference with Exp74 on the same batches", f"{e:.1e}"); assert e < 5e-3, e
    r["probes"] = probes(G[m]); r["downstream"] = downstream(G[m]); say(m, "downstream under scaling")
res["cka"] = cka([G[m] for m in MODELS]); G.clear(); torch.cuda.empty_cache()
if A.source == "av":
    res["snapshots"] = {}
    for m in MODELS:
        for ep in (10, 30, 50, 70, 100):
            _, enc, mod = L.load(f"{m}@{A.seed}/snapshots/ep{ep:03d}"); g = feats(enc, ("train", "test"), 6000); q = tests(enc, mod, g, None); res["snapshots"][m, ep] = dict(var_h={k: [total(nz(g["test", k][p])) for p in range(P)] for k in (1, 2)}, norm={k: g["test", k].norm(dim=-1).mean(1).tolist() for k in (1, 2)}, **{s: {"loss": q[s]["s", 1.]["loss"], "penalty": q[s]["s", 1.]["penalty, bandwidth recomputed"], "head": q[s]["encoder without head", 0.]} for s in ("test", "train")}); say("snapshot", m, ep, [round(res["snapshots"][m, ep]["var_h"][1][p], 3) for p in (CEN, 4)], q["test"]["s", 1.]["loss"][[CEN, 4], 1].round(3))
od = os.path.join(L.BASE, "exp80" + ("_smoke" if A.fast else "")); os.makedirs(od, exist_ok=True); f = os.path.join(od, f"{A.source}_s{A.seed}.pkl"); pickle.dump(res, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f); say("DONE", A.source, A.seed, f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
