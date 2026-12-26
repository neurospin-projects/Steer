"""Exp84: label-free reliability of the cross-modal neighbourhoods of frozen checkpoints.   python3 nb84.py --source tri|mm|av|own:mosei_multitask|F:..|C:.. --seed 42 [--fast]   -> icml_outputs/exp84/<source>_s<seed>.pkl"""
import argparse, os, pickle, sys, time      # noqa: E401

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser(); ap.add_argument("--source", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--fast", action="store_true"); A = ap.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp74_heldout_losses"))
sys.argv = ["loss74.py", "--source", A.source, "--models", f"A1@{A.seed}"]; import loss74 as L      # noqa: E402,E702
Q, O, dev, PF, C, CEN = L.O.S.Q, L.O, L.dev, L.PF, L.C, 15; t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:.0f} s]", *a, flush=True); NB, NG = (3, 2) if A.fast else (24, 6); ov = lambda a, b: float(torch.minimum(a, b).sum(1).mean())      # noqa: E731
LEN = None if L.fam == "tri" else getattr(L.data, "len", None); LEN = None if LEN is None or "test" not in LEN else np.asarray(LEN["test"]).astype(float).reshape(len(LEN["test"]), -1)[:, -1]
if L.fam == "mm" and LEN is not None: LEN = LEN[np.sort(np.random.default_rng(74).choice(len(LEN), min(L.a.limit, len(LEN)), replace=False))]      # noqa: E701      the subsample of loss74
erank = lambda e: float(torch.exp(-(lambda s: (s * torch.log(s + 1e-30)).sum())(e.clamp(min=0).sqrt() / e.clamp(min=0).sqrt().sum())))      # noqa: E731


def shuffle(p, gen): n = len(p) // 2; q = torch.randperm(n, generator=gen, device=dev); q = torch.cat([q, q + n]); return p[q][:, q]      # noqa: E302,E702


def med_(z): D = torch.cdist(z.double(), z.double()) ** 2; i = torch.triu_indices(len(z), len(z), 1, device=dev); return float(D[i[0], i[1]].median())      # noqa: E302,E702


YL = torch.as_tensor(np.array([int(q["R"]) for q in L.XT.rows()["heldout"]]) if L.fam == "tri" else np.asarray(L.data.label["test"]).astype(int), device=dev) if L.fam in ("tri", "av") else None
for name in ("54E", "A1", "P"):
    plain, enc, m = L.load(f"{name}@{A.seed}"); ps = [C] if plain else PF; ce = 0 if plain else CEN; gen = torch.Generator(dev).manual_seed(84); BT = L.cut("test", 0)[:NB]; o = {}; ad = lambda k, v: o.setdefault(k, []).append(v)      # noqa: E731
    sets = {"ordinary": BT}
    if LEN is not None: u = np.asarray(L.data.usable["test"]); u = u[np.argsort(LEN[u], kind="stable")]; b = [u[j:j + len(BT[0])] for j in range(0, len(u) - len(BT[0]) + 1, len(BT[0]))]; sets["same length"] = [b[j] for j in np.linspace(0, len(b) - 1, min(NB, len(b))).astype(int)]      # noqa: E701,E702
    with torch.no_grad():
        tr = [L.data.pair("train", i, L.D.seed_of(74, 0, t)) for t, i in enumerate(L.cut("train", 0)[:12])]; Zt = {k: torch.cat([enc(k, x[k], [C])[0][:len(x[k]) // 2] for x in tr]) for k in (1, 2)}; med = {f"h{k}": med_(Zt[k]) for k in Zt}; keepR = {1: [], 2: []}; HH = {1: [], 2: []}
        for sn, B in sets.items():
            for t, i in enumerate(B):
                x = L.data.pair("test", i, L.D.seed_of(74, 0, t)); n = len(i); im = torch.arange(n, device=dev).repeat(2); h = {k: enc(k, x[k], ps) for k in (1, 2)}; R = {k: m[f"proj_r{k}"](h[k][ce]) for k in (1, 2)}; nb = {k: Q.neighbours(R[3 - k], im) for k in (1, 2)}; ctx = dict(im=im, med=med, nb=nb); S = R[1][:n] @ R[2][:n].T; d = S.diagonal()
                ad((sn, "retrieval top-1"), [100 * float((S.argmax(a) == torch.arange(n, device=dev)).double().mean()) for a in (0, 1)]); ad((sn, "retrieval mean reciprocal rank"), [float((1 / (1 + (S > (d[:, None] if a == 1 else d[None])).sum(a))).double().mean()) for a in (0, 1)])
                sh = [{k: shuffle(nb[k], gen) for k in nb} for _ in range(5)]
                if YL is not None:      # neighbours with the same label, and label purity of the learned ones
                    yy = YL[torch.as_tensor(np.asarray(i), device=dev)].repeat(2); sm = ((yy[:, None] == yy[None]) & (im[:, None] != im[None])).double(); lbn = sm / sm.sum(1, keepdim=True).clamp(min=1)
                    for k in (1, 2): ad((sn, "W label", k), O.shares(h[k], k, dict(ctx, nb={1: lbn, 2: lbn}))[1].cpu().numpy()); ad((sn, "purity", k), float((nb[k] * sm).sum(1).mean())); ad((sn, "purity random", k), float(np.mean([float((s_[k] * sm).sum(1).mean()) for s_ in sh])))      # noqa: E701,E702
                for k in (1, 2):
                    V, W, _ = O.shares(h[k], k, ctx); ad((sn, "V", k), V.cpu().numpy()); ad((sn, "W", k), W.cpu().numpy()); ad((sn, "W random", k), np.mean([O.shares(h[k], k, dict(ctx, nb=s))[1].cpu().numpy() for s in sh], 0))
                    if LEN is not None: ll = torch.log(torch.as_tensor(LEN[np.asarray(i)], device=dev) + 1).repeat(2)[:, None]; dl = (ll - ll.T).abs(); ad((sn, "length difference, neighbours over random", k), float((nb[k] * dl).sum(1).mean() / (dl.mean() + 1e-12)))      # noqa: E701,E702
                    if sn == "ordinary": keepR[k].append(R[k].half().cpu().numpy()); HH[k].append(h[k][:, :n])      # noqa: E701,E702
                qn = Q.quality(nb, n); ad((sn, "overlap two views"), [qn["overlap_two_views/M1"], qn["overlap_two_views/M2"]]); ad((sn, "overlap two views, random"), [qn["overlap_two_views_chance/M1"], qn["overlap_two_views_chance/M2"]]); ad((sn, "overlap modalities"), qn["overlap_modalities"]); ad((sn, "overlap modalities, random"), qn["overlap_modalities_chance"])
        o = {k: np.array(v) for k, v in o.items()}; ge = {}
        for k in (1, 2):
            Z = torch.cat(HH[k], 1).double(); Z = Z - Z.mean(1, keepdim=True); cv = Z.transpose(1, 2) @ Z / Z.shape[1]; ge[k] = dict(var_h=cv.diagonal(dim1=1, dim2=2).sum(1).tolist(), erank=[erank(torch.linalg.eigvalsh(c.cpu())) for c in cv])
    # gradient of W / V on the encoder: two batches, and learned against random neighbours
    gr = {}
    for k in (1, 2):
        pr = [q for q in m[f"enc_m{k}"].parameters() if q.requires_grad]
        for v, lam in (("C", C),) if plain else (("R", (1., 0., 0.)), ("U", tuple(float(j == k) for j in range(3)))):
            g = {"learned": [], "random": []}
            for t, i in enumerate(BT[:NG]):
                x = L.data.pair("test", i, L.D.seed_of(74, 0, t)); im = torch.arange(len(i), device=dev).repeat(2)
                with torch.no_grad(): p = Q.neighbours(m[f"proj_r{3 - k}"](enc(3 - k, x[3 - k], [C])[0]), im)      # noqa: E701
                h = enc(k, x[k], [lam])
                for q, w in (("learned", p), ("random", shuffle(p, gen))): V, W, _ = O.shares(h, k, dict(im=im, med=med, nb={k: w})); g[q].append(torch.cat([(torch.zeros_like(a) if b is None else b).flatten() for a, b in zip(pr, torch.autograd.grad((W / (V + Q.EPS)).sum(), pr, retain_graph=q == "learned", allow_unused=True))]))      # noqa: E701,E702
            c = lambda a, b: float(F.cosine_similarity(a, b, 0)); gr[k, v] = {q: dict(between_batches=float(np.mean([c(a[i], a[j]) for i in range(NG) for j in range(i)])), norm=float(np.mean([float(z.norm()) for z in a]))) for q, a in g.items()} | dict(learned_random=float(np.mean([c(a, b) for a, b in zip(*g.values())])))      # noqa: E731
    lb = {}
    if L.fam in ("tri", "av"): y = np.array([int(q["R"]) for q in L.XT.rows()["heldout"]]) if L.fam == "tri" else np.asarray(L.data.label["test"]); lb["label"] = [y[np.asarray(i)] for i in BT]      # noqa: E701,E702
    od = os.path.join(L.BASE, "exp84_smoke" if A.fast else "exp84"); os.makedirs(od, exist_ok=True); pickle.dump(dict(prefs=ps, per_batch=o, geometry=ge, gradient=gr, R={k: np.stack(v) for k, v in keepR.items()}, median=med, batches=[np.asarray(i) for i in BT], **lb), open(os.path.join(od, f"{A.source.replace(':', '_')}_{name}_s{A.seed}.pkl"), "wb"))
    say(name, "retrieval", o["ordinary", "retrieval top-1"].mean(0).round(1), "| B/V learned, random at the centroid", [[round(float(1 - (o["ordinary", w, k][:, ce] / o["ordinary", "V", k][:, ce]).mean()), 3) for w in ("W", "W random")] for k in (1, 2)], "| gradient between batches", {q: round(v["learned"]["between_batches"], 2) for q, v in gr.items()})
