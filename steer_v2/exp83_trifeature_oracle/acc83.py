"""Exp83 D: linear probes on every encoder output and every head, stored features (2,400 training, 200 validation, 200 test, 3,000 held-out images).   python3 acc83.py --model 54E --seed 42   -> icml_outputs/exp83/acc_<model>_s<seed>.npz
O (representation, preference, factor, budget, split test200 | heldout, [accuracy, cross-entropy, margin / sd of the scores])   regularisation: validation cross-entropy, per case; 5 % of the labels: mean of 3 subsets"""
import argparse, json, os, sys      # noqa: E401

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); sys.argv = sys.argv[:1]; sys.path[:0] = [os.path.join(H, "..", q) for q in ("exp55_downstream", "exp69_unified_heads")]
import core55 as Q      # noqa: E402
import lib69 as K      # noqa: E402
dev = "cuda"; X_ = os.path.join(H, "..", "..", "icml_outputs"); t = a.model if a.seed == 42 else f"{a.model}_s{a.seed}"; rt = os.path.join(X_, "exp55_downstream") if a.seed == 42 else os.path.join(X_, "jeanzay", "exp56", t); FD = os.path.join(rt, "features", t); au = json.load(open(os.path.join(FD, "audit.json"))); E, PN = au["split_edges"], list(au["preferences"]); LB = np.load(os.path.join(rt, "labels.npz"))
TK, FR, RP, CS = ("shape", "deformation", "texture"), (.05, 1.), ("h1", "h2", "r1", "u1", "r2", "u2", "heads"), (1e-3, 1e-2, .1, 1., 10., 100.)


def fit(X, Y, c, cs=CS, it=600, m=20, tol=1e-6):
    """softmax regression, |w|^2 / (2 C n), double precision; X [P, n, d], Y [n]; every preference and C is its own problem: own L-BFGS memory, own step (Armijo)"""
    Pn, n, d = X.shape; X1 = torch.cat([X, torch.ones(Pn, n, 1, device=dev, dtype=X.dtype)], 2); nc = len(cs); r = (1 / (torch.tensor(cs, device=dev, dtype=X.dtype) * n))[None, :, None, None]; hot = torch.nn.functional.one_hot(Y, c).to(X.dtype)[None, :, None]; dot = lambda a, b: (a * b).sum((2, 3), keepdim=True)      # noqa: E731

    def fg(w):
        z = torch.bmm(X1, w.permute(0, 2, 1, 3).reshape(Pn, d + 1, nc * c)).view(Pn, n, nc, c); lp = z.log_softmax(-1); g = torch.bmm(X1.transpose(1, 2), ((lp.exp() - hot) / n).view(Pn, n, nc * c)).view(Pn, d + 1, nc, c).permute(0, 2, 1, 3).clone(); g[:, :, :-1] += r * w[:, :, :-1]; return (-(lp * hot).sum(-1).mean(1))[..., None, None] + r * (w[:, :, :-1] ** 2).sum((2, 3), keepdim=True) / 2, g
    w = torch.zeros(Pn, nc, d + 1, c, device=dev, dtype=X.dtype); f, g = fg(w); H_ = []
    for t in range(it):
        q = g.clone(); al = []
        for s_, y_, rh in reversed(H_): a_ = rh * dot(s_, q); al.append(a_); q -= a_ * y_      # noqa: E701,E702
        if H_: s_, y_, rh = H_[-1]; yy = dot(y_, y_); q *= torch.where(rh > 0, 1 / (rh * yy).clamp(min=1e-300), torch.ones_like(rh))      # noqa: E701,E702
        else: q /= g.abs().sum((2, 3), keepdim=True).clamp(min=1)      # noqa: E701
        for (s_, y_, rh), a_ in zip(H_, reversed(al)): q += s_ * (a_ - rh * dot(y_, q))      # noqa: E701
        gd = dot(g, q); bad = gd <= 0; q = torch.where(bad, g, q); gd = torch.where(bad, dot(g, g), gd); st = torch.ones_like(f); live = g.abs().amax((2, 3), keepdim=True) > tol
        for _ in range(25):
            w2 = w - st * q * live; f2, g2 = fg(w2); ok = (f2 <= f - 1e-4 * st * gd + 1e-14) | ~live
            if ok.all(): break      # noqa: E701
            st = torch.where(ok, st, st / 2)
        w2 = torch.where(ok, w2, w); f2 = torch.where(ok, f2, f); g2 = torch.where(ok, g2, g); s_, y_ = w2 - w, g2 - g; sy = dot(s_, y_); H_.append((s_, y_, torch.where(sy > 1e-14, 1 / sy.clamp(min=1e-14), torch.zeros_like(sy)))); H_ = H_[-m:]; w, f, g = w2, f2, g2
        if t % 10 == 9 and not bool((g.abs().amax((2, 3)) > tol).any()): break      # noqa: E701
    fit.grad = float(g.abs().max()); return w


def score(w, X, y): z = X @ w[:, :-1] + w[:, -1:]; q = y[None, :, None].expand(len(w), -1, 1); own = z.gather(2, q)[..., 0]; oth = z.scatter(2, q, -1e9).max(-1).values; return torch.stack([100 * (z.argmax(-1) == y).double().mean(1), -z.log_softmax(-1).gather(2, q).mean((1, 2)), (own - oth).mean(1) / z.std((1, 2))], 1)      # noqa: E302,E702


O = np.full((len(RP), 16, 3, 2, 2, 3), np.nan); GR = []
for ri, rp in enumerate(RP):
    Zs = torch.stack([torch.as_tensor(Q.features(FD, p, rp, "unit"), device=dev, dtype=torch.double) for p in PN]); IX = [K.pref(p) for p in PN]
    for ti, tk in enumerate(TK):
        y = [torch.as_tensor(np.asarray(LB[f"{tk}|{s}"]).astype(int), device=dev) for s in Q.SPLITS]; y0 = int(min(v.min() for v in y)); y = [v - y0 for v in y]; c = int(max(v.max() for v in y)) + 1; ytr = np.asarray(LB[f"{tk}|train"])
        for bi, fr in enumerate(FR):
            r = []
            for sub in range(3 if fr < 1 else 1):
                i = torch.as_tensor(Q.subset(ytr, fr, sub, "multiclass"), device=dev); T = Zs[:, E[0]:E[1]][:, i]; mu, sd = T.mean(1, keepdim=True), T.std(1, keepdim=True) + 1e-9; S = [(Zs[:, E[j]:E[j + 1]] - mu) / sd for j in range(4)]; w = fit(S[0][:, i], y[0][i], c); GR.append(fit.grad); q = []
                for u in range(len(PN)): b = int(score(w[u], S[1][u], y[1])[:, 1].argmin()); q.append(torch.stack([score(w[u][b][None], S[j][u], y[j])[0] for j in (2, 3)]))      # noqa: E701,E702
                r.append(torch.stack(q))
            O[ri, IX, ti, bi] = torch.stack(r).mean(0).cpu().numpy()
os.makedirs(os.path.join(X_, "exp83"), exist_ok=True); np.savez_compressed(os.path.join(X_, "exp83", f"acc_{a.model}_s{a.seed}.npz"), O=O); q = O[:, 15, :, 1, 1, 0].round(1); print("DONE", a.model, a.seed, "nan", int(np.isnan(O).sum()), "largest gradient left %.1e" % max(GR), "| centroid, 100 %, held-out:", dict(zip(RP, q.tolist())))
