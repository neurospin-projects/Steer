"""Exp54 analysis, step 4: is a factor lost or hidden, and what a variance floor would change. Diagnostics only: nothing here can be called removal. Labels: analysis only.
offset   the constant part of the output before normalisation: share of the norm, W/V and V when a constant offset is added at C / taken out at R
rank     rank of the base part and of the adapter part of the last layer at each point
curve    linear probe against the number of labelled images (1,500 held-out images join the training set, 1,500 stay for scoring)
keep     h reduced, separately at each preference, to the principal components that keep 90 / 95 / 99 / 99.5 % of its training variance (no label): probes and fresh critic against r of the other modality
noise    Gaussian noise of fixed size on the normalised h (train, val and tests), probes refitted
    python3 hiding.py --run steer_exp50_54E_s42 --z <scratch> --out <dir>"""
import argparse, json, os, sys, time                               # noqa: E401
import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "steer_exp50")]
from probes import fit, SETS                                       # noqa: E402


def curve(X, y, n, Xt, yt):
    with threadpool_limits(1):
        ix = np.random.default_rng(0).permutation(len(X))[:n]; mu, sd = X[ix].mean(0), X[ix].std(0) + 1e-30; h = ix[:n * 4 // 5], ix[n * 4 // 5:]; q = lambda i: (X[i] - mu) / sd      # noqa: E731
        C = max((.01, .1, 1., 10.), key=lambda C: LogisticRegression(C=C, max_iter=1000).fit(q(h[0]), y[h[0]]).score(q(h[1]), y[h[1]])); return 100 * LogisticRegression(C=C, max_iter=1000).fit(q(ix), y[ix]).score((Xt - mu) / sd, yt)


if __name__ == "__main__":
    import eval50 as V, conditional as Q                           # noqa: E401
    M42 = V.W.M42; dev = "cuda"; ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--z", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); t0 = time.time(); torch.set_num_threads(4)
    L = np.load(os.path.join(a.z, "labels.npz")); Y = {f: {s: L[f"{f}_{s}"] for s in SETS} for f in ("R", "U1", "U2")}; Z = {p: dict(np.load(os.path.join(a.z, f"{a.run}_{p}.npz"))) for p in ("C", "R", "U1", "U2")}; o = dict(run=a.run, offset={}, rank={}, curve={}, keep={}, noise={}, critic={}); jobs = []
    im = torch.arange(3000, device=dev); share = lambda h, nb, med: (lambda v: [float(v[0]), float(v[1] / v[0])])(Q.decompose(Q.gram(F.normalize(h, dim=1), med, "combo"), nb, im))      # noqa: E731
    for k in (1, 2):
        ref = torch.as_tensor(Z["C"][f"heldout/r{3 - k}"], device=dev); nb = Q.neighbours(ref, im); med = Q.median_sqdist(torch.as_tensor(Z["C"][f"train/h{k}"], device=dev))
        for p in Z:
            x = torch.as_tensor(Z[p][f"heldout/p{k}"], device=dev).double(); mu = x.mean(0); r = dict(offset_norm=float(mu.norm()), spread=float((x - mu).norm(dim=1).pow(2).mean().sqrt()), as_is=share(x, nb, med)); e = mu / mu.norm(); r["offset_removed"] = share(x - mu, nb, med)
            for c in (3, 10, 30):
                r[f"offset_x{c}"] = share(x + (c - 1) * mu, nb, med)
            o["offset"][f"{p}|h{k}"] = r; q = {}
            for part in ("pb", "pd", "p"):
                w = torch.as_tensor(Z[p][f"heldout/{part}{k}"], device=dev).double(); s = torch.linalg.svdvals(w - w.mean(0)).pow(2); s = s / s.sum() if s.sum() > 0 else s; q[part] = [int((s.cumsum(0) < t).sum()) + 1 for t in (.95, .99, .999)]
            o["rank"][f"{p}|h{k}"] = q
            H = {s: Z[p][f"{s}/h{k}"].astype(np.float64) for s in SETS}; m0 = H["train"].mean(0); ev, U = np.linalg.eigh(np.cov((H["train"] - m0).T, bias=True)); ev, U = ev[::-1], U[:, ::-1]; cum = np.cumsum(ev) / ev.sum()
            for t in (.9, .95, .99, .995, 1.):
                kk = 1 + int((cum < t).sum()) if t < 1 else int((ev > ev[0] * 1e-12).sum()); D = {s: (h - m0) @ U[:, :kk] / np.sqrt(ev[:kk]) for s, h in H.items()}; o["keep"][f"{p}|h{k}|{t}|k"] = kk; jobs += [(("keep", f"{p}|h{k}|{t}|{f}|{kd}"), fit, (kd, D, Y[f])) for f in ("R", f"U{k}") for kd in ("linear", "mlp")]
                rr = {s: torch.as_tensor(Z["C"][f"{s}/r{3 - k}"], device=dev).float() for s in ("train", "heldout")}; zt = {s: torch.as_tensor(D[s] / np.sqrt(kk), device=dev).float() for s in ("train", "heldout")}; g = torch.Generator().manual_seed(0); c = M42.fit(zt["train"], rr["train"], 1000, 128, dev, 11); o["critic"][f"{p}|h{k}|{t}"] = float(M42.crit_metrics(c, zt["heldout"], rr["heldout"], 128, g, dev)["auc"])
            for sg in (.02, .05, .1):
                rg = np.random.default_rng(3); N = {s: h + sg * rg.standard_normal(h.shape) for s, h in H.items()}; mu_, sd = N["train"].mean(0), N["train"].std(0); D = {s: (h - mu_) / sd for s, h in N.items()}; jobs += [(("noise", f"{p}|h{k}|{sg}|{f}|{kd}"), fit, (kd, D, Y[f])) for f in ("R", f"U{k}") for kd in ("linear", "mlp")]
            XX = np.concatenate([H["train"], H["val"], H["heldout"][:1500]]); Xt = H["heldout"][1500:]
            for f in ("R", f"U{k}"):
                yy = np.concatenate([Y[f]["train"], Y[f]["val"], Y[f]["heldout"][:1500]]); jobs += [(("curve", f"{p}|h{k}|{f}|{n}"), curve, (XX, yy, n, Xt, Y[f]["heldout"][1500:])) for n in (500, 1000, 2000, 4100)]
    print("gpu part", round(time.time() - t0), "s", flush=True)
    for (w, key), r in zip([j[0] for j in jobs], Parallel(n_jobs=24, backend="loky", max_nbytes="1M")(delayed(j[1])(*j[2]) for j in jobs)):
        o[w][key] = r
    json.dump(o, open(os.path.join(a.out, f"hiding_{a.run}.json"), "w"), indent=0); print("done", len(jobs), round(time.time() - t0), "s")
