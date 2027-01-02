"""Exp96 evaluation of one frozen model on every Vision & Touch target, the same checkpoint for all.
    python3 patch94.py eval96.py --dataset vtf --model 54E@42 [--released] [--epoch-dir ..]     (also raw@0: pixels 32 x 32 and the touch input; untrained@42: the starting network)     -> icml_outputs/exp96/eval/<dataset>/<model>.npz
Probes on standardised features, fitted on training trajectories (all 90, or 9 = 10 %, 5 draws); constant chosen on validation trajectories: logistic regression for contact (equal class weights), ridge for the regressions.
Saved: predictions on validation and test for every preference (16), representation and target. No choice is made here"""
import argparse, os, sys, time      # noqa: E401

import numpy as np
import torch
import torch.nn.functional as F

import pipe96 as P

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--model", required=True); ap.add_argument("--released", action="store_true"); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
M, N, TR = P.M, P.N, P.TR; base = os.path.join(os.environ.get("STEER_V2_OUT") or os.path.join(TR.D.ROOT, "icml_outputs"), "exp96"); root = os.path.join(base, "released" if a.released else ""); P.install(root, a.released); D = TR.D; name, seed = a.model.split("@"); seed = int(seed); dev, ds, t0 = "cuda", a.dataset, time.time(); d = D.Real(ds); SP = ("probe", "valid", "test")
GRID = [tuple(v) for v in P.O.GRID]; GRID = GRID + [P.O.C] * (not any(np.allclose(v, P.O.C) for v in GRID)); assert len(GRID) == 16
if a.quick: GRID = GRID[:2]      # noqa: E701
n01 = lambda z: F.normalize(z, dim=-1)      # noqa: E731


@torch.no_grad()
def steer():
    m = N.make(d, seed, dev, name not in ("54E", "A1")); N.mode(m, False); name == "untrained" or N.load(m, os.path.join(root, "exp53" if name == "shared" else "exp58", "runs", ds, f"{name}{'_standard' if name == 'shared' else ''}_s{seed}")); G = GRID if name in ("54E", "A1") else [P.O.C]; Z = {}
    for s in SP:
        for i in np.array_split(np.arange(len(d.row[s])), -(-len(d.row[s]) // 250)):
            for k in (1, 2):
                h = P.encode_many(m, k, d.clean(s, k, i), G); [Z.setdefault((s, b), []).append(v) for b, v in ((f"h{k}", h), (f"r{k}", m[f"proj_r{k}"](h)), (f"u{k}", m[f"proj_u{k}"](h)))]
    Z = {s: {b: torch.cat(Z[s, b], 1) for b in ("h1", "h2", "r1", "u1", "r2", "u2")} for s in SP}; return Z, dict(heads=("r1", "u1", "r2", "u2"), enc=("h1", "h2"), h1=("h1",), h2=("h2",)) | (dict(r=("r1", "r2")) if name == "shared" else dict(u=("u1", "u2")) if name == "SimCLR" else {}), G


@torch.no_grad()
def other():
    B = P.baselines(ds); net = B.build(name, d, seed, dev); net.load_state_dict(torch.load(os.path.join(root, "exp58", "runs", ds, f"{name}_s{seed}", "net.pth"), map_location=dev, weights_only=True)); net.eval(); Z = {s: {k: v[None] for k, v in B.represent(name, net, d, s, bs=256).items()} for s in SP}; k = Z["test"]
    return Z, {q: v for q, v in dict(cat=("cat",), enc=("h1", "h2"), h1=("h1",), h2=("h2",), m1=("m1",), m2=("m2",)).items() if all(b in k for b in v) and not (name == "FactorCL" and q[0] == "m")}, [P.O.C]


def raw():
    f = lambda s, i: F.avg_pool2d(d.image01(s, i), 4).flatten(1); Z = {s: dict(m1=torch.cat([f(s, i) for i in np.array_split(np.arange(len(d.row[s])), 20)])[None], m2=d.clean(s, 2, np.arange(len(d.row[s]))).flatten(1)[None]) for s in SP}; return Z, dict(cat=("m1", "m2"), m1=("m1",), m2=("m2",)), [P.O.C]      # noqa: E731


def ridge(X, Y, V, yv, T, al=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1., 10.)):
    """X (n, p) standardised, Y (n, q): one constant for all outputs of a target, chosen by the mean R2 on validation"""
    mu, sd = Y.mean(0), Y.std(0); Q = (Y - mu) / sd; L, U = torch.linalg.eigh(X.T @ X / len(X)); w = U.T @ (X.T @ Q) / len(X); W = [U @ (w / (L.clamp(min=0) + c)[:, None]) for c in al]; r2 = torch.stack([1 - ((V @ q * sd + mu - yv) ** 2).sum(0) / ((yv - yv.mean(0)) ** 2).sum(0) for q in W]).mean(1); j = int(r2.argmax()); return V @ W[j] * sd + mu, T @ W[j] * sd + mu, j


def logit(X, y, V, yv, T, cs=(1e-4, 1e-3, 1e-2, 1e-1, 1.)):
    """Newton; penalty |w|^2 / (2 C n); constant by balanced accuracy on validation"""
    X, V, T = (torch.cat([q, torch.ones_like(q[:, :1])], 1) for q in (X, V, T)); w = torch.zeros(X.shape[1], dtype=X.dtype, device=dev); best = None
    for j, c in enumerate(cs):
        r = torch.full_like(w, 1 / (c * len(X))); r[-1] = 0
        for _ in range(25):
            p = torch.sigmoid(X @ w); g = X.T @ (p - y) / len(X) + r * w; H = X.T @ (X * (p * (1 - p))[:, None]) / len(X); H.diagonal().add_(r + 1e-9); q = torch.linalg.solve(H, g); f = lambda u: float(F.binary_cross_entropy_with_logits(X @ u, y) + (r * u * u).sum() / 2); f0, t = f(w), 1.      # noqa: E731
            while f(w - t * q) > f0 + 1e-12 and t > 1e-4: t /= 2      # noqa: E701
            w = w - t * q
            if float(g.norm()) < 1e-7: break      # noqa: E701
        v = V @ w; b = float(((v > 0) == (yv > .5)).double()[yv > .5].mean() + ((v > 0) == (yv > .5)).double()[yv < .5].mean()) / 2
        if best is None or b > best[0] + 1e-9: best = (b, v, T @ w, j)      # noqa: E701
    return best[1:]


Z, R, G = raw() if name == "raw" else steer() if name in ("54E", "A1", "P", "SimCLR", "shared", "untrained") else other(); print(f"{ds} {a.model} features {time.time() - t0:.0f} s", {k: [Z["test"][b].shape[-1] for b in v] for k, v in R.items()}, flush=True)
Y = {s: {k: torch.as_tensor(d.target[k][d.row[s][:, 0], d.row[s][:, 1]], dtype=torch.float64, device=dev).view(len(d.row[s]), -1) for k in M.CLS + M.REG} for s in SP}; tr = np.unique(d.group["probe"]); rng = np.random.default_rng(0); DR = [("all", np.arange(len(d.row["probe"])))] + [(f"ten{j}", np.flatnonzero(np.isin(d.group["probe"], rng.choice(tr, max(1, len(tr) // 10), replace=False)))) for j in range(1 if a.quick else 5)]; O = {}
for rep, bl in R.items():
    for dn, ix in DR:
        if dn != "all" and rep not in ("heads", "enc", "cat", "r", "u"): continue      # noqa: E701
        out = {(s, k): [] for s in ("valid", "test") for k in Y["test"]}
        for g in range(len(G)):
            x = {s: torch.cat([Z[s][b][g] for b in bl], 1).double() for s in SP}; A = x["probe"][ix]; mu, sd = A.mean(0), A.std(0).clamp(min=1e-6); A, V, T = ((q - mu) / sd for q in (A, x["valid"], x["test"]))
            for k in Y["test"]:
                v, t, _ = (logit if k in M.CLS else ridge)(A, Y["probe"][k][ix] if k in M.REG else Y["probe"][k][ix, 0], V, Y["valid"][k] if k in M.REG else Y["valid"][k][:, 0], T); out["valid", k].append(v.float().cpu()); out["test", k].append(t.float().cpu())
        for (s, k), v in out.items(): O[f"{rep}/{dn}/{s}/{k}"] = torch.stack(v).numpy()      # noqa: E701
    if (rep in ("heads", "enc", "cat")):
        k = "contact1"; y = Y["test"][k][:, 0].cpu().numpy() > .5; p = O[f"{rep}/all/test/{k}"] > 0; print(f"  {rep}: contact1 balanced", np.round(50 * (p[:, y].mean(1) + 1 - p[:, ~y].mean(1)), 1)[:16], "R2", {k: np.round([100 * (1 - ((q - Y["test"][k].cpu().numpy()) ** 2).sum(0) / ((Y["test"][k] - Y["test"][k].mean(0)) ** 2).sum(0).cpu().numpy()).mean() for q in O[f"{rep}/all/test/{k}"]], 1)[[0, -1]] for k in M.REG}, f"{time.time() - t0:.0f} s", flush=True)
o = os.path.join(base, "eval", ds + ("_released" if a.released else "")); os.makedirs(o, exist_ok=True); f = os.path.join(o, f"{name}@{seed}.npz"); np.savez_compressed(f + ".tmp.npz", grid=np.array(G), **O, **{f"y/{s}/{k}": v.cpu().numpy() for s in ("valid", "test") for k, v in Y[s].items()}, **{f"group/{s}": d.group[s] for s in ("valid", "test")}); os.replace(f + ".tmp.npz", f); print("saved", f, f"{time.time() - t0:.0f} s")
