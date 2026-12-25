"""Exp77: base of X + adapters of Y, X, Y in {A1, 54E}, heads of A1 or 54E.   python3 swap77.py --data tri|mm --seed 42        -> icml_outputs/exp77/<data>_s<seed>.json"""
import argparse, itertools, json, os, sys, time      # noqa: E401

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--n-jobs", type=int, default=20); a = ap.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); BASE = os.environ.get("STEER_V2_OUT") or os.path.join(H, "..", "..", "icml_outputs"); OD = os.path.join(BASE, "exp77"); os.makedirs(OD, exist_ok=True); t0 = time.time(); dev = "cuda"; PV = {"C": (1 / 3,) * 3, "R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.)}; NAMES = ("A1", "54E"); REP = dict(enc=("h1", "h2"), heads=("r1", "u1", "r2", "u2")); rows = []; sys.argv = sys.argv[:1]
is_ad = lambda n: any(s in n for s in ("A_r", "B_r", "A_u", "B_u"))      # noqa: E731


def mixed(M, b, ad, hd):
    """networks of M[b] with the adapters of M[ad] and the heads of M[hd]"""
    m = {}
    for k, v in M[b].items():
        s = v.state_dict() if k.startswith("enc") else M[hd][k].state_dict(); s = {n: (M[ad][k].state_dict()[n] if k.startswith("enc") and is_ad(n) else t).clone() for n, t in s.items()}; m[k] = COPY(v); m[k].load_state_dict(s); m[k].eval()
    return m


from copy import deepcopy as COPY      # noqa: E402
if a.data == "tri":
    sys.path.insert(0, os.path.join(H, "..", "exp55_downstream")); import core55 as K, extract55 as X      # noqa: E401,E402,E702
    from joblib import Parallel, delayed
    from threadpoolctl import threadpool_limits
    M = {c: X.W.load(os.path.join(BASE, "checkpoints", f"steer_exp50_{c}_s{a.seed}"), "final", dev)[0] for c in NAMES}; sp = X.rows(); flat = [r for s in X.SPLITS for r in sp[s]]; I = [torch.cat(list(torch.utils.data.DataLoader(X.W.Imgs(X.W.DATA, flat, f"M{k}_path"), batch_size=250, num_workers=12))) for k in (1, 2)]; e = np.cumsum([0] + [len(sp[s]) for s in X.SPLITS]).tolist(); ED = dict(zip(X.SPLITS, zip(e[:-1], e[1:]))); Y = {t: np.array([r[f] for r in flat]) for t, f in zip(X.TASKS, ("R", "U1", "U2"))}; print(ED, f"{time.time() - t0:.0f} s", flush=True)

    def probe(Z, t, fr, k):
        with threadpool_limits(1):
            y = Y[t]; tr, va = ED[X.SPLITS[0]], ED[X.SPLITS[1]]; ix = np.arange(*tr)[K.subset(y[slice(*tr)], fr, k, "multiclass")]; best = None
            for c in K.CS:
                if fr == 1:
                    s = K.StandardScaler().fit(Z[ix]); q = K.fit("multiclass", c, s.transform(Z[ix]), y[ix]); V = s.transform(Z[slice(*va)]); v = (q.score(V, y[slice(*va)]), -K.loss("multiclass", y[slice(*va)], q, V))
                else:
                    f = np.random.default_rng(1000 + k).permutation(len(ix)) % 5; ok, ls = 0, []
                    for j in range(5):
                        u, w = ix[f != j], ix[f == j]; s = K.StandardScaler().fit(Z[u]); q = K.fit("multiclass", c, s.transform(Z[u]), y[u]); ok += (q.predict(s.transform(Z[w])) == y[w]).sum(); ls.append(K.loss("multiclass", y[w], q, s.transform(Z[w])))
                    v = (ok / len(ix), -np.mean(ls))
                if best is None or v > best[0]:
                    best = (v, c)
            s = K.StandardScaler().fit(Z[ix]); q = K.fit("multiclass", best[1], s.transform(Z[ix]), y[ix]); return {n: 100 * float(q.score(s.transform(Z[slice(*ED[n])]), y[slice(*ED[n])])) for n in X.SPLITS[2:]}
    F = {}
    for b, ad, hd in itertools.product(NAMES, NAMES, NAMES):
        m = mixed(M, b, ad, hd)
        for p, lam in PV.items():
            q = X.steer_blocks(m, False, *I, lam, dev); [F.__setitem__((b, ad, hd if r == "heads" else "-", p, r), np.concatenate([(lambda z: z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12))(q[k].float().cpu().numpy()) for k in ks], 1)) for r, ks in REP.items()]
    J = [(k, t, fr, s) for k in F for t in X.TASKS for fr, ss in ((.1, range(3)), (1., (0,))) for s in ss]; print(len(F), "feature sets", len(J), "probes", f"{time.time() - t0:.0f} s", flush=True); R = Parallel(a.n_jobs)(delayed(probe)(F[k], t, fr, s) for k, t, fr, s in J); rows = [dict(base=k[0], adapters=k[1], heads=k[2], pref=k[3], rep=k[4], task=t, frac=fr, subset=s, **r) for (k, t, fr, s), r in zip(J, R)]
else:
    root = os.path.join(BASE, "exp67"); sys.argv = ["eval67.py", "--model", f"54E@{a.seed}", "--root", root, "--track", "none"]; sys.path.insert(0, os.path.join(H, "..", "exp67_mmimdb")); import eval67 as E      # noqa: E402,E702
    import pipe67 as PI      # noqa: E402
    PI.install(os.path.join(OD, "unused")); N, P, S = PI.N, E.P, E.M.SPLITS; M = {c: N.load(N.make(E.D, a.seed, dev, False), os.path.join(root, "exp58", "runs", "mmimdb", f"{c}_s{a.seed}")) for c in NAMES}; NT = len(E.D.len["train"]); ix = torch.arange(len(E.C), device=dev); done = set()
    for b, ad, hd in itertools.product(NAMES, NAMES, NAMES):
        m = mixed(M, b, ad, hd); N.mode(m, False)
        for p, lam in PV.items():
            def f(x, y):
                h = {1: N.encode(m, 1, x, lam), 2: N.encode(m, 2, y, lam)}; return dict(h1=h[1], h2=h[2], **{q: m[f"proj_{q}"](h[int(q[1])]) for q in ("r1", "r2", "u1", "u2")})
            Z = E.run(f)
            for r, ks in REP.items():
                key = (b, ad, hd if r == "heads" else "-", p, r)
                if key in done:
                    continue
                done.add(key); A = {s: P.join([Z[s][k] for k in ks]) for s in S}
                for fr, kk in ((.1, P.BUDGETS[.1]), (1., (0,))):
                    for k in kk:
                        i = torch.as_tensor(P.subset(NT, fr, k), device=dev); Q = P.fit(A["train"][i], E.Y["train"][:, i], dict(valid=A["valid"], test=A["test"]), cv=None if fr == 1 else k); c = (P.ap(E.Y["valid"][:, None], Q["valid"]) if fr == 1 else P.ap(E.Y["train"][:, i][:, None], Q["cv"])).argmax(1); v = 100 * P.ap(E.Y["test"], Q["test"][ix, c]); rows.append(dict(base=b, adapters=ad, heads=key[2], pref=p, rep=r, task="mean AP", frac=fr, subset=int(k), test=float(v.mean())))
        print(b, ad, hd, f"{time.time() - t0:.0f} s", flush=True)
json.dump(rows, open(os.path.join(OD, f"{a.data}_s{a.seed}.json"), "w")); print("DONE", len(rows), f"{time.time() - t0:.0f} s", flush=True)
