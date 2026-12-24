"""Exp54 analysis, step 2 (CPU): where shape and the unique factor sit in h. Labels: analysis only. Probe training = 2,400 pairs, choice on 200 validation pairs, scores on held-out 3,000 and test 200 (protocol of eval50).
variants   std = eval50 (each dimension standardised) ; raw = centred, ONE scale for all dimensions ; white = PCA whitening (float64) ; top_k / rest_k = standardised coordinates on the first k principal components / on all the others
    python3 probes.py --run steer_exp50_54E_s42 --z <scratch> --out <dir>"""
import argparse, copy, json, os, time                              # noqa: E401
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

CS = (1e-2, .1, 1., 10.); KS = (4, 8, 16, 32, 64); SETS = ("train", "val", "heldout", "test")


def views(Z):
    """{variant: {set: matrix}}"""
    t = Z["train"].astype(np.float64); mu = t.mean(0); ev, V = np.linalg.eigh(np.cov((t - mu).T, bias=True)); ev, V = ev[::-1], V[:, ::-1]; ok = ev > ev[0] * 1e-12; Q = {s: (z.astype(np.float64) - mu) for s, z in Z.items()}; g = np.sqrt(ev.sum() / len(ev)); sd = t.std(0) + 1e-30
    P = {s: q @ V[:, ok] / np.sqrt(ev[ok]) for s, q in Q.items()}; o = {"std": {s: q / sd for s, q in Q.items()}, "raw": {s: q / g for s, q in Q.items()}, "white": P}
    for k in KS:
        o[f"top_{k}"] = {s: p[:, :k] for s, p in P.items()}; o[f"rest_{k}"] = {s: p[:, k:] for s, p in P.items()}
    return o


def fit(kind, D, y):
    """fit_job of eval50 without its StandardScaler (already applied in views)"""
    with threadpool_limits(1):
        a, v = D["train"], D["val"]; best = (-1, None)
        if kind == "linear":
            for C in CS:
                c = LogisticRegression(C=C, max_iter=1000, random_state=42).fit(a, y["train"]); q = c.score(v, y["val"]); best = (q, c) if q > best[0] else best
            c = best[1]
        else:
            c, wait = MLPClassifier(hidden_layer_sizes=(256,), random_state=0), 0
            for _ in range(200):
                c.partial_fit(a, y["train"], classes=np.unique(y["train"])); q = c.score(v, y["val"])
                if q > best[0] + 1e-4:
                    best, wait = (q, copy.deepcopy((c.coefs_, c.intercepts_))), 0
                else:
                    wait += 1
                    if wait > 10:
                        break
            c.coefs_, c.intercepts_ = best[1]
        return [100 * c.score(D[s], y[s]) for s in ("heldout", "test")]


def spectrum(Z, ys):
    """held-out: share of total variance and of the between-class variance of each factor in bands of training principal components; linear shares; separability of class means against the within covariance"""
    t = Z["train"].astype(np.float64); mu = t.mean(0); ev, V = np.linalg.eigh(np.cov((t - mu).T, bias=True)); V = V[:, ::-1]; H = (Z["heldout"].astype(np.float64) - mu) @ V; H = H - H.mean(0); tot = (H ** 2).mean(0); o = dict(total=float(tot.sum()), mean_cos=float(np.linalg.norm(Z["heldout"].mean(0))))
    s = np.sqrt(tot[np.argsort(-tot)]); q = s / s.sum(); o["erank"] = float(np.exp(-(q * np.log(q + 1e-12)).sum())); w = tot / tot.sum(); o["participation"] = float(1 / (w ** 2).sum()); B = (0, 4, 8, 16, 32, 64, 128, 256); o["variance_band"] = [float(w[a:b].sum()) for a, b in zip(B, B[1:])]
    for f, y in ys.items():
        c = np.unique(y); M = np.stack([H[y == u].mean(0) for u in c]); n = np.array([(y == u).sum() for u in c]); sb = (n[:, None] * M ** 2).sum(0) / len(y); null = (len(c) - 1) / (len(y) - len(c)) * (tot - sb); sb = sb - null      # chance level removed
        o[f] = dict(between_share=float(sb.sum() / tot.sum()), band=[float(sb[a:b].sum() / tot.sum()) for a, b in zip(B, B[1:])]); ix = np.searchsorted(c, y); R = H - M[ix]; Sw = R.T @ R / len(y); Sw += 1e-9 * np.trace(Sw) / len(Sw) * np.eye(len(Sw)); Sb = (M * n[:, None]).T @ M / len(y)
        lam = np.linalg.eigvals(np.linalg.solve(Sw, Sb)).real; o[f]["fisher_ratio_sum"] = float(lam.sum()); o[f]["fisher_expected_chance"] = float((len(c) - 1) * H.shape[1] / len(y))
        # variance removed by the smallest linear erasure of the factor (LEACE): whitened projection on the class-mean span
        S = H.T @ H / len(H); e, U = np.linalg.eigh(S); g = e > e[-1] * 1e-10; Wh = U[:, g] / np.sqrt(e[g]); Uw = U[:, g] * np.sqrt(e[g]); Q = np.linalg.svd((Wh.T @ M.T), full_matrices=False)[0][:, :len(c) - 1]; D = H @ Wh @ Q @ Q.T @ Uw.T; o[f]["erasure_variance_share"] = float((D ** 2).sum() / (H ** 2).sum())
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--z", required=True); ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=24); a = ap.parse_args(); t0 = time.time()
    L = np.load(os.path.join(a.z, "labels.npz")); Y = {f: {s: L[f"{f}_{s}"] for s in SETS} for f in ("R", "U1", "U2")}; jobs, spec = [], {}
    for p in ("C", "R", "U1", "U2"):
        z = np.load(os.path.join(a.z, f"{a.run}_{p}.npz"))
        for k in (1, 2):
            Z = {s: z[f"{s}/h{k}"] for s in SETS}; spec[f"{p}|h{k}"] = spectrum(Z, {f: Y[f]["heldout"] for f in ("R", f"U{k}")}); D = views(Z)
            jobs += [((p, f"h{k}", f, kd, v), kd, d, Y[f]) for v, d in D.items() for f in ("R", f"U{k}") for kd in ("linear", "mlp")]
    R = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes="1M")(delayed(fit)(*j[1:]) for j in jobs)
    json.dump(dict(run=a.run, spectrum=spec, probes={"|".join(j[0]): r for j, r in zip(jobs, R)}), open(os.path.join(a.out, f"probes_{a.run}.json"), "w"), indent=0); print(a.run, len(jobs), "probes", round(time.time() - t0), "s")
