"""steer_exp50 evaluation of one checkpoint at 10 preferences: 3 vertices, centroid, 3 halfway points centre -> vertex, 3 edge midpoints. Probes as in Exp47b at zero noise (linear: C on validation; MLP: early
stopping on validation; probe training = the 2,400 original pairs), scored on held-out 3,000 and test 200. Labels are used here only.
refit    a new probe at every preference, both encoders and four heads, shape + the modality's own factor
fixed    ONE probe for all preferences: "centroid" = fitted at the centroid; "pooled" = fitted on images each shown at one of the 10 preferences (same number of images)
parts    unwanted factor in the main (variance >= 1e-4) and tiny directions of each head, at the centroid and at the head's own vertex (Exp51 rule)
also     CKA between preferences, fresh-critic dependence, geometry, retrieval.        python3 steer_v2/steer_exp50/eval50.py --run steer_exp50_B_s42 --out <dir>"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp47b_bottleneck")]
import eval47b as W                                                # noqa: E402

t_, s_, h_ = 1 / 3, 1 / 6, 2 / 3
PTS = {"R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.), "C": (t_, t_, t_), "C-R": (h_, s_, s_), "C-U1": (s_, h_, s_), "C-U2": (s_, s_, h_), "R-U1": (.5, .5, 0.), "R-U2": (.5, 0., .5), "U1-U2": (0., .5, .5)}
REPS = ("h1", "h2", "r1", "r2", "u1", "u2"); OWN = {"r1": "R", "r2": "R", "u1": "U1", "u2": "U2"}; TESTS = ("heldout", "test")


def fit_job(kind, tr, va, tests, y):
    """W.probe_job for one draw, scored on several sets: tests = {name: {heldout, test}}"""
    with threadpool_limits(1):
        sc = StandardScaler().fit(tr); a, v = sc.transform(tr), sc.transform(va); best = (-1, None)
        if kind == "linear":
            for C in W.CS:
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
        return {n: W.score(c, sc, {t: z[t][None] for t in TESTS}, y) for n, z in tests.items()}


def main():
    import eval50 as M                                              # workers import the module
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n-jobs", type=int, default=22); ap.add_argument("--points", nargs="+", default=list(PTS), help="TEST ONLY"); a = ap.parse_args()
    dev, t0 = "cuda", time.time(); m, cfg = W.load(os.path.join(str(W.PHASES["exp29"].parent / "checkpoints"), a.run), "final", dev); pts = {k: PTS[k] for k in a.points}; assert "C" in pts
    recs = json.load(open(os.path.join(W.DATA, "metadata.json"))); n, v = W.N_TRAIN, W.N_TEST; split = {"train": recs[:n], "val": recs[n:n + v], "test": recs[n + v:n + 2 * v], "heldout": json.load(open(os.path.join(W.DATA, "metadata_heldout.json")))}
    lab = {f: {s: np.array([r[f] for r in rr]) for s, rr in split.items()} for f in ("R", "U1", "U2")}
    X = {s: [torch.cat(list(torch.utils.data.DataLoader(W.Imgs(W.DATA, rr, k), batch_size=250, num_workers=8))) for k in ("M1_path", "M2_path")] for s, rr in split.items()}
    with torch.no_grad():
        Z = {p: {s: W.M42.feats(m, x, lam, dev) for s, x in X.items()} for p, lam in pts.items()}
    N = {p: {s: {k: z.cpu().numpy() for k, z in q.items()} for s, q in d.items()} for p, d in Z.items()}; print(f"features {(time.time() - t0) / 60:.1f} min", flush=True)
    sets = lambda p, r: {t: N[p][t][r] for t in TESTS}; jobs = []      # noqa: E731
    pick = {s: np.arange(len(split[s])) % len(pts) for s in ("train", "val")}; pick = {s: np.random.default_rng(50).permutation(x) for s, x in pick.items()}
    for r in REPS:
        for f in ("R", W.FAC[r]):
            for k in ("linear", "mlp"):
                every = {p: sets(p, r) for p in pts}; pool = {s: np.stack([N[p][s][r] for p in pts])[pick[s], np.arange(len(pick[s]))] for s in pick}
                jobs += [(("refit", p, r, f, k), N[p]["train"][r], N[p]["val"][r], every if p == "C" else {p: sets(p, r)}) for p in pts] + [(("pooled", "", r, f, k), pool["train"], pool["val"], every)]
    parts = {}
    for r, own in OWN.items():
        un = W.FAC[r] if r[0] == "r" else "R"
        for p in [q for q in ("C", own) if q in pts]:
            c = Z[p]["train"][r].double(); mu = c.mean(0); ev, V = torch.linalg.eigh((c - mu).T @ (c - mu) / len(c)); low = ev < 1e-4; parts[f"{p}|{r}"] = dict(tiny_directions=int(low.sum()), tiny_variance_share=float(ev[low].clamp(min=0).sum() / ev.sum()))
            for nm, ix in (("main", ~low), ("tiny", low)):
                if ix.any():
                    q = {s: ((Z[p][s][r].double() - mu) @ V[:, ix]).cpu().numpy() for s in ("train", "val") + TESTS}; jobs += [(("parts", p, r, nm, k), q["train"], q["val"], {p: {t: q[t] for t in TESTS}}, un) for k in ("linear", "mlp")]
    R = Parallel(n_jobs=a.n_jobs, backend="loky")(delayed(M.fit_job)(j[0][4], j[1], j[2], j[3], lab[j[4] if len(j) > 4 else j[0][3]]) for j in jobs); print(f"{len(jobs)} probes {(time.time() - t0) / 60:.1f} min", flush=True)
    res = dict(run=a.run, configuration=cfg.get("configuration"), seed=cfg["seed"], points=pts, train_minutes=cfg.get("minutes"), penalties_start_update=cfg.get("penalties_start_update"), refit={}, fixed_centroid={}, fixed_pooled={}, parts=parts, cka={}, dependence={}, geometry={}, retrieval={})
    for (kind, p, r, f, k), q in zip([j[0] for j in jobs], R):
        if kind == "parts":
            parts[f"{p}|{r}"][f"{f}|{k}"] = q[p]; continue
        if kind == "refit":
            res["refit"].setdefault(p, {})[f"{r}|{f}|{k}"] = q[p]
        for pt, sc in q.items():
            if kind == "pooled" or p == "C":
                res["fixed_pooled" if kind == "pooled" else "fixed_centroid"].setdefault(pt, {})[f"{r}|{f}|{k}"] = sc
    for r in REPS:
        res["cka"][r] = {p: {q: W.lin_cka(N[p]["heldout"][r], N[q]["heldout"][r]) for q in pts} for p in pts}
    g2 = torch.Generator().manual_seed(0)
    for p in [q for q in ("R", "U1", "U2", "C") if q in pts]:
        z, H = Z[p]["train"], Z[p]["heldout"]; res["dependence"][p] = {}
        for x, y in W.DEP:
            c = W.M42.fit(z[x], z[y], 1000, 128, dev, 11); res["dependence"][p][f"{x}|{y}"] = W.M42.crit_metrics(c, H[x], H[y], 128, g2, dev)
    for p in pts:
        H = Z[p]["heldout"]; res["geometry"][p] = {r: dict(erank=W.M42.erank(z), dead=int((z.std(0) < 1e-4).sum()), mean_cos=float(torch.nn.functional.cosine_similarity(z, z.mean(0)[None]).mean())) for r, z in H.items()}
        S = H["r1"] @ H["r2"].T; y = torch.as_tensor(lab["R"]["heldout"], device=dev); rk = (S > S.diagonal()[:, None]).sum(1); res["retrieval"][p] = dict(R1=float((rk < 1).float().mean()), R10=float((rk < 10).float().mean()), shapeP1=float((y[S.argmax(1)] == y).float().mean()))
    res["eval_minutes"] = (time.time() - t0) / 60; os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, a.run + ".json"); json.dump(res, open(fp + ".tmp", "w")); os.replace(fp + ".tmp", fp); print("->", fp, f"{res['eval_minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
