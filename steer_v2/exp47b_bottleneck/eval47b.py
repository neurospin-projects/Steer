"""Exp47 Step B evaluation of ONE checkpoint (plain, or conditional at R / U1 / U2 / C for Step C), at every channel noise level.
h~ = h + sigma_eval * eps (sigma_eval in {0, 0.25, 0.35}, same draws for every model); heads are read as head(h~), as in training. sigma_eval = 0 = clean.
probes      refitted at each level: linear (4 stacked train draws, C / 4, C chosen on val) and MLP (evalfast network; a new train draw every epoch, early stopping on
            val); accuracy = mean over 5 draws on held-out 3000 and test 200; bits = H - cross-entropy, floored at 0 (lower bound on what the decoder reads)
dependence  fresh InfoNCE critics (mon42 recipe) fitted on train, scored on held-out: AUC for u1|r2, u2|r1, u1|r1, u2|r2, h1|h2 (independent noise draws); RBF-HSIC ratio to its permutation null
geometry    effective rank, mean cosine to the mean direction (1 = collapse), dead dimensions;  retrieval r1 <-> r2 on held-out (instance R@1 / R@10, same-shape P@1)
Heads whose objective had zero weight are never evaluated.    python3 steer_v2/exp47b_bottleneck/eval47b.py --run <name> --out <dir>
"""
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp42_factorcl"), os.path.join(HERE, "..", "exp40_fast_club")]
import mon42 as M42                                               # noqa: E402
from common import load, trunk, head, mix, DATA                   # noqa: E402
from evalfast import hsic_rbf, lin_cka                                      # noqa: E402
from probe_encoders import Imgs, CS, N_TRAIN, N_TEST               # noqa: E402
from lib.paths import PHASES                                       # noqa: E402

SIG = (0.0, 0.25, 0.35); LAMS = M42.PTS; K_FIT, K_EP, K_TEST = 4, 12, 5; TESTS = ("heldout", "test")
FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}
DEP = (("u1", "r2"), ("u2", "r1"), ("u1", "r1"), ("u2", "r2"), ("h1", "h2"))


def score(clf, sc, Z, y):
    out = {}
    for t in TESTS:
        P = [clf.predict_proba(sc.transform(z)) for z in Z[t]]; ix = np.searchsorted(clf.classes_, y[t]); q = np.bincount(y[t]) / len(y[t]); q = q[q > 0]
        out[t] = float(np.mean([(p.argmax(1) == ix).mean() for p in P]))
        out[f"bits_{t}"] = float(max(0.0, -(q * np.log2(q)).sum() - np.mean([-np.log2(np.clip(p[np.arange(len(ix)), ix], 1e-12, 1)).mean() for p in P])))
    return out


def probe_job(kind, Z, y):
    with threadpool_limits(1):
        va = lambda c, s: np.mean([c.score(s.transform(z), y["val"]) for z in Z["val"]])      # noqa: E731
        K = min(K_FIT, len(Z["train"])); X = np.concatenate(list(Z["train"][:K])); sc = StandardScaler().fit(X); best = (-1, None)
        if kind == "linear":
            Xs, Y = sc.transform(X), np.tile(y["train"], K)
            for C in CS:
                c = LogisticRegression(C=C / K, max_iter=1000, random_state=42).fit(Xs, Y); v = va(c, sc)
                best = (v, c) if v > best[0] else best
            return score(best[1], sc, Z, y)
        c, wait = MLPClassifier(hidden_layer_sizes=(256,), random_state=0), 0
        for ep in range(200):
            c.partial_fit(sc.transform(Z["train"][ep % len(Z["train"])]), y["train"], classes=np.unique(y["train"])); v = va(c, sc)
            if v > best[0] + 1e-4:
                best, wait = (v, copy.deepcopy((c.coefs_, c.intercepts_))), 0
            else:
                wait += 1
                if wait > 10:
                    break
        c.coefs_, c.intercepts_ = best[1]
        return score(c, sc, Z, y)


def main():
    import eval47b as W                                            # workers import the module
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n-jobs", type=int, default=22)
    ap.add_argument("--sigmas", type=float, nargs="+", default=list(SIG), help="channel noise levels (Exp48: 0 only)")
    a = ap.parse_args(); dev, t0 = "cuda", time.time(); m, cfg = load(os.path.join(str(PHASES["exp29"].parent / "checkpoints"), a.run), "final", dev); act = cfg["active"]
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    lab = {f: {s: np.array([r[f] for r in rr]) for s, rr in split.items()} for f in ("R", "U1", "U2")}
    X = {s: [torch.cat(list(torch.utils.data.DataLoader(Imgs(DATA, rr, k), batch_size=250, num_workers=8))) for k in ("M1_path", "M2_path")] for s, rr in split.items()}
    reps = [r for r in FAC if (r[0] == "h" and ("R" in act or FAC[r] in act)) or (r[0] == "r" and "R" in act) or (r[0] == "u" and FAC[r] in act)]
    res = dict(run=a.run, arm=cfg["arm"], lam=cfg["lam"], loss_weight=cfg["loss_weight"], sigma=cfg["sigma"], seed=cfg["seed"], active=act, reps=reps, train_minutes=cfg.get("minutes"), points={})
    for pn, lam in (LAMS.items() if cfg["arm"] == "cond" else [(cfg["lam"], LAMS[cfg["lam"]])]):
        res["points"][pn] = {}
        with torch.no_grad():
            H = {s: [torch.cat([head(m[e], trunk(m[e], x[i:i + 500].to(dev)), *mix(lam)[k]) for i in range(0, len(x), 500)]) for k, (e, x) in enumerate(zip(("enc_m1", "enc_m2"), xs))]
                 for s, xs in X.items()}
        for sg in a.sigmas:
            gen = torch.Generator(dev).manual_seed(4748); Z = {r: {} for r in reps}
            with torch.no_grad():
                for s in ("train", "val", "test", "heldout"):
                    for d in range(1 if sg == 0 else K_EP if s == "train" else K_TEST):
                        for k in (0, 1):
                            h = H[s][k]; hn = h + sg * torch.randn(h.shape, device=dev, generator=gen)
                            for r in reps:
                                if r[1] == str(k + 1):
                                    Z[r].setdefault(s, []).append(hn if r[0] == "h" else m[f"proj_{r}"](hn))
            N = {r: {s: np.stack([z.cpu().numpy() for z in v]) for s, v in q.items()} for r, q in Z.items()}
            todo = [(r, f, k) for r in reps for f in ("R", FAC[r]) for k in ("linear", "mlp")]
            P = dict(zip(("|".join(t) for t in todo), Parallel(n_jobs=a.n_jobs, backend="loky")(delayed(W.probe_job)(k, N[r], lab[f]) for r, f, k in todo)))
            dep, geo, g2 = {}, {}, torch.Generator().manual_seed(0)
            for x, y in DEP:
                if x in reps and y in reps:
                    Yt, j = Z[y]["train"], min(1, len(Z[y]["heldout"]) - 1)          # y read from ANOTHER noise draw: two heads of one h~ share its noise
                    c = M42.fit(torch.cat(Z[x]["train"][:K_FIT]), torch.cat([Yt[(d + 1) % len(Yt)] for d in range(min(K_FIT, len(Yt)))]), 1000, 128, dev, 11)
                    dep[f"{x}|{y}"] = M42.crit_metrics(c, Z[x]["heldout"][0], Z[y]["heldout"][j], 128, g2, dev) | dict(hsic_ratio=hsic_rbf(N[x]["heldout"][0], N[y]["heldout"][j])["ratio"], cka=lin_cka(N[x]["heldout"][0], N[y]["heldout"][j]))
            for r in reps:
                z = Z[r]["heldout"][0]; geo[r] = dict(erank=M42.erank(z), dead=int((z.std(0) < 1e-4).sum()), norm=float(z.norm(dim=1).mean()),
                                                      mean_cos=float((torch.nn.functional.normalize(z, dim=1) @ torch.nn.functional.normalize(z.mean(0), dim=0)).mean()))
            ret = {}
            if "R" in act:
                S = Z["r1"]["heldout"][0] @ Z["r2"]["heldout"][0].T; y = torch.as_tensor(lab["R"]["heldout"], device=dev)
                for nm, Q in (("1to2", S), ("2to1", S.T)):
                    rk = (Q > Q.diagonal()[:, None]).sum(1); ret[nm] = dict(R1=float((rk < 1).float().mean()), R10=float((rk < 10).float().mean()), shapeP1=float((y[Q.argmax(1)] == y).float().mean()))
            res["points"][pn][f"{sg:g}"] = dict(probes=P, dependence=dep, geometry=geo, retrieval=ret)
            print(f"  {a.run} {pn} sigma_eval {sg} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    res["eval_minutes"] = (time.time() - t0) / 60; os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, a.run + ".json")
    json.dump(res, open(fp + ".tmp", "w")); os.replace(fp + ".tmp", fp); print("->", fp, flush=True)


if __name__ == "__main__":
    main()
