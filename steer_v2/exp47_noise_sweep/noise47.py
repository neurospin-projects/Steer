"""Experiment 47 (Step A of the diagnosis): noise sweep on ONE existing checkpoint. No training of the model.
Protocol: EXP47_protocol_noise_sweep_accessibility_of_wanted_vs_unwanted_factors.md

noise      z~ = z + s * eps, eps ~ N(0, I_d), s = rho * RMS||z||_train / sqrt(d): rho = expected noise norm / representation norm,
           so the per-dimension SNR is 1/rho^2 for every representation, whatever d and ||z|| (h: d = 512, heads: d = 256).
           Same eps (common random numbers) at every rho; independent across splits and draws.
probes     frozen: fitted on clean z, applied to z~ (linear = probe_encoders.probe, MLP = evalfast.mlp_probe recipe; rho = 0 reproduces evalfast)
           refit : fitted on z~ at the same rho. Linear: K_TRAIN stacked draws, C chosen on noisy val (C / K keeps the regularisation per image).
                   MLP: same network and optimiser, fresh noise every epoch, early stopping on noisy val (patience 10), best weights restored.
           Every accuracy is the mean over K_TEST noisy draws. bits = H(Y) - cross-entropy of the refitted probe, floored at 0 (decoder lower bound).
energy     between-class share of the centred variance, and centred share of ||z||^2 (what noise sensitivity mostly measures).
    python3 steer_v2/exp47_noise_sweep/noise47.py --run exp27_cond_d9600unifullexcl_s42 --out <dir>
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
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp40_fast_club")]
import evalfast as EF                                             # noqa: E402
from common import load, DATA                                      # noqa: E402
from probe_encoders import Imgs, CS, N_TRAIN, N_TEST               # noqa: E402
from lib.paths import PHASES                                       # noqa: E402

RHOS = (0.0, 0.4, 0.8, 1.2, 1.6, 2.4, 3.2, 4.8)                    # heads: sigma = rho / 16 -> 0.025 ... 0.30
REPS = {"r1": "U1", "u1": "U1", "h1": "U1", "r2": "U2", "u2": "U2", "h2": "U2"}   # unique factor present in that modality
K_TRAIN, K_TEST, TESTS = 4, 5, ("heldout", "test")
SEED = {"train": 1, "val": 2, "test": 3, "heldout": 4}


def noisy(Z, s, split, draw):
    if s == 0:
        return Z
    return Z + s * np.random.default_rng([47, SEED[split], draw]).standard_normal(Z.shape, dtype=np.float32)


def score(clf, sc, Z, y, s, bits=False):
    out = {}
    for t in TESTS:
        P = [clf.predict_proba(sc.transform(noisy(Z[t], s, t, d))) for d in range(K_TEST if s else 1)]
        out[t] = float(np.mean([(clf.classes_[p.argmax(1)] == y[t]).mean() for p in P]))
        if bits:
            q = np.bincount(y[t]) / len(y[t]); q = q[q > 0]; ix = np.searchsorted(clf.classes_, y[t])
            ce = np.mean([-np.log2(np.clip(p[np.arange(len(ix)), ix], 1e-12, 1)).mean() for p in P])
            out[f"bits_{t}"] = float(max(0.0, -(q * np.log2(q)).sum() - ce))
    return out


def val_acc(clf, sc, Z, y, s):
    return np.mean([clf.score(sc.transform(noisy(Z["val"], s, "val", d)), y["val"]) for d in range(K_TEST if s else 1)])


def fit_linear(Z, y, s):
    K = K_TRAIN if s else 1
    X = np.concatenate([noisy(Z["train"], s, "train", d) for d in range(K)]); Y = np.tile(y["train"], K)
    sc = StandardScaler().fit(X); Xs = sc.transform(X); best = None
    for C in CS:
        clf = LogisticRegression(C=C / K, max_iter=1000, random_state=42).fit(Xs, Y); v = val_acc(clf, sc, Z, y, s)
        if best is None or v > best[0]:
            best = (v, C, clf)
    return best[2], sc, best[1]


def fit_mlp_noisy(Z, y, s):
    cl = np.unique(y["train"]); sc = StandardScaler().fit(np.concatenate([noisy(Z["train"], s, "train", d) for d in range(K_TRAIN)]))
    clf = MLPClassifier(hidden_layer_sizes=(256,), random_state=0); best, wait = (-1, None), 0
    for ep in range(200):
        clf.partial_fit(sc.transform(noisy(Z["train"], s, "train", ep)), y["train"], classes=cl); v = val_acc(clf, sc, Z, y, s)
        if v > best[0] + 1e-4:
            best, wait = (v, copy.deepcopy((clf.coefs_, clf.intercepts_))), 0
        else:
            wait += 1
            if wait > 10:
                break
    clf.coefs_, clf.intercepts_ = best[1]
    return clf, sc, ep + 1


def fit_mlp_clean(Z, y):                                           # evalfast.mlp_probe
    sc = StandardScaler().fit(Z["train"])
    return MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, validation_fraction=0.1, max_iter=200,
                         random_state=0).fit(sc.transform(Z["train"]), y["train"]), sc


def job(kind, Z, y, sig):
    """frozen_*: all noise levels with one clean probe; refit_*: one noise level."""
    if kind == "frozen_linear":
        c, sc, _ = fit_linear(Z, y, 0.0); return [score(c, sc, Z, y, s) for s in sig]
    if kind == "frozen_mlp":
        c, sc = fit_mlp_clean(Z, y); return [score(c, sc, Z, y, s) for s in sig]
    c, sc, info = (fit_linear if kind == "refit_linear" else fit_mlp_noisy)(Z, y, sig)
    return score(c, sc, Z, y, sig, bits=True) | {"C" if kind == "refit_linear" else "epochs": info}


def job1(*args):                                                   # one BLAS thread per worker (joblib does not enforce it here)
    with threadpool_limits(1):
        return job(*args)


def energy(Z, y):
    mu = Z.mean(0); tot = ((Z - mu) ** 2).sum(1).mean()
    b = sum((y == c).mean() * ((Z[y == c].mean(0) - mu) ** 2).sum() for c in np.unique(y))
    return dict(between_share=float(b / tot), centred_share=float(tot / (Z ** 2).sum(1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-jobs", type=int, default=22); a = ap.parse_args(); t0 = time.time()
    import noise47 as W                                            # workers import the module instead of unpickling __main__
    m, cfg = load(os.path.join(str(PHASES["exp29"].parent / "checkpoints"), a.run), "final", a.device)
    for v in m.values():
        v.eval()
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    lab = {f: {s: np.array([r[f] for r in rr]) for s, rr in split.items()} for f in ("R", "U1", "U2")}
    X = {s: tuple(torch.cat(list(torch.utils.data.DataLoader(Imgs(DATA, rr, key), batch_size=250, num_workers=8))) for key in ("M1_path", "M2_path"))
         for s, rr in split.items()}
    fixed = cfg["arm"] == "off"                                    # plain encoder: identical at every preference, evaluated once
    res = dict(run=a.run, arm=cfg["arm"], seed=cfg.get("seed"), fixed=fixed, command=cfg.get("command"), rhos=RHOS, k_train=K_TRAIN, k_test=K_TEST, points={})
    for name, lam in ({"fixed": EF.FOUR["C"]} if fixed else EF.FOUR).items():
        Fe = EF.features(m, X, lam, a.device, False); P = dict(sigma={}, dim={}, rms={}, energy={}, acc={}); jobs, meta = [], []
        for rep, uf in REPS.items():
            Z = {s: Fe[s][rep].astype(np.float32) for s in Fe}; d = Z["train"].shape[1]; rms = float(np.sqrt((Z["train"] ** 2).sum(1).mean()))
            sig = [r * rms / d ** 0.5 for r in RHOS]; P["sigma"][rep], P["dim"][rep], P["rms"][rep] = sig, d, rms
            for f in ("R", uf):
                P["energy"][f"{rep}|{f}"] = energy(Z["heldout"], lab[f]["heldout"])
                for k in ("frozen_linear", "frozen_mlp"):
                    jobs.append(delayed(W.job1)(k, Z, lab[f], sig)); meta.append((rep, f, k, None))
                for k in ("refit_linear", "refit_mlp"):
                    for i, s in enumerate(sig):
                        jobs.append(delayed(W.job1)(k, Z, lab[f], s)); meta.append((rep, f, k, i))
        for (rep, f, k, i), o in zip(meta, Parallel(n_jobs=a.n_jobs, backend="loky", inner_max_num_threads=1)(jobs)):
            if i is None:
                P["acc"][f"{rep}|{f}|{k}"] = o
            else:
                P["acc"].setdefault(f"{rep}|{f}|{k}", [None] * len(RHOS))[i] = o
        res["points"][name] = P
        print(f"  {a.run} {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, f"{a.run}__noise.json"); res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(fp + ".tmp", "w")); os.replace(fp + ".tmp", fp); print("->", fp, flush=True)


if __name__ == "__main__":
    main()
