"""Experiment 34, Phase F (and the frozen-SSL half of Phase C) -- representation and information diagnostics.

For one (dataset, model, seed) and each evaluation point (conditional models: R, U1, U2 vertices, centroid, the three
mixed points; pinned specialists: their training preference; plain models: their single representation), on the
representations  h1, h2, h1+h2, r1, r2, R (=normalize((r1+r2)/2)), u1, u2, fused (= STEER V2 fixed concat(R, U1, U2)):
  per downstream task, full supervision, probe fit on TRAIN, C (linear) chosen on VALID, read once on TEST:
    linear probe  test acc, balanced acc, cross-entropy (bits), I(Y;Z) >= H(Y) - CE   (H from the training labels)
    MLP probe     one hidden layer (256, relu), early stopping on a 10 % split of TRAIN; same metrics
  geometry (test, 2000 fixed samples): within/between-class distance ratio per task, effective rank
  cross-modal retrieval r1 <-> r2 (top-1, recall@10 over 2000 test pairs, cosine)
  leakage: ridge R^2 u_i -> r_i and r_i -> u_i (fit on 5000 train rows, read on test), linear CKA(u_i, r_i)
  feature dump of the 2000 fixed test samples (npz) for the cross-model CKA of the analysis
These are probe-based LOWER bounds, not exact mutual information nor PID components. No adaptive read-out is used.

    python3 steer_v2/exp34_real_specialists/diagnostics34.py --dataset mosei_multitask --model B1_plain_R --seed 42 --out <dir>
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp33_real_world_audit"))
import common33 as C                                                    # noqa: E402
P = C.P
REPS = ("h1", "h2", "h1+h2", "r1", "r2", "R", "u1", "u2", "R+u1", "R+u2", "u1+u2", "R+r1", "R+r2", "fused")
N_FIX = 2000


def reps_of(hv, ht, B):
    comp = C.components(hv, ht, B)
    return {"h1": comp["raw_M1"], "h2": comp["raw_M2"], "h1+h2": comp["h1+h2"], "r1": comp["r1"], "r2": comp["r2"], "R": comp["R_fused"],
            "u1": comp["u1"], "u2": comp["u2"], "R+u1": comp["R+u1"], "R+u2": comp["R+u2"], "u1+u2": comp["u1+u2"],
            "R+r1": comp["R+r1"], "R+r2": comp["R+r2"], "fused": comp["fused_fixed"]}


def H_bits(y):
    p = np.bincount(y) / len(y); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def probe(Ztr, ytr, Zva, yva, Zte, yte):
    sc = StandardScaler().fit(Ztr); tr, va, te = sc.transform(Ztr), sc.transform(Zva), sc.transform(Zte)
    best = None
    for c in P._lr_grid():
        clf = LogisticRegression(C=c, max_iter=1000, random_state=42).fit(tr, ytr)
        s = float((clf.predict(va) == yva).mean())
        if best is None or s > best[0]:
            best = (s, c, clf)
    _, c, clf = best
    pt = clf.predict(te); pp = clf.predict_proba(te)
    ce = log_loss(yte, pp, labels=clf.classes_) / math.log(2)
    lin = dict(C=c, acc=100 * float((pt == yte).mean()), bacc=100 * balanced_accuracy_score(yte, pt), ce_bits=ce)
    mlp = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, validation_fraction=0.1, max_iter=200, random_state=42).fit(tr, ytr)
    pt2 = mlp.predict(te); ce2 = log_loss(yte, mlp.predict_proba(te), labels=mlp.classes_) / math.log(2)
    nl = dict(acc=100 * float((pt2 == yte).mean()), bacc=100 * balanced_accuracy_score(yte, pt2), ce_bits=ce2)
    return lin, nl


def class_ratio(Z, y):
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    D = 1 - Z @ Z.T; same = y[:, None] == y[None, :]; off = ~np.eye(len(y), dtype=bool)
    return float(D[same & off].mean() / max(D[~same].mean(), 1e-12))


def retrieval(A, B):
    A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True)
    S = A @ B.T; r = (S > np.diag(S)[:, None]).sum(1)
    return dict(top1=100 * float((r == 0).mean()), r10=100 * float((r < 10).mean()))


def leakage(X_tr, Y_tr, X_te, Y_te):
    m = Ridge(alpha=1.0).fit(X_tr, Y_tr); P_ = m.predict(X_te)
    return float(1 - ((Y_te - P_) ** 2).sum() / ((Y_te - Y_te.mean(0)) ** 2).sum())


def labels_for(ds, split, n_expected, task, y_from_loader):
    if ds != "mosei_multitask":
        return y_from_loader
    from pareto_ssl.multibench.mosei_multitask import MoseiMultitask, task_index
    if not hasattr(labels_for, "cache"):
        labels_for.cache = {}
    if split not in labels_for.cache:
        labels_for.cache[split] = MoseiMultitask(P._image_root(ds), split, modalities=P.MODALITIES, task=None).labels
    L = labels_for.cache[split]
    assert len(L) >= n_expected, f"label rows {len(L)} < feature rows {n_expected}"
    return (L[:n_expected, task_index(task)] > 0).astype(int)     # same row order as the probe loader (shuffle=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mosei_multitask", "avmnist", "humor"]); ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--max-train", type=int, default=None, help="SMOKE ONLY")
    a = ap.parse_args()
    reg = C.registry(a.dataset)
    if a.model not in reg:
        print(f"[missing] {a.model}"); return
    tmpl, _, family, kind = reg[a.model]
    d = tmpl.format(seed=a.seed)
    if not os.path.exists(os.path.join(d, "train_meta.json")):
        print(f"[missing checkpoint] {d}"); return
    t0 = time.time()
    M = C.load(d, a.dataset, a.device)
    if kind == "conditioned" and M["cond"]:
        points = {"R": C.VERTICES["R"], "U1": C.VERTICES["U1"], "U2": C.VERTICES["U2"], "C": C.CENTROID, **C.MIXED}
    else:
        points = {"pinned": C.pin(M) if kind in ("pinned", "pinned_centroid") else C.CENTROID}
    tasks = P.usable_tasks(a.dataset) if P.is_multitask_dataset(a.dataset) else ["-"]
    P._MT_TASK[0] = tasks[0] if a.dataset == "mosei_multitask" else None          # inputs are task-independent
    rng = np.random.default_rng(0)
    out = dict(dataset=a.dataset, model=a.model, seed=a.seed, kind=kind, ckpt=d, points={}, tasks=tasks)
    os.makedirs(a.out, exist_ok=True)
    dump = {}
    for pname, lam in points.items():
        F_, Y = {}, {}
        for sp in ("train", "valid", "test"):
            hv, ht, y = C.extract(M, a.dataset, sp, lam, a.device, max_n=a.max_train if sp == "train" else None)
            F_[sp] = reps_of(hv, ht, C.blocks(M, hv, ht, a.device)); Y[sp] = y
        n_te = len(Y["test"]); fix = np.sort(np.random.default_rng(1).choice(n_te, min(N_FIX, n_te), replace=False))
        tr_sub = np.random.default_rng(2).choice(len(Y["train"]), min(5000, len(Y["train"])), replace=False)
        jobs, keys = [], []
        for t in tasks:
            ytr = labels_for(a.dataset, "train", len(Y["train"]), t, Y["train"]).astype(int)
            yva = labels_for(a.dataset, "valid", len(Y["valid"]), t, Y["valid"]).astype(int)
            yte = labels_for(a.dataset, "test", n_te, t, Y["test"]).astype(int)
            for r in REPS:
                keys.append((t, r)); jobs.append(delayed(probe)(F_["train"][r], ytr, F_["valid"][r], yva, F_["test"][r], yte))
        res = Parallel(n_jobs=a.jobs)(jobs)
        P_ = {"probes": {}, "geometry": {}, "H_bits": {}}
        for (t, r), (lin, nl) in zip(keys, res):
            ytr = labels_for(a.dataset, "train", len(Y["train"]), t, Y["train"]).astype(int)
            h = H_bits(ytr); P_["H_bits"][t] = h
            lin["I_lb_bits"] = h - lin["ce_bits"]; nl["I_lb_bits"] = h - nl["ce_bits"]
            P_["probes"].setdefault(t, {})[r] = dict(linear=lin, mlp=nl)
        for t in tasks:
            yte = labels_for(a.dataset, "test", n_te, t, Y["test"]).astype(int)[fix]
            P_["geometry"][t] = {r: class_ratio(F_["test"][r][fix], yte) for r in REPS}
        P_["erank"] = {r: C.erank(F_["test"][r][fix])[0] for r in REPS}
        P_["retrieval_r1_r2"] = retrieval(F_["test"]["r1"][fix], F_["test"]["r2"][fix])
        P_["leakage_R2"] = {k: leakage(F_["train"][x][tr_sub], F_["train"][y_][tr_sub], F_["test"][x], F_["test"][y_])
                            for k, x, y_ in (("u1->r1", "u1", "r1"), ("r1->u1", "r1", "u1"), ("u2->r2", "u2", "r2"), ("r2->u2", "r2", "u2"))}
        P_["cka"] = {"u1~r1": C.lin_cka(F_["test"]["u1"][fix], F_["test"]["r1"][fix]), "u2~r2": C.lin_cka(F_["test"]["u2"][fix], F_["test"]["r2"][fix]),
                     "h1~h2": C.lin_cka(F_["test"]["h1"][fix], F_["test"]["h2"][fix])}
        P_["lam"] = list(lam); out["points"][pname] = P_
        for r in ("h1", "h2", "R", "u1", "u2", "fused"):
            dump[f"{pname}|{r}"] = F_["test"][r][fix].astype(np.float32)
        dump["fix_idx"] = fix
        print(f"  {a.dataset} {a.model} s{a.seed} point {pname} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    stem = os.path.join(a.out, f"{a.dataset}__{a.model}__s{a.seed}")
    np.savez_compressed(stem + "__features.npz", **dump)
    out["minutes"] = (time.time() - t0) / 60
    json.dump(out, open(stem + ".json", "w"))
    print("->", stem + ".json", flush=True)


if __name__ == "__main__":
    main()
