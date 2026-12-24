"""Exp55 downstream engine. Nothing here knows about Trifeature: it reads frozen features, labels and a task description.
Linear probe: per-block L2 normalisation -> concatenation -> feature standardisation fitted on the labelled training rows only -> logistic regression (ridge for regression). All values of C are kept; choosing C and the preference is done afterwards from validation scores only.
norm = "unit" (primary, above) | "native" (blocks as the model returns them, then the same standardisation) | "unit_raw" (unit blocks, NO feature standardisation: small directions stay small)"""
import copy
import json
import os
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CS = (1e-2, 0.1, 1.0, 10.0); CS_RAW = (1.0, 10.0, 100.0, 1000.0); SPLITS = ("train", "val", "test", "heldout")
REPS = {"h1": ("h1",), "h2": ("h2",), "r1": ("r1",), "r2": ("r2",), "u1": ("u1",), "u2": ("u2",), "enc": ("h1", "h2"), "r1r2": ("r1", "r2"), "u1u2": ("u1", "u2"), "r1u1": ("r1", "u1"), "r2u2": ("r2", "u2"), "heads": ("r1", "u1", "r2", "u2"), "m1": ("m1",), "m2": ("m2",), "cat": ("cat",)}


def metric(name, y, p):
    if name == "accuracy":
        return float((y == p).mean())
    if name == "balanced_accuracy":
        return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))
    if name == "macro_f1":
        from sklearn.metrics import f1_score
        return float(f1_score(y, p, average="macro", zero_division=0))
    if name == "neg_mae":
        return -float(np.abs(y - p).mean())
    if name == "r2":
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
    raise ValueError(name)


def loss(kind, y, model, X):
    """tie-break only: cross-entropy (classification) or squared error (regression)"""
    if kind == "regression":
        return float(((model.predict(X) - y) ** 2).mean())
    P = np.clip(model.predict_proba(X), 1e-12, 1)
    if kind == "multilabel":
        P = np.clip(P, 1e-12, 1 - 1e-7); return float(-(y * np.log(P) + (1 - y) * np.log(1 - P)).mean())
    ix = np.searchsorted(model.classes_, y); ok = (ix < len(model.classes_)) & (model.classes_[np.minimum(ix, len(model.classes_) - 1)] == y)
    return float(-np.where(ok, np.log(P[np.arange(len(y)), np.minimum(ix, len(model.classes_) - 1)]), np.log(1e-12)).mean())


def features(folder, pref, rep, norm):
    B = [np.load(os.path.join(folder, f"{pref}__{b}.npy")) for b in REPS[rep]]
    return np.concatenate(B if norm == "native" else [z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12) for z in B], 1)


def order(y, seed, kind):
    """one ordering of the training rows: every prefix is nested in the longer ones and close to stratified (classification)"""
    g = np.random.default_rng(seed); perm = g.permutation(len(y))
    if kind != "multiclass":
        return perm
    rank, seen, tie = np.empty(len(y)), {}, g.permutation(int(y.max()) + 1)
    for i in perm:
        rank[i] = seen.get(y[i], 0); seen[y[i]] = rank[i] + 1
    return np.lexsort((tie[y], rank))


def subset(y, frac, seed, kind):
    return np.arange(len(y)) if frac >= 1 else np.sort(order(y, seed, kind)[:int(round(frac * len(y)))])


def fit(kind, c, X, y):
    if kind == "regression":
        return Ridge(alpha=1 / c).fit(X, y)
    q = LogisticRegression(C=c, max_iter=1000, random_state=42); return (OneVsRestClassifier(q) if kind == "multilabel" else q).fit(X, y)


def mlp(X, y, Xv, yv):
    c, wait, best = MLPClassifier(hidden_layer_sizes=(256,), random_state=0), 0, (-1, None)
    for _ in range(200):
        c.partial_fit(X, y, classes=np.unique(y)); v = c.score(Xv, yv)
        if v > best[0] + 1e-4:
            best, wait = (v, copy.deepcopy((c.coefs_, c.intercepts_))), 0
        else:
            wait += 1
            if wait > 10:
                break
    c.coefs_, c.intercepts_ = best[1]; return c


def cell(root, model, pref, rep, task, spec, frac=1.0, sub=0, norm="unit", probe="linear", cv=False):
    """one representation, task and labelled subset -> a list of rows, one per C. cv: score from 5-fold cross-validation inside the labelled subset (no validation labels at all)"""
    warnings.filterwarnings("ignore")
    with threadpool_limits(1):
        L = np.load(os.path.join(root, "labels.npz")); au = json.load(open(os.path.join(root, "features", model, "audit.json"))); e = au["split_edges"]; kind = spec["kind"]
        X = features(os.path.join(root, "features", model), pref, rep, norm); S = {s: X[e[i]:e[i + 1]] for i, s in enumerate(SPLITS)}; y = {s: L[f"{task}|{s}"] for s in SPLITS}
        ix = subset(y["train"], frac, sub, kind); A, ya = S["train"][ix], y["train"][ix]; sc = StandardScaler().fit(A) if norm != "unit_raw" else None; tr = (lambda z: z) if sc is None else sc.transform; T = {s: tr(S[s]) for s in SPLITS[1:]}; out = []
        base = dict(model=model, pref=pref, rep=rep, task=task, frac=frac, subset=sub, norm=norm, probe=probe, n_labelled=len(ix), dim=X.shape[1])
        for c in ((0.,) if probe == "mlp" else CS_RAW if norm == "unit_raw" else CS):
            q = mlp(tr(A), ya, T["val"], y["val"]) if probe == "mlp" else fit(kind, c, tr(A), ya); P = {s: q.predict(T[s]) for s in SPLITS[1:]}
            row = base | dict(C=c, val=metric(spec["metric"], y["val"], P["val"]), val_loss=loss(kind, y["val"], q, T["val"]), test=metric(spec["metric"], y["test"], P["test"]), heldout=metric(spec["metric"], y["heldout"], P["heldout"]))
            if cv:
                f = np.random.default_rng(1000 + sub).permutation(len(ix)) % 5; ps, ls = np.zeros_like(ya, dtype=float), []
                for k in range(5):
                    a, b = f != k, f == k; s2 = StandardScaler().fit(A[a]) if sc is not None else None; t2 = (lambda z: z) if s2 is None else s2.transform; q2 = fit(kind, c, t2(A[a]), ya[a]); ps[b] = q2.predict(t2(A[b])); ls.append(loss(kind, ya[b], q2, t2(A[b])))
                row |= dict(cv=metric(spec["metric"], ya, ps.astype(ya.dtype)), cv_loss=float(np.mean(ls)))
            out.append((row, np.concatenate([P["test"], P["heldout"]]).astype(np.uint8 if kind == "multiclass" else np.float32)))
        return out
