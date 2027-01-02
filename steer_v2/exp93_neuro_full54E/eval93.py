"""Exp93: evaluation without leakage, the same for every method.  Linear probes on standardised values: ridge regression, for sex and prematurity ridge on classes with equal total weight.
hcp, abcd   nested: everything (standardisation, confound coefficients, regularisation, preference) is estimated inside each outer training set; inner scores are leave-one-out predictions in closed form (leave-one-family-out is not needed for cognition: unrelated subjects)
            cognition: official outer folds of unrelated subjects, 10 folds x 5 repeats, age and sex removed from the score.  Isomap: 10 folds x 5, families together.  Prematurity: 5 folds x 10, stratified, families together; age, sex, income, site removed from the features
ukb         sex, age: probe on the training subjects, regularisation and preference on the 5,000 validation subjects, score on the 7,000 test subjects. Adjusted version: age and site removed for sex, sex and site for age
Output per model and task: inner[outer fold, preference], and out-of-fold predictions of every preference, so that any selection rule and any resampling of subjects can be applied afterwards (an93.py)
    python3 eval93.py --emb <folder> --out <folder> --tasks cognition isomap prematurity --reps heads4 ..."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); sys.path.insert(0, os.environ.get("STEER_NEURO_CODE") or os.path.join(ROOT, "steer_neuro"))
import probe_external_tasks as V                                    # noqa: E402

REPS = dict(heads4=("r1", "u1", "r2", "u2"), h12=("h1", "h2"), h1=("h1",), h2=("h2",), r1=("r1",), r2=("r2",), u1=("u1",), u2=("u2",), r12=("r1", "r2"), u12=("u1", "u2"), m1=("r1", "u1"), m2=("r2", "u2"), cat=("cat",)); ALPHA = torch.logspace(-1, 6, 22, dtype=torch.float64); dev = "cuda" if torch.cuda.is_available() else "cpu"
UKB = "/neurospin/dico/data/deep_folding/current/datasets/UkBioBank/participants_sex_age_site_502356-subjects.csv"


def group_folds(g, k, rng, y=None):
    """k folds, groups together; if y is binary, groups with a positive subject are spread evenly"""
    u, i = np.unique(g, return_inverse=True); f = np.empty(len(u), int); pos = np.zeros(len(u), bool)
    if y is not None: np.logical_or.at(pos, i, y > 0)      # noqa: E701
    for s in (pos, ~pos):
        w = rng.permutation(np.where(s)[0]); f[w] = (np.arange(len(w)) + rng.integers(k)) % k
    return f[i]


def task_data(task, subjects):
    """-> rows of the embedding file, y (n, targets), confounds of y, confounds of X, list of fold assignments (one per repeat)"""
    sub = pd.DataFrame(dict(Subject=subjects.astype(str), row=np.arange(len(subjects)))); rng = np.random.default_rng(0)
    if task == "cognition":
        meta, seeds = V._hcp_cog_meta(); d = sub.merge(meta, on="Subject"); F = []
        for s in seeds[:5]: m = {q: j for j, t in enumerate(s) for q in t}; F.append(np.array([m[q] for q in d.Subject]))      # noqa: E701,E702
        return d.row.values, d[[V.COG_BEHAVIOR]].values.astype(float), d[["age", "sex"]].values.astype(float), None, F
    if task == "isomap":
        L = pd.read_csv(V.ISOMAP_LABELS["left"]); L["Subject"] = L["Subject"].astype(str); t = [c for c in L if c.startswith("Isomap_central_left_dim")]; r = lambda p: {q.strip().strip('"') for q in open(p) if q.strip()}; pop = r(V.ISOMAP_TRAIN_VAL_SPLIT["left"]) | r(V.ISOMAP_TEST_SPLIT["left"])      # noqa: E731
        fam = pd.read_csv(V.COG_RESTRICTED, usecols=["Subject", "Family_ID"]).astype(str); d = sub.merge(L[["Subject"] + t], on="Subject"); d = d[d.Subject.isin(pop)].merge(fam, on="Subject", how="left"); g = d.Family_ID.fillna(d.Subject).values
        return d.row.values, d[t].values.astype(float), None, None, [group_folds(g, 10, rng) for _ in range(5)]
    L = pd.read_csv(V.PREMATURITY_LABELS); L["Subject"] = L.src_subject_id.str.replace("_", ""); c = V._prematurity_confounds(); fam = pd.read_csv(V.PREMATURITY_CONFOUNDS, usecols=["src_subject_id_clean", "rel_family_id", "site_id_l"], low_memory=False)
    d = sub.merge(L, on="Subject"); d = d[d.prem_class.isin(["28-32", ">=37"])].merge(c, left_on="Subject", right_on="src_subject_id_clean").merge(fam, on="src_subject_id_clean").drop_duplicates("Subject"); y = (d.prem_class == "28-32").values.astype(float); g = np.where(d.rel_family_id.isna(), d.Subject, d.site_id_l.astype(str) + "_" + d.rel_family_id.astype(str))
    cf = d[["scan_age", "income_continuous", "missing_income", "sex"] + [q for q in d if q.startswith("site") and q != "site_id_l"]].astype(float).values
    return d.row.values, y[:, None], None, cf, [group_folds(g, 5, rng, y) for _ in range(10)]


def auc(s, y):
    """s (..., n), y (n) in {0, 1}"""
    r = s.argsort(-1).argsort(-1).double() + 1; p = y > 0; n1 = p.sum(); return (r[..., p].sum(-1) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def corr(a, b): a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True); return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-12)      # noqa: E704


def ridge(X, y, Xt, w, valid=None):
    """X (P, n, d), y (n, t), Xt (P, m, d), weights w (n) with mean 1. -> inner predictions for every alpha: leave-one-out, or on valid (P, v, d); predictions on Xt: (P, alpha, t, rows)"""
    W = w / w.sum(); mu = (X * W[None, :, None]).sum(1, keepdim=True); sd = ((X - mu) ** 2 * W[None, :, None]).sum(1, keepdim=True).sqrt().clamp(min=1e-8); X, Xt = (X - mu) / sd, (Xt - mu) / sd; my = (y * W[:, None]).sum(0); q = w.sqrt()[None, :, None]; A = X * q; b = (y - my)[None] * q
    lam, U = torch.linalg.eigh(A.transpose(1, 2) @ A); lam = lam.clamp(min=0); Z = X @ U; c = U.transpose(1, 2) @ (A.transpose(1, 2) @ b); a = ALPHA.to(X.device); den = 1 / (lam[:, None] + a[None, :, None]); pr = lambda Q: torch.einsum("pnd,pad,pdt->patn", Q, den, c) + my[None, None, :, None]      # noqa: E731
    if valid is None: h = torch.einsum("pnd,pad->pan", Z ** 2, den) * w + W; f = pr(Z); yy = y.T[None, None]; inner = yy - (yy - f) / (1 - h[:, :, None]).clamp(min=1e-6)      # noqa: E701,E702
    else: inner = pr(((valid - mu) / sd) @ U)      # noqa: E701
    return inner, pr(Xt @ U)


def fit(task, X, y, cy, cx, folds):
    """X (P, n, d) -> inner (repeat, fold, P), predictions (repeat, P, targets, n), outer targets (repeat, targets, n: confounds removed fold by fold)"""
    P, n = X.shape[:2]; K = max(int(f.max()) for f in folds) + 1; I, O, Y = np.zeros((len(folds), K, P)), np.zeros((len(folds), P, y.shape[1], n), np.float32), np.zeros((len(folds), y.shape[1], n), np.float32); y = torch.as_tensor(y, device=dev, dtype=torch.float64); one = lambda c: torch.cat([torch.ones(len(c), 1, device=dev, dtype=torch.float64), c], 1)      # noqa: E731
    for r, f in enumerate(folds):
        for k in range(K):
            tr, te = (torch.as_tensor(np.where(q)[0], device=dev) for q in (f != k, f == k)); Xa, Xb, ya, yb = X[:, tr].double(), X[:, te].double(), y[tr], y[te]; w = torch.ones(len(tr), device=dev, dtype=torch.float64)
            if cy is not None: c = torch.as_tensor(cy, device=dev, dtype=torch.float64); B = torch.linalg.lstsq(one(c[tr]), ya).solution; ya, yb = ya - one(c[tr]) @ B, yb - one(c[te]) @ B      # noqa: E701,E702
            if cx is not None:
                c = torch.as_tensor(cx, device=dev, dtype=torch.float64); med = torch.nanmedian(c[tr], 0).values; c = torch.where(c.isnan(), med, c); ca, cb = one(c[tr]), one(c[te]); pin = torch.linalg.pinv(ca); Xb = Xb - cb @ (pin @ Xa); Xa = Xa - ca @ (pin @ Xa)
            if task == "prematurity": p = ya[:, 0] > 0; w = torch.where(p, len(p) / (2 * p.sum()), len(p) / (2 * (~p).sum())).double()      # noqa: E701,E702
            inner, out = ridge(Xa, ya, Xb, w); s = auc(inner[:, :, 0], ya[:, 0]) if task == "prematurity" else corr(inner, ya.T[None, None]).mean(-1); b = s.argmax(1); I[r, k] = s.max(1).values.cpu(); i = te.cpu().numpy(); O[r][:, :, i] = out[torch.arange(P), b].cpu(); Y[r][:, i] = yb.T.cpu()
    return I, O, Y


def score(task, O, Y, folds):
    """O (repeat, targets, n) for one preference choice -> score averaged over repeats. Cognition: mean r over outer folds (as V1). Others: pooled over the folds of a repeat"""
    s = []
    for o, y, f in zip(O, Y, folds):
        if task == "prematurity": s.append(float(auc(torch.as_tensor(o[0]), torch.as_tensor(y[0]))))      # noqa: E701
        elif task == "cognition": s.append(np.mean([np.corrcoef(o[0][f == k], y[0][f == k])[0, 1] for k in range(f.max() + 1)]))      # noqa: E701
        else: s.append(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(o, y)]))      # noqa: E701
    return float(np.mean(s))


def ukb(z, rep, split):
    L = pd.read_csv(UKB, dtype={"participant_id": str}); L["Subject"] = L.participant_id.str.replace("sub-", ""); d = pd.DataFrame(dict(Subject=z["subject"].astype(str), row=np.arange(len(z["subject"])))).merge(L, on="Subject").dropna(subset=["Sex", "Ageattendedimaging"]); sp = json.load(open(split)); b = lambda q: {str(s).replace("sub-", "") for s in q}; te, va = b(sp["test"]), b(sp["val"])      # noqa: E731
    part = np.where(d.Subject.isin(te), 2, np.where(d.Subject.isin(va), 1, 0)); sex, age = d.Sex.astype(float).values, d.Ageattendedimaging.astype(float).values; site = pd.get_dummies(d.ImagingName.fillna("none")).values.astype(float)[:, 1:]; X = np.concatenate([z[q][:, d.row.values] for q in REPS[rep]], -1); R = {}; i0, i1, i2 = (np.where(part == q)[0] for q in (0, 1, 2)); t = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float64)      # noqa: E731
    for task, y, c in (("sex", sex, np.c_[age, site]), ("age", age, np.c_[sex, site])):
        for adj in (False, True):
            I, O = [], []
            for p in range(len(X)):
                A, B, D = (t(X[p][i]) for i in (i0, i1, i2)); ya, yb = t(y[i0]), t(y[i1])
                if adj:
                    C = [torch.cat([torch.ones(len(i), 1, device=dev, dtype=torch.float64), t(c[i])], 1) for i in (i0, i1, i2)]; pin = torch.linalg.pinv(C[0]); G = pin @ A; A, B, D = A - C[0] @ G, B - C[1] @ G, D - C[2] @ G
                w = torch.where(ya > 0, len(ya) / (2 * (ya > 0).sum()), len(ya) / (2 * (ya <= 0).sum())).double() if task == "sex" else torch.ones(len(ya), device=dev, dtype=torch.float64); inner, out = ridge(A[None], ya[:, None], D[None], w, B[None]); s = (auc if task == "sex" else corr)(inner[0, :, 0], yb); I.append(float(s.max())); O.append(out[0, s.argmax(), 0].cpu().numpy().astype(np.float32))
            R[task + ("_adjusted" if adj else "")] = (np.array(I), np.stack(O), y[i2].astype(np.float32))
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--emb", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tasks", nargs="+", default=["cognition", "isomap", "prematurity"]); ap.add_argument("--reps", nargs="+", default=list(REPS)); ap.add_argument("--split", default=os.path.join(ROOT, "icml_outputs", "exp93", "split_ukb.json")); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for e in a.emb:
        name = os.path.basename(e.rstrip("/"))
        for task in a.tasks:
            f = os.path.join(e, dict(cognition="hcp", isomap="hcp", prematurity="abcd", ukb="ukb")[task] + ".npz"); z = np.load(f)
            if task != "ukb": rows, y, cy, cx, folds = task_data(task, z["subject"])      # noqa: E701
            for rep in a.reps:
                g = os.path.join(a.out, f"{name}__{task}__{rep}.npz")
                if os.path.exists(g) or not all(q in z for q in REPS[rep]): continue      # noqa: E701
                if task == "ukb":
                    R = ukb(z, rep, a.split); np.savez(g, **{f"{t}/{n}": v for t, q in R.items() for n, v in zip(("inner", "pred", "y"), q)}); print(name, rep, {t: round(float((auc if t[:3] == "sex" else corr)(torch.as_tensor(q[1][q[0].argmax()]), torch.as_tensor(q[2]))), 3) for t, q in R.items()}, flush=True); continue
                X = torch.as_tensor(np.concatenate([z[q][:, rows] for q in REPS[rep]], -1), device=dev); I, O, Y = fit(task, X, y, cy, cx, folds); S = [score(task, O[:, p], Y, folds) for p in range(len(X))]; np.savez(g, inner=I, pred=O.astype(np.float32), y=Y, folds=np.stack(folds), scores=np.array(S), lam=z["lam"] if len(X) == len(z["lam"]) else np.array(["centroid"]))
                b = I.argmax(-1); own = np.zeros_like(O[:, 0])
                for r, fo in enumerate(folds):
                    for k in range(I.shape[1]): own[r][:, fo == k] = O[r, b[r, k]][:, fo == k]      # noqa: E701
                print(name, task, rep, "n", len(rows), "nested score", round(score(task, own, Y, folds), 3), "| best grid point", round(max(S), 3), flush=True)
