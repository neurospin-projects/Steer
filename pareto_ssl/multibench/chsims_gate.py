#!/usr/bin/env python
"""CH-SIMS gate: does each label behave the way the R / U_text / U_vision mapping assumes?

The mapping  T_R = M,  T_U1 = T,  T_U2 = V  is a hypothesis. CH-SIMS annotates text-only
and vision-only sentiment separately, but a text-only ANNOTATION need not be text-only
PREDICTABLE: annotators' vision labels could still be largely recoverable from text, and
the multimodal label could be dominated by one modality. So before any PRISM training,
probe every label from each modality alone and from both:

    T(y) text features only     V(y) vision features only     TV(y) both

and read off the structure:

    shared / R    : T and V both clearly above chance
    U_text        : T >> V
    U_vision      : V >> T

A is included as a control: audio is not an input here, so y_A should be the weakest.

Protocol is standard linear evaluation (fit on train, choose C on valid, report test once),
because CH-SIMS valid is small enough that the historical fit-on-valid probe would be
unreliable (see memory: project_probe_fit_protocol). Sequences are mean-pooled over their
recorded length; nothing is trained, so this isolates what the PRE-EXTRACTED features carry.

Usage
  python pareto_ssl/multibench/chsims_gate.py --data data/multibench/chsims/unaligned_39.pkl
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# run as a script from the repo root, like probe.py / task_lambda_probe.py
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pareto_ssl.multibench import chsims  # noqa: E402

CS = (0.001, 0.01, 0.1, 1.0, 10.0)


def pooled(path, split):
    ds = chsims.CHSIMS(path, split)
    V = np.stack([ds._mods(i)[0].mean(0) for i in range(len(ds))])
    T = np.stack([ds._mods(i)[1].mean(0) for i in range(len(ds))])
    return V, T, ds.labels


def probe(Xtr, ytr, Xva, yva, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = (-1.0, None)
    for c in CS:
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
        s = balanced_accuracy_score(yva, clf.predict(Xva))
        if s > best[0]:
            best = (s, clf)
    clf = best[1]
    return dict(val_bacc=100 * best[0],
                test_bacc=100 * balanced_accuracy_score(yte, clf.predict(Xte)),
                test_auc=100 * roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]),
                C=float(clf.C))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--margin", type=float, default=5.0,
                    help="balanced-accuracy points by which one modality must beat the "
                         "other to call a label modality-unique")
    ap.add_argument("--drop_neutral", action="store_true",
                    help="per label, drop clips whose value is exactly 0 (neutral) from train, "
                         "valid AND test, so positive vs negative is a clean sentiment split "
                         "instead of positive vs (negative + neutral)")
    ap.add_argument("--text_dim", type=int, default=None,
                    help="PCA the pooled TEXT features to this many dims (fit on train)")
    ap.add_argument("--both_dim", type=int, default=None,
                    help="PCA BOTH modalities to this many dims (fit on train) -- equalises "
                         "capacity, so a text lean cannot come from BERT simply having more "
                         "usable directions than OpenFace")
    ap.add_argument("--out", default="chsims_gate.json")
    a = ap.parse_args()

    sizes = chsims.check_file(a.data)
    print(f"CH-SIMS {sizes}  (verified split names, label keys and feature dims)")
    V, T, Y = {}, {}, {}
    for sp in ("train", "valid", "test"):
        V[sp], T[sp], Y[sp] = pooled(a.data, sp)

    def _pca(D, k):
        sc = StandardScaler().fit(D["train"]); pc = PCA(k, random_state=0).fit(sc.transform(D["train"]))
        ev = pc.explained_variance_ratio_.sum()
        return {sp: pc.transform(sc.transform(D[sp])) for sp in D}, ev
    if a.both_dim:
        T, evt = _pca(T, a.both_dim); V, evv = _pca(V, a.both_dim)
        print(f"PCA both -> {a.both_dim} dims (train-fit): text keeps {100*evt:.0f}% var, "
              f"vision keeps {100*evv:.0f}% var")
    elif a.text_dim:
        T, evt = _pca(T, a.text_dim)
        print(f"PCA text -> {a.text_dim} dims (vision stays {V['train'].shape[1]}): "
              f"text keeps {100*evt:.0f}% var")
    if a.drop_neutral:
        print("dropping neutral (label == 0) clips per label, in every split")

    print(f"\nlabel balance (positive = value > 0; zero-included):")
    for j, n in enumerate(chsims.LABEL_NAMES):
        print(f"  {n}: train pos {100*(Y['train'][:, j] > 0).mean():.0f}%  "
              f"zero {100*(Y['train'][:, j] == 0).mean():.0f}%")

    res = {}
    print(f"\n{'label':6s} {'T (text)':>10s} {'V (vision)':>11s} {'TV (both)':>10s} {'T-V':>7s}   reading")
    print("-" * 70)
    for j, n in enumerate(chsims.LABEL_NAMES):
        keep = {s: (Y[s][:, j] != 0) if a.drop_neutral else np.ones(len(Y[s]), bool)
                for s in ("train", "valid", "test")}
        ytr, yva, yte = ((Y[s][keep[s], j] > 0).astype(int) for s in ("train", "valid", "test"))
        r = {"n_kept": {s: int(keep[s].sum()) for s in keep},
             "pos_rate_test": float(yte.mean())}
        for mod, pick in (("T", lambda s: T[s][keep[s]]), ("V", lambda s: V[s][keep[s]]),
                          ("TV", lambda s: np.concatenate([T[s], V[s]], 1)[keep[s]])):
            r[mod] = probe(pick("train"), ytr, pick("valid"), yva, pick("test"), yte)
        t, v, tv = (r[m]["test_bacc"] for m in ("T", "V", "TV"))
        gap = t - v
        if max(t, v) < 55:
            reading = "weak from both (control-like)"
        elif abs(gap) < a.margin:
            reading = "R (shared)"
        else:
            reading = "U_text" if gap > 0 else "U_vision"
        r["reading"] = reading
        res[n] = r
        print(f"{n:6s} {t:10.2f} {v:11.2f} {tv:10.2f} {gap:+7.2f}   {reading}")

    want = {"M": "R (shared)", "T": "U_text", "V": "U_vision"}
    ok = {k: res[k]["reading"] == w for k, w in want.items()}
    print(f"\nhypothesised mapping  M->R, T->U_text, V->U_vision : "
          + ", ".join(f"{k} {'✓' if v else '✗ (' + res[k]['reading'] + ')'}" for k, v in ok.items()))
    print("GATE " + ("PASSED" if all(ok.values()) else "NOT passed as hypothesised -- "
                     "inspect the readings before assigning labels to simplex vertices"))
    json.dump(dict(sizes=sizes, margin=a.margin, drop_neutral=a.drop_neutral,
                   text_dim=a.text_dim, both_dim=a.both_dim, results=res, mapping_ok=ok),
              open(a.out, "w"), indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
