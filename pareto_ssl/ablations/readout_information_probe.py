#!/usr/bin/env python3
"""INFORMATION-level test of the preference coordinates, on the deployed readout.

The reviewer's objection to the existing evidence is that "the PID analysis
concerns downstream predictions, while accuracy changes with a fixed readout
show that encoder conditioning affects performance but do not directly establish
the intended information-level behavior."

This measures an information quantity, not an accuracy, on the representation
STEER actually deploys -- z(lambda), the adaptive `dim` readout:

    I_LB(z(lambda); Y) = H(Y) - CE_test        [bits]

CE_test is the held-out cross-entropy of a linear softmax decoder fit on the
FULL train split, with C selected on the validation split and never on test.
H(Y) - CE is a variational LOWER bound on I(z;Y): a rise is positive evidence
that the information is there, a fall is only evidence that a linear decoder
cannot reach it. Both directions are reported.

Full supervision is the right regime here, unlike for a fixed concat readout.
Under `dim` a zero coordinate DELETES its block from z, so the bound is not
ceiling-limited by construction -- the information really is absent, rather than
merely hard to find from one exemplar per class.

The encoder adapter is built at scale 1.0 (enc_alpha=None), i.e. exactly as
benchmark.py:_load_enc builds it, which is the configuration every reported
Trifeature number was computed with. See pipeline_audit.py part A.

Usage:
    python3 pareto_ssl/ablations/readout_information_probe.py \
        --out Output_local/reprobe_20261118_readout_information
"""
import argparse, csv, json, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from pareto_ssl.benchmark import _dim_split, _select_dims, simplex_grid  # noqa: E402
from pareto_ssl.ablations.encoder_information_probe import (             # noqa: E402
    conv_feats, load_images, load_run, reps_at)

TASKS = ["share", "unique1", "unique2"]
TNICE = {"share": "Shape", "unique1": "Deformation", "unique2": "Texture"}
C_GRID = (1e-2, 0.1, 1.0, 10.0)      # benchmark.py:_probe's grid


def readout_dim(blocks, p, proj_dim=256):
    n = _dim_split(p, proj_dim)
    parts = [_select_dims(b, k, "dim", key=(p, bi))
             for bi, (b, k) in enumerate(zip(blocks, n)) if k > 0]
    return F.normalize(torch.cat(parts, dim=-1), dim=-1).numpy()


def entropy_bits(y, n_class):
    p = np.bincount(np.asarray(y), minlength=n_class).astype(float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def fit(Ztr, ytr, Zva, yva, Zte, yte):
    """fit on TRAIN, select C on VAL, report on TEST. Returns acc, CE bits."""
    sc = StandardScaler()
    tr = sc.fit_transform(Ztr); va = sc.transform(Zva); te = sc.transform(Zte)
    best, bc = -1.0, C_GRID[0]
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=1000, random_state=42)
        clf.fit(tr, ytr)
        v = clf.score(va, yva)
        if v > best:
            best, bc = v, C
    clf = LogisticRegression(C=bc, max_iter=1000, random_state=42)
    clf.fit(tr, ytr)
    pr = np.clip(clf.predict_proba(te), 1e-12, 1.0)
    cls = list(clf.classes_)
    ce = -np.mean([math.log2(pr[i, cls.index(c)]) for i, c in enumerate(yte)])
    return float(clf.score(te, yte)), float(ce), bc, float(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="CoMM/data/tri15_corr00")
    ap.add_argument("--out", default="Output_local/reprobe_20261118_readout_information")
    ap.add_argument("--runs", default=",".join(
        f"reported_s{s}=pareto_ssl/results_corr_sweep/_parts/"
        f"corr00_simclr_simplex_enc_decomp_R_s{s}_lc05/simclr_simplex_enc_decomp_R"
        for s in (42, 43, 44, 45, 46)))
    ap.add_argument("--enc-alpha", default="none")
    ap.add_argument("--conv-bs", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = simplex_grid(5)
    _ea = None if a.enc_alpha.lower() == "none" else (
        "meta" if a.enc_alpha == "meta" else float(a.enc_alpha))

    images = {s: load_images(a.data, s, device) for s in ("train", "val", "test")}
    for s in images:
        print(f"[images] {s}: {images[s][0].shape[0]} pairs", flush=True)

    rows = []
    for spec in a.runs.split(","):
        lab, path = spec.split("=", 1)
        if not os.path.isdir(path):
            print(f"[skip] {path}", flush=True); continue
        t0 = time.time()
        enc1, enc2, pr1, pr2, pu1, pu2, enc_cond, tm = load_run(path, device,
                                                                enc_alpha=_ea)
        scale = float(enc1.classifier.scale) if enc_cond else 1.0
        feats, labs = {}, {}
        for sp in ("train", "val", "test"):
            X1, X2, yr, y1, y2 = images[sp]
            feats[sp] = conv_feats(enc1, enc2, X1, X2, enc_cond, batch_size=a.conv_bs)
            labs[sp] = {"share": yr, "unique1": y1, "unique2": y2}
        nc = {t: int(max(labs["train"][t].max(), labs["test"][t].max())) + 1
              for t in TASKS}
        H = {t: entropy_bits(labs["test"][t], nc[t]) for t in TASKS}
        for p in grid:
            Z = {}
            for sp in ("train", "val", "test"):
                f1, f2 = feats[sp]
                blocks = tuple(x.cpu() for x in
                               reps_at(p, f1, f2, enc1, enc2, pr1, pr2, pu1, pu2,
                                       enc_cond)[2:])
                Z[sp] = readout_dim(blocks, p)
            for t in TASKS:
                acc, ce, bc, va = fit(Z["train"], labs["train"][t],
                                      Z["val"], labs["val"][t],
                                      Z["test"], labs["test"][t])
                rows.append({"run": lab, "enc_adapter_scale": scale,
                             "lam_R": p[0], "lam_U1": p[1], "lam_U2": p[2],
                             "task": t, "n_class": nc[t],
                             "H_bits": round(H[t], 4),
                             "test_acc": round(acc, 6),
                             "test_ce_bits": round(ce, 6),
                             "mi_lb_bits": round(H[t] - ce, 6),
                             "best_C": bc, "val_acc": round(va, 6),
                             "n_train": int(Z["train"].shape[0]),
                             "readout_dim": int(Z["train"].shape[1])})
            print(f"  [{lab}] λ=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) "
                  + "  ".join(f"{TNICE[t]} I_LB="
                              f"{rows[-3+TASKS.index(t)]['mi_lb_bits']:.3f}b"
                              for t in TASKS), flush=True)
        print(f"[{lab}] scale={scale} {time.time()-t0:.0f}s", flush=True)

    pth = os.path.join(a.out, "readout_information.csv")
    with open(pth, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {pth}")


if __name__ == "__main__":
    main()
