#!/usr/bin/env python
"""
Encoder sufficiency — is the information the simplex wants to select even there?
================================================================================

Probes the ENCODER outputs h_v, h_t *before* any projection head, and answers
three questions per dataset:

  1. effective rank of each modality's representation  (participation ratio)
  2. CKA(h_v, h_t) — how much the two streams already overlap
  3. per-modality AUC, concat AUC, and RESIDUALISED AUC:
        vision ⊥ text : regress text out of vision, then probe
        text ⊥ vision : regress vision out of text, then probe

Reading the output
------------------
  concat ≈ max(single)        -> the second modality adds nothing; a preference
                                 coordinate pointing at it has nothing to select
  vision ⊥ text ≈ chance      -> no vision-unique information exists at all
  low effective rank          -> capacity is NOT the binding constraint

Reference (MOSEI, simplex6h, seed 42) — the run this script was first written for:
    eff_rank 14.87 / 10.56 of 40 ; CKA 0.148
    vision 63.85  text 74.57  concat 74.56  vis⊥txt 54.03  txt⊥vis 69.69

Usage
-----
    python -m pareto_ssl.multibench.encoder_sufficiency \\
        --enc_dir  $SCRATCH/Output/multibench/mosei/approach4/<run> \\
        --dataset  mosei --approach 4 \\
        --save_json $SCRATCH/Output/encsuff_<tag>.json

NOTE ON SCALING: residual features are near-zero by construction. StandardScaler
would rescale them to unit variance and manufacture signal from numerical noise —
an earlier version of this script reported AUC 100 where 50 was correct. Residual
probes therefore run with scale=False. Do not "fix" this.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pareto_ssl.multibench.probe import (          # noqa: E402
    _load_models, _extract_backbone, _pref_endpoints, linear_cka,
    ENC_DIM_XFMR, DEFAULT_PROJ_DIM,
)
from pareto_ssl.multibench.mosei_multitask import (  # noqa: E402
    is_multitask_dataset, USABLE_TASKS, mt_probe_loader,
)

LR_CS = [0.001, 0.01, 0.1, 1.0, 10.0]


def eff_rank(H: np.ndarray) -> float:
    """Participation ratio (Σλ)² / Σλ² of the covariance eigenvalues.

    A soft count of how many directions the representation actually uses. Equals
    d for an isotropic representation and 1 for a rank-one one.
    """
    H = H - H.mean(0, keepdims=True)
    ev = np.linalg.eigvalsh(np.cov(H, rowvar=False))
    ev = np.clip(ev, 0, None)
    s1, s2 = ev.sum(), (ev ** 2).sum()
    return float(s1 * s1 / s2) if s2 > 0 else 0.0


def auc_cv(X: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 42,
           scale: bool = True) -> float:
    """Cross-validated ROC-AUC of a linear probe, in percent.

    scale=False for residualised features — see the module docstring.
    """
    y = np.asarray(y).reshape(-1)
    if len(np.unique(y)) < 2:
        return float("nan")
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    out = []
    for tr, te in skf.split(X, y):
        Xtr, Xte = X[tr], X[te]
        if scale:
            sc = StandardScaler().fit(Xtr)
            Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        best, best_v = None, -1.0
        for C in LR_CS:
            clf = LogisticRegression(C=C, max_iter=2000, random_state=seed)
            clf.fit(Xtr, y[tr])
            v = clf.score(Xtr, y[tr])
            if v > best_v:
                best_v, best = v, clf
        out.append(roc_auc_score(y[te], best.decision_function(Xte)))
    return float(np.mean(out) * 100)


def residualise(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return A with the linear span of B projected out (least squares)."""
    Ac = A - A.mean(0, keepdims=True)
    Bc = B - B.mean(0, keepdims=True)
    W, *_ = np.linalg.lstsq(Bc, Ac, rcond=None)
    return Ac - Bc @ W


def binarise(y: np.ndarray) -> np.ndarray:
    """Two-class target. Continuous sentiment -> sign; already-discrete -> unchanged."""
    y = np.asarray(y).reshape(-1)
    u = np.unique(y)
    return y.astype(int) if len(u) <= 2 else (y > 0).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc_dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--approach", type=int, default=4)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--enc_dim", type=int, default=ENC_DIM_XFMR)
    ap.add_argument("--proj_dim", type=int, default=DEFAULT_PROJ_DIM)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save_json", default=None)
    args = ap.parse_args()

    meta_path = os.path.join(args.enc_dir, "train_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    film_mode = meta.get("film_mode", "none")

    print(f"  enc_dir  : {args.enc_dir}")
    print(f"  dataset  : {args.dataset}   approach {args.approach}   film {film_mode}")

    models = _load_models(args.enc_dir, args.approach, args.dataset,
                          args.enc_dim, args.proj_dim, args.device,
                          film_mode=film_mode)
    enc_v, enc_t = models[0], models[1]
    enc_v.eval(); enc_t.eval()

    # λ-conditioned encoders need a preference; use the redundancy endpoint so the
    # measurement is of the encoder's own content, not of one extreme head mixture.
    lam = None
    if film_mode not in ("none", ""):
        try:
            lam = _pref_endpoints(film_mode)[1]
        except Exception:
            lam = None

    with torch.no_grad():
        h_v, h_t, y = _extract_backbone(enc_v, enc_t, args.dataset, args.split,
                                        args.batch_size, args.device, lam=lam)
    Hv, Ht = h_v.numpy(), h_t.numpy()
    print(f"  h_vision {Hv.shape}   h_text {Ht.shape}")

    res = {
        "enc_dir": args.enc_dir,
        "dataset": args.dataset,
        "approach": args.approach,
        "film_mode": film_mode,
        "split": args.split,
        "lam": (list(lam) if isinstance(lam, tuple) else lam),
        "eff_rank_vision": eff_rank(Hv),
        "eff_rank_text": eff_rank(Ht),
        "enc_width": int(Hv.shape[1]),
        "cka_hv_ht": linear_cka(Hv, Ht),
        "rows": [],
    }
    print(f"  eff_rank vision {res['eff_rank_vision']:.2f} / {Hv.shape[1]}"
          f"   text {res['eff_rank_text']:.2f} / {Ht.shape[1]}")
    print(f"  CKA(h_v, h_t) = {res['cka_hv_ht']:.4f}")

    # residualise ONCE — independent of the target
    Rv = residualise(Hv, Ht)   # vision with text removed
    Rt = residualise(Ht, Hv)   # text with vision removed

    if is_multitask_dataset(args.dataset):
        tasks = list(USABLE_TASKS)
    else:
        tasks = [args.dataset]

    print(f"\n  {'task':16s}{'vision':>9s}{'text':>9s}{'concat':>9s}"
          f"{'vis⊥txt':>10s}{'txt⊥vis':>10s}{'majority':>10s}")
    for task in tasks:
        if is_multitask_dataset(args.dataset) and len(tasks) > 1:
            ldr = mt_probe_loader(os.environ.get("MB_IMAGE_ROOT", ""), args.split,
                                  args.batch_size, task=task, modalities=(0, 1))
            yy = np.concatenate([b[1].numpy().reshape(-1) for b in ldr])
        else:
            yy = y
        yb = binarise(yy)
        if len(yb) != len(Hv):
            print(f"  {task:16s}  SKIP (label length {len(yb)} != features {len(Hv)})")
            continue
        maj = 100.0 * max(np.mean(yb), 1 - np.mean(yb))
        row = {
            "task": task,
            "vision": auc_cv(Hv, yb),
            "text": auc_cv(Ht, yb),
            "concat": auc_cv(np.hstack([Hv, Ht]), yb),
            "vision⊥text": auc_cv(Rv, yb, scale=False),
            "text⊥vision": auc_cv(Rt, yb, scale=False),
            "majority_pct": maj,
        }
        res["rows"].append(row)
        print(f"  {task:16s}{row['vision']:9.2f}{row['text']:9.2f}{row['concat']:9.2f}"
              f"{row['vision⊥text']:10.2f}{row['text⊥vision']:10.2f}{maj:10.2f}")

    # the screening statistic: does the label use more than one modality?
    for row in res["rows"]:
        gap = row["concat"] - max(row["vision"], row["text"])
        row["concat_minus_best_single"] = gap
        verdict = ("DEGENERATE — second modality adds nothing" if gap < 0.5
                   else "BIMODAL — both modalities contribute")
        row["verdict"] = verdict
        print(f"\n  [{row['task']}] concat − best single = {gap:+.2f}   {verdict}")

    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"\n  wrote {args.save_json}")


if __name__ == "__main__":
    main()
