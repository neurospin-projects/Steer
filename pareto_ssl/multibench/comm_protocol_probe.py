#!/usr/bin/env python3
"""Score our frozen checkpoints with CoMM's OWN linear-probing protocol.

WHY THIS EXISTS
---------------
Our reported MultiBench numbers use the `matched` protocol: logistic probe fitted
on the VALIDATION split, C selected from a 4-value grid {1e-2, 0.1, 1, 10} on
standardised features, plain top-1 on test. CoMM's published protocol is a
different thing in four separate ways, all of which bind hardest on UR-FUNNY,
whose valid split is only 1034 rows:

    1. the probe is fitted on TRAIN, not valid;
    2. the cost is swept CLIP-style over ~96 values spanning 1e-6 .. 1e6,
       selected on the official valid split;
    3. the final classifier is REFIT on train + valid at the chosen cost;
    4. features are NOT standardised, and the reported figure is
       macro-averaged (= balanced) accuracy.

Rather than reimplement that, this script CALLS CoMM's own code --
`CoMM/evaluation/linear_probe.py::train_linear_probe`, which carries the
two-stage cost sweep and the train+valid refit, and
`CoMM/evaluation/logistic_regression.py`, their zero-init LBFGS logistic
regression whose penalty is (1/C)*0.5*||W||_2 (the Frobenius NORM, not its
square -- not the same estimator as sklearn's).

Feature extraction is reused verbatim from `probe.py`, so the representations are
bit-identical to the ones behind the reported numbers; the ONLY thing that
changes is the classifier wrapped around them. Nothing in probe.py is modified.

lambda* is NOT re-selected here. For the preference-conditioned arm we probe at
the consensus lambda* the paper already selected on validation, so the only
moving part is the probing protocol. Re-picking lambda under CoMM's sweep would
confound the two.

Writes one JSON per (arm, seed) into --out, and skips any that already exists.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_PROG = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROG))

from pareto_ssl.multibench import probe as P                      # noqa: E402
from pareto_ssl.multibench.benchmark_multibench import (          # noqa: E402
    FusionEncoder, ProjectionHead, _make_encoders, _actual_enc_dim)

# CoMM's own evaluation code. Appended (not inserted) so it cannot shadow any of
# our modules; `evaluation` / `logistic_regression` are names we do not define.
sys.path.append(str(_PROG / "CoMM"))
from evaluation.linear_probe import train_linear_probe               # noqa: E402
from torchmetrics.classification import MulticlassAccuracy           # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SPLITS = ("train", "valid", "test")


def _ld(path, module):
    """probe.py's loader semantics, but LOUD on a missing file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing weights: {path}")
    module.load_state_dict(torch.load(path, map_location=DEV))
    module.eval()
    return module


# ---------------------------------------------------------------- feature builders
# Each returns {split: (z, y)} with z float32 (n, d) and y int64 (n,).

def _feats_steer(enc_dir, dataset, lam, batch_size):
    """Preference-conditioned arm: probe.py's own encoder + dim read-out at lam."""
    P._READOUT[0] = "dim"
    mods = P._load_models(enc_dir, 5, dataset, 40, 64, DEV, None, None,
                          "simplex_enc_decomp_R")
    enc_v, enc_t, pvr, ptr, pvu, ptu = mods
    out = {}
    for sp in SPLITS:
        P._PCA_CAN_FIT[0] = (sp != "test")
        h_v, h_t, y = P._extract_backbone(enc_v, enc_t, dataset, sp, batch_size,
                                          DEV, lam=lam)
        z = P._apply_heads(h_v, h_t, pvr, pvu, ptr, ptu, lam=lam, device=DEV,
                           film_mode="simplex_enc_decomp_R")
        out[sp] = (np.asarray(z, dtype=np.float32), np.asarray(y).reshape(-1))
    return out


def _feats_fusion(enc_dir, dataset, approach, batch_size):
    """CoMM / GMC: z = fusion(enc_v(v), enc_t(t)), width from train_meta."""
    meta = json.load(open(os.path.join(enc_dir, "train_meta.json")))
    adim = _actual_enc_dim(approach, meta.get("enc_dim", 40))
    enc_v, enc_t = _make_encoders(approach, dataset, meta.get("enc_dim", 40), DEV,
                                  film_mode="none")
    _ld(os.path.join(enc_dir, "enc_v.pth"), enc_v)
    _ld(os.path.join(enc_dir, "enc_t.pth"), enc_t)
    fusion = _ld(os.path.join(enc_dir, "fusion.pth"),
                 FusionEncoder(adim, meta.get("fusion_out") or adim,
                               hidden=meta.get("fusion_hidden")).to(DEV))
    out = {}
    for sp in SPLITS:
        zs, ys = [], []
        with torch.no_grad():
            for X, y in P._build_probe_loader(dataset, sp, batch_size):
                v = X[0].float().to(DEV); t = X[1].float().to(DEV)
                zs.append(fusion(enc_v(v), enc_t(t)).cpu().numpy())
                ys.append(np.asarray(y).reshape(-1))
        out[sp] = (np.concatenate(zs).astype(np.float32), np.concatenate(ys))
    return out


def _feats_pair(enc_dir, dataset, approach, batch_size):
    """CLIP / Cross+Self: z = concat(proj_v(enc_v(v)), proj_t(enc_t(t)))."""
    meta = json.load(open(os.path.join(enc_dir, "train_meta.json")))
    adim = _actual_enc_dim(approach, meta.get("enc_dim", 40))
    pd = meta.get("proj_dim", 64)
    enc_v, enc_t = _make_encoders(approach, dataset, meta.get("enc_dim", 40), DEV,
                                  film_mode="none")
    _ld(os.path.join(enc_dir, "enc_v.pth"), enc_v)
    _ld(os.path.join(enc_dir, "enc_t.pth"), enc_t)
    pv = _ld(os.path.join(enc_dir, "proj_v.pth"), ProjectionHead(adim, pd).to(DEV))
    pt = _ld(os.path.join(enc_dir, "proj_t.pth"), ProjectionHead(adim, pd).to(DEV))
    out = {}
    for sp in SPLITS:
        zs, ys = [], []
        with torch.no_grad():
            for X, y in P._build_probe_loader(dataset, sp, batch_size):
                v = X[0].float().to(DEV); t = X[1].float().to(DEV)
                zs.append(torch.cat([pv(enc_v(v)), pt(enc_t(t))], -1).cpu().numpy())
                ys.append(np.asarray(y).reshape(-1))
        out[sp] = (np.concatenate(zs).astype(np.float32), np.concatenate(ys))
    return out


def _feats_factorcl(enc_dir, dataset, approach, batch_size):
    """FactorCL official: concat of FIVE heads per modality, unnormalised."""
    meta = json.load(open(os.path.join(enc_dir, "train_meta.json")))
    adim = _actual_enc_dim(approach, meta.get("enc_dim", 40))
    pd = meta.get("proj_dim", 7)
    nrm = not meta.get("head_no_norm", False)
    enc_v, enc_t = _make_encoders(approach, dataset, meta.get("enc_dim", 40), DEV,
                                  film_mode="none")
    _ld(os.path.join(enc_dir, "enc_v.pth"), enc_v)
    _ld(os.path.join(enc_dir, "enc_t.pth"), enc_t)
    order = ("r", "cl", "u", "cr", "ccl")
    heads = {(m, n): _ld(os.path.join(enc_dir, f"proj_{m}_{n}.pth"),
                         ProjectionHead(adim, pd, normalize=nrm).to(DEV))
             for m in ("v", "t") for n in order}
    out = {}
    for sp in SPLITS:
        zs, ys = [], []
        with torch.no_grad():
            for X, y in P._build_probe_loader(dataset, sp, batch_size):
                v = X[0].float().to(DEV); t = X[1].float().to(DEV)
                hv, ht = enc_v(v), enc_t(t)
                z = torch.cat([heads[(m, n)](hv if m == "v" else ht)
                               for m in ("v", "t") for n in order], -1)
                zs.append(z.cpu().numpy())
                ys.append(np.asarray(y).reshape(-1))
        out[sp] = (np.concatenate(zs).astype(np.float32), np.concatenate(ys))
    return out


# ---------------------------------------------------------------- CoMM's protocol

def comm_protocol(feats, max_iter=100):
    """CoMM's exact linear probe. Their code does the sweep, fit and refit."""
    tt = {sp: (torch.from_numpy(z).to(DEV),
               torch.from_numpy(y.astype(np.int64)).to(DEV))
          for sp, (z, y) in feats.items()}
    tr_z, tr_y = tt["train"]; va_z, va_y = tt["valid"]; te_z, te_y = tt["test"]
    t0 = time.time()
    clf = train_linear_probe(
        tr_z, tr_y, va_z, va_y,
        use_mean_accuracy=True,      # CoMM default -> macro (= balanced) accuracy
        sk_verbose=False,
        max_iter=max_iter,           # _fit_logreg default
        combine_trainval=True,       # CoMM default: refit on train + valid
        use_sklearn=False,           # train_multibench.yaml: torch estimator
        multilabel=False,
        fastsearch=False,            # train_multibench.yaml: full two-stage sweep
    )
    nc = int(len(torch.unique(tr_y)))
    probs = clf.predict_proba(te_z)
    pred = probs.argmax(-1)
    macro = float(MulticlassAccuracy(num_classes=nc, average="macro").to(DEV)(probs, te_y))
    micro = float(MulticlassAccuracy(num_classes=nc, average="micro").to(DEV)(probs, te_y))
    top1 = float((pred == te_y).float().mean())
    return {
        "test_macro_acc": round(100 * macro, 2),     # the metric CoMM reports
        "test_micro_acc": round(100 * micro, 2),
        "test_top1_acc": round(100 * top1, 2),       # the metric OUR tables report
        "best_cost": float(clf.C),
        "n_train": int(len(tr_y)), "n_valid": int(len(va_y)), "n_test": int(len(te_y)),
        "dim": int(tr_z.shape[1]),
        "fit_seconds": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------- arm registry

def arm_spec(arm, dataset, seed):
    """-> (enc_dir, builder, kwargs). Paths are the REPORTED checkpoints."""
    root = _PROG / "jeanzay_backup" / "Output" / "multibench" / dataset
    a2 = root / "approach2"
    if arm == "steer":
        d = (root / "approach5" /
             ("simclr_single_per_batch_filmsimplex_enc_decomp_R_loralinear"
              f"_lc025_m5_base_seed{seed}"))
        return d, _feats_steer, dict(lam=(0.0, 0.5, 0.5))
    if arm == "comm":
        return a2 / f"comm_filmnone_fo64_base_seed{seed}", _feats_fusion, dict(approach=2)
    if arm == "comm40":
        return a2 / f"comm_filmnone_base_seed{seed}", _feats_fusion, dict(approach=2)
    if arm == "gmc":
        return a2 / f"gmc_filmnone_fo64_base_seed{seed}", _feats_fusion, dict(approach=2)
    if arm == "clip":
        return a2 / f"clip_filmnone_pd32_base_seed{seed}", _feats_pair, dict(approach=2)
    if arm == "cross_self":
        return a2 / f"cross_self_filmnone_pd32_base_seed{seed}", _feats_pair, dict(approach=2)
    if arm == "factorcl":
        return (a2 / f"factorcl_filmnone_pd7_official_base_seed{seed}",
                _feats_factorcl, dict(approach=2))
    raise ValueError(f"unknown arm {arm!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="humor")
    ap.add_argument("--arms", nargs="+",
                    default=["steer", "comm", "gmc", "clip", "cross_self", "factorcl"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--max_iter", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print(f"CoMM-protocol probe | {args.dataset} | device={DEV}")
    for arm in args.arms:
        for seed in args.seeds:
            tag = f"{arm}_s{seed}"
            dst = os.path.join(args.out, tag + ".json")
            if os.path.exists(dst):
                print(f"  {tag}: exists, skip")
                continue
            enc_dir, builder, kw = arm_spec(arm, args.dataset, seed)
            if not os.path.isdir(enc_dir):
                print(f"  {tag}: MISSING {enc_dir}")
                continue
            print(f"  {tag}: {os.path.basename(enc_dir)}")
            try:
                feats = builder(str(enc_dir), args.dataset, batch_size=args.batch_size, **kw)
                res = comm_protocol(feats, max_iter=args.max_iter)
            except Exception as e:
                print(f"  {tag}: FAILED {type(e).__name__}: {e}")
                continue
            res.update(arm=arm, seed=seed, dataset=args.dataset,
                       enc_dir=str(enc_dir), protocol="comm_official",
                       lam=kw.get("lam"))
            with open(dst, "w") as f:
                json.dump(res, f, indent=1)
            print(f"      macro={res['test_macro_acc']}  top1={res['test_top1_acc']}"
                  f"  C={res['best_cost']:.4g}  dim={res['dim']}  "
                  f"n_tr={res['n_train']}  {res['fit_seconds']}s")
    print("done")


if __name__ == "__main__":
    main()
