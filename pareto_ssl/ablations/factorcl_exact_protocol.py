#!/usr/bin/env python3
"""Replicate FactorCL's PUBLISHED number using FactorCL's OWN evaluation protocol,
on the FactorCL checkpoints we trained ourselves.

WHY. The reviewer says our UR-FUNNY baselines are low and that "FactorCL reported an
accuracy of over 60%". Our reported protocol fits the linear probe on the VALID split
(1034 rows); theirs fits on TRAIN (8074). Before arguing about it we should show that
with THEIR protocol on OUR checkpoints we land on THEIR number -- which turns the
discussion from "your baselines are weak" into "the two papers used different probes".

THEIR PROTOCOL, verbatim from github.com/pliang279/FactorCL,
Multibench/multibench_example.ipynb, the "Humor" cell:

    clf = LogisticRegression(max_iter=200).fit(train_embeds, train_labels)
    score = clf.score(test_embeds, test_labels)

That is the whole downstream evaluation. In detail:
  * fit on the TRAIN split, score on TEST
  * sklearn default C = 1.0, never tuned
  * NO feature scaling -- the raw concatenated embeddings
  * plain top-1 accuracy (clf.score), not balanced
  * the valid split is built in their notebook and then never referenced: no model
    selection of any kind
  * ONE run. Their Table 2 carries no error bars.
  * representation = get_embedding() = 5 heads per modality concatenated, unnormalised
    -> 10 * proj_dim (400-d at proj_dim 40 on UR-FUNNY)

Everything upstream already matches ours (their appendix D.2 + notebook): vision 371 /
text 300, Transformer 5 heads x 5 layers -> 40-d, 100 epochs, Adam 1e-4, MultiBench
splits 8074/1034/1058, modalities vision+text with audio unused. Labels match too: the
raw humor flags are already 0/1, so their `sarcasm_label` (which only maps -1 -> 0) is a
no-op here.

WHAT THIS PRINTS. A protocol ladder, so the gap is attributed rather than asserted. Each
rung changes exactly ONE thing from the rung above, on the same embeddings:

  1. factorcl_exact   train-fit, C=1,          no scaler    <- their protocol
  2. +scaler          train-fit, C=1,          standard     <- our preprocessing
  3. +tuned_C         train-fit, C on valid,   standard     <- our probe_fit=train
  4. ours_reported    VALID-fit, C on valid,   standard     <- the paper's protocol

Rung 1 is the replication target (their published FACTORCL-SSL = 60.50).

CAVEAT ON RUNG 4: it is an APPROXIMATION of our reported protocol, not a bit-exact
reproduction of it. probe.py fits the scaler on all of valid and then splits for C
selection, while this script scales inside each fit, and the 20% slice is drawn with
this run's seed rather than probe.py's. Expect a few tenths of a point. The authoritative
reported numbers come from probe.py; rung 4 exists to show the SHAPE of the ladder on one
and the same embedding, so rungs 1-4 are mutually comparable. Rungs 1-3 have no such
caveat: rung 1 is their code verbatim and rung 3 is what --probe_fit train computes.

This script does NOT touch probe.py. It imports probe.py's loaders and encoder
constructors read-only and runs its own classifier, so the working probe path cannot be
perturbed by anything here.

Usage:
    python3 pareto_ssl/ablations/factorcl_exact_protocol.py \
        --enc_dirs "$SCRATCH/Output/multibench/humor/approach2/factorcl_filmnone_official_base_seed4?" \
        --dataset humor --out $SCRATCH/Output/reprobe_<date>_factorcl_exact
"""
import argparse
import csv
import glob
import json
import os
import statistics as st
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

_PROG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROG not in sys.path:
    sys.path.insert(0, _PROG)

# Read-only reuse of the working pipeline: the same encoder constructors, the same
# dataset loader and the same head class the reported probes use. Nothing is modified.
from pareto_ssl.multibench.probe import (            # noqa: E402
    _affect_path, _apply_enc_width, _make_encoders, _NW,
    AffectDataset, collate_affect, ProjectionHead, FEAT_DIM, ENC_DIM_XFMR,
)

# Their Table 2, UR-FUNNY column. FACTORCL-SSL is the row comparable to a
# self-supervised method; FACTORCL-SUP uses labels during representation learning.
PAPER = {"humor": {"FACTORCL-SSL": 60.50, "FACTORCL-SUP": 63.52},
         "mosei": {"FACTORCL-SSL": 74.88, "FACTORCL-SUP": 77.34},
         "mosi":  {"FACTORCL-SSL": 52.91, "FACTORCL-SUP": 70.69},
         "mustard": {"FACTORCL-SSL": 55.80, "FACTORCL-SUP": 69.86}}

# The official head order inside get_embedding(), copied from probe.py's factorcl branch
# so the two cannot drift apart:
#   infonce_x1x2 (shared) | club_x1x2 | infonce_x{1,2}y (unique)
#   | infonce_x1x2_cond   | club_x1x2_cond
_ORDER = ("r", "cl", "u", "cr", "ccl")


def _loader(dataset, split, batch_size):
    ds = AffectDataset(_affect_path(dataset), dataset, split=split,
                       modalities=("vision", "text"), task="classification")
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=_NW,
                      pin_memory=True, collate_fn=collate_affect)


def load_factorcl(enc_dir, dataset, device):
    """Rebuild the official 10-head FactorCL embedding function from a checkpoint."""
    with open(os.path.join(enc_dir, "train_meta.json")) as f:
        meta = json.load(f)
    if meta.get("method") != "factorcl":
        sys.exit(f"ABORT: {enc_dir} has method={meta.get('method')!r}, not 'factorcl'.")
    # The official runs record arch=None, not "factorcl_based" -- probe.py reaches the
    # same branch by testing only for "comm_based", so mirror that exactly rather than
    # demanding a literal "factorcl_based" that the checkpoints never write.
    if meta.get("arch") == "comm_based":
        sys.exit(f"ABORT: {enc_dir} is arch='comm_based'; this script replicates the "
                 f"factorcl_based (official) architecture only.")
    if not meta.get("factorcl_official"):
        print(f"  WARNING: {os.path.basename(enc_dir)} was not trained with "
              f"--factorcl_official, so its TRAINING recipe is not the published one.")
    _apply_enc_width(meta, meta.get("approach", 2))
    adim = meta.get("enc_dim", ENC_DIM_XFMR)
    proj_dim = meta.get("proj_dim")
    approach = meta.get("approach", 2)

    def _ld(path, module):
        module.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        module.eval()
        return module

    enc_v, enc_t = _make_encoders(approach, dataset, adim, device, film_mode="none")
    _ld(os.path.join(enc_dir, "enc_v.pth"), enc_v)
    _ld(os.path.join(enc_dir, "enc_t.pth"), enc_t)

    # --factorcl_official trains UNNORMALISED mlp_head(d,d). `normalize` holds no
    # parameters, so a wrong setting loads silently and mis-scores: it must come from
    # meta, never from a flag. Their get_embedding does not L2-normalise.
    nrm = not meta.get("head_no_norm", False)
    heads, missing = {}, []
    for m in ("v", "t"):
        for n in _ORDER:
            p = os.path.join(enc_dir, f"proj_{m}_{n}.pth")
            if os.path.exists(p):
                heads[(m, n)] = _ld(p, ProjectionHead(adim, proj_dim,
                                                      normalize=nrm).to(device))
            else:
                missing.append(f"proj_{m}_{n}.pth")
    if len(heads) != 10:
        sys.exit(f"ABORT: {enc_dir} has {len(heads)}/10 official heads "
                 f"(missing {', '.join(missing)}).\nThis checkpoint predates the "
                 f"10-head save, so its embedding is NOT the one their notebook "
                 f"probes. Use a *_official_* run.")
    if nrm:
        print(f"  WARNING: heads are L2-normalised (head_no_norm absent from meta). "
              f"Their get_embedding does NOT normalise -- this is not an exact match.")

    def extract(split, batch_size):
        zs, ys = [], []
        with torch.no_grad():
            for X, y in _loader(dataset, split, batch_size):
                v = X[0].float().to(device)
                t = X[1].float().to(device)
                hv, ht = enc_v(v), enc_t(t)
                z = torch.cat([heads[("v", n)](hv) for n in _ORDER]
                              + [heads[("t", n)](ht) for n in _ORDER], dim=-1)
                zs.append(z.cpu().numpy())
                ys.append(y.numpy().reshape(-1) if isinstance(y, torch.Tensor)
                          else np.asarray(y).reshape(-1))
        return np.concatenate(zs), np.concatenate(ys)

    return extract, dict(width=10 * proj_dim, proj_dim=proj_dim, enc_dim=adim,
                         normalized=nrm, epochs=meta.get("epochs"),
                         dataset_trained=meta.get("dataset"))


# --- the four rungs -------------------------------------------------------------
# C grid for the tuned rungs. probe.py's default narrow grid, so rung 3 matches what
# `--probe_fit train` would do and rung 4 matches the reported numbers.
_C_GRID = (0.01, 0.1, 1.0, 10.0)


def _fit_score(Xf, yf, Xt, yt, C, scale, max_iter, seed):
    if scale:
        sc = StandardScaler()
        Xf, Xt = sc.fit_transform(Xf), sc.transform(Xt)
    clf = LogisticRegression(C=C, max_iter=max_iter, random_state=seed).fit(Xf, yf)
    return float(clf.score(Xt, yt)) * 100.0


def _tune_C(Xf, yf, Xs, ys, scale, seed):
    best_C, best = _C_GRID[0], -1.0
    for C in _C_GRID:
        v = _fit_score(Xf, yf, Xs, ys, C, scale, 1000, seed)
        if v > best:
            best, best_C = v, C
    return best_C


def rungs(z, seed):
    """z = {split: (X, y)}. Returns {rung: (score, note)}."""
    Xtr, ytr = z["train"]
    Xva, yva = z["valid"]
    Xte, yte = z["test"]
    out = {}

    # 1. THEIR protocol, exactly: fit train, C=1 default, no scaler, max_iter=200.
    out["factorcl_exact"] = (
        _fit_score(Xtr, ytr, Xte, yte, 1.0, False, 200, seed),
        "train-fit, C=1, no scaler, max_iter=200  [their notebook, verbatim]")

    # 2. one change: our preprocessing.
    out["plus_scaler"] = (
        _fit_score(Xtr, ytr, Xte, yte, 1.0, True, 1000, seed),
        "train-fit, C=1, standard scaler")

    # 3. one more: C selected on valid -- this is our --probe_fit train.
    C3 = _tune_C(Xtr, ytr, Xva, yva, True, seed)
    out["plus_tuned_C"] = (
        _fit_score(Xtr, ytr, Xte, yte, C3, True, 1000, seed),
        f"train-fit, C={C3} chosen on valid, standard scaler  [our probe_fit=train]")

    # 4. the reported protocol: fit on VALID. C is tuned on a 20% slice of valid, which
    #    is what _lr_predict does when no external selection set is supplied.
    rng = np.random.default_rng(seed)
    n = len(Xva)
    sl = rng.choice(n, size=max(1, n // 5), replace=False)
    keep = np.setdiff1d(np.arange(n), sl)
    C4 = _tune_C(Xva[keep], yva[keep], Xva[sl], yva[sl], True, seed)
    out["ours_reported"] = (
        _fit_score(Xva, yva, Xte, yte, C4, True, 1000, seed),
        f"VALID-fit, C={C4} chosen on a 20% slice of valid, standard scaler  "
        f"[the paper's protocol]")
    return out


RUNG_ORDER = ("factorcl_exact", "plus_scaler", "plus_tuned_C", "ours_reported")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc_dirs", required=True,
                    help="glob of FactorCL checkpoint dirs (quote it)")
    ap.add_argument("--dataset", default="humor")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="write CSV + report here")
    a = ap.parse_args()

    dirs = sorted(d for d in glob.glob(a.enc_dirs)
                  if os.path.isfile(os.path.join(d, "train_meta.json")))
    if not dirs:
        sys.exit(f"ABORT: no finished runs matched {a.enc_dirs!r}")

    print("=" * 78)
    print(f"FactorCL's own protocol on our FactorCL checkpoints -- {a.dataset}")
    print("=" * 78)
    print(f"{len(dirs)} run(s), device={a.device}")
    print()

    rows, info0 = [], None
    for d in dirs:
        seed = int(d.rstrip("/").split("seed")[-1])
        extract, info = load_factorcl(d, a.dataset, a.device)
        info0 = info0 or info
        z = {s: extract(s, a.batch_size) for s in ("train", "valid", "test")}
        print(f"  seed {seed}: embedding {info['width']}-d   "
              f"n_train={len(z['train'][1])} n_valid={len(z['valid'][1])} "
              f"n_test={len(z['test'][1])}")
        r = rungs({k: (v[0], v[1]) for k, v in z.items()}, seed)
        for k in RUNG_ORDER:
            rows.append(dict(seed=seed, rung=k, score=round(r[k][0], 2),
                             note=r[k][1], width=info["width"]))
        print("      " + "  ".join(f"{k}={r[k][0]:.2f}" for k in RUNG_ORDER))
    print()

    def agg(k):
        v = [x["score"] for x in rows if x["rung"] == k]
        return (st.mean(v), st.pstdev(v) if len(v) > 1 else 0.0, len(v)) if v else (None, None, 0)

    print(f"{'rung':16s} {'score':>16s}   what changed")
    print("-" * 78)
    prev = None
    for k in RUNG_ORDER:
        m, s, n = agg(k)
        note = next(x["note"] for x in rows if x["rung"] == k)
        step = f"   ({m - prev:+.2f} vs previous rung)" if prev is not None else ""
        print(f"{k:16s} {m:6.2f} +- {s:4.2f} (n{n})   {note}{step}")
        prev = m
    print()

    tgt = PAPER.get(a.dataset, {})
    if tgt:
        em, es, _ = agg("factorcl_exact")
        ssl = tgt["FACTORCL-SSL"]
        gap = em - ssl
        close = "REPLICATED" if abs(gap) <= max(2.0 * es, 1.5) else "DOES NOT replicate"
        print(f"Published FACTORCL-SSL ({a.dataset}): {ssl:.2f}   (single run, no error bar)")
        print(f"Ours under their exact protocol      : {em:.2f} +- {es:.2f}   "
              f"gap {gap:+.2f}  -> {close}")
        print(f"Published FACTORCL-SUP               : {tgt['FACTORCL-SUP']:.2f}   "
              f"(SUPERVISED -- uses labels in representation learning, not comparable)")
        print()
        rm, rs, _ = agg("ours_reported")
        print(f"Protocol accounts for {em - rm:+.2f} points: {rm:.2f} (our reported "
              f"protocol) -> {em:.2f} (theirs), same checkpoints.")
        print("  (rung 4 approximates the reported protocol to within a few tenths -- "
              "see the CAVEAT in this file's docstring.)")
        print()

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "factorcl_exact_per_seed.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        with open(os.path.join(a.out, "factorcl_exact_summary.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rung", "mean", "sd", "n", "note"])
            for k in RUNG_ORDER:
                m, s, n = agg(k)
                w.writerow([k, round(m, 2), round(s, 2), n,
                            next(x["note"] for x in rows if x["rung"] == k)])
        print(f"  wrote {a.out}/factorcl_exact_per_seed.csv")
        print(f"  wrote {a.out}/factorcl_exact_summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
