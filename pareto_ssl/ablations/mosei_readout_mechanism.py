#!/usr/bin/env python3
"""Is MOSEI's preference landscape produced by the ENCODER or by the READ-OUT?

The Trifeature answer was "the read-out". MOSEI is a different question and is
asked here from scratch: nothing is carried over, and the four read-outs are
scored on the same checkpoints, the same splits and the same probe.

Read-outs (all on the three 64-d decomp_R blocks R / U1 / U2):

    dim           ADAPTIVE: largest-remainder allocation of 64 dims by lambda
    none          FIXED: full 192-d concatenation, lambda-free
    dim_uniform   FIXED: equal 64-d allocation (22/21/21), lambda-free
    head_R        FIXED: the shared block alone, 64-d   (== dim at (1,0,0))
    head_U1       FIXED: the vision-unique block alone  (== dim at (0,1,0))
    head_U2       FIXED: the text-unique block alone    (== dim at (0,0,1))

The last three ARE `dim` evaluated at a vertex -- `_dim_split` at a vertex returns
[64,0,0] -- so "each projection head independently" needs no new code path and is
bit-identical to the original read-out at that preference.

Encoder preference and read-out preference are varied INDEPENDENTLY. For
film_mode=simplex_enc_decomp_R the heads are plain (lambda never touches them), so
the factorisation is exact:

    lambda_enc  ->  h_v = enc_v.forward_mix(v, l_R, l_U1),  h_t = ... (l_R, l_U2)
    lambda_ro   ->  which coordinates of (R, U1, U2) reach the probe

Everything below the representation is imported from probe.py, not reimplemented:
_load_models, _extract_backbone, _apply_heads (and therefore _select_dims and the
sqrt-lambda block scaling), _neutral_mask, _acc2_variants, _scaler, _is_skewed.
The selection fit mirrors run_validation line for line; --validate-stored checks
the reproduction against the checkpoint's own probe_validation.json before any
new cell is interpreted.

LoRA SCALE. MOSEI trained with lora_alpha=None, i.e. forward scale alpha/r = 1.0,
and probe.py builds the encoder with _enc_alpha=None for every film_mode except
palora_enc -- so scale 1.0 is BOTH the trained and the probed scale here. The
Trifeature half-scale bug does not apply to these checkpoints; --enc-alpha exists
only so that claim is testable rather than asserted.

Usage (one arm at a time; each writes its own CSV shard):
    python3 pareto_ssl/ablations/mosei_readout_mechanism.py --arms paper \
        --matrix --out Output_local/reprobe_20261119_mosei_readout
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import pareto_ssl.multibench.probe as P                                # noqa: E402
from pareto_ssl.multibench.benchmark_multibench import simplex_grid    # noqa: E402

# `_neutral_mask` rebuilds an AffectDataset on every call, which re-reads a 3.7 GB
# pickle. The original pipeline calls it a handful of times per run; this one calls
# it once per cell, so it is memoised here. Pure function of (dataset, split) --
# the first call still goes through probe.py's own implementation, and the cached
# array is the object probe.py would have returned.
_NMASK = {}
_nmask_orig = P._neutral_mask


def _neutral_mask_cached(dataset, split):
    k = (dataset, split)
    if k not in _NMASK:
        _NMASK[k] = _nmask_orig(dataset, split)
    return _NMASK[k]


P._neutral_mask = _neutral_mask_cached

DATASET = "mosei"
APPROACH = 5
ENC_DIM = 40
PROJ_DIM = 64
FILM = "simplex_enc_decomp_R"
CENTROID = (1.0 / 3, 1.0 / 3, 1.0 / 3)

CKPT_ROOT = ("jeanzay_backup/Output/multibench/mosei/approach5")
ARMS = {
    # name -> (subdir, tag). "paper" is the arm the published table comes from.
    "paper":     ("", "simclr_single_per_batch_filmsimplex_enc_decomp_R_"
                      "loralinear_lc025_m5_base_seed{s}"),
    "full":      ("ablation", "simclr_single_per_batch_filmsimplex_enc_decomp_R_"
                              "loralinear_lc025_ablfull_m5_base_seed{s}"),
    "lora_only": ("ablation", "simclr_single_per_batch_filmsimplex_enc_decomp_R_"
                              "loralinear_lc025_abllora_only_m5_base_seed{s}"),
    "loss_only": ("ablation", "simclr_single_per_batch_filmsimplex_enc_decomp_R_"
                              "loralinear_lc025_ablloss_only_m5_base_seed{s}"),
    "neither":   ("ablation", "simclr_single_per_batch_filmsimplex_enc_decomp_R_"
                              "loralinear_lc025_ablneither_m5_base_seed{s}"),
}
# (readout, readout lambda or None=swept). None means lambda reaches the read-out.
FIXED_READOUTS = [("none", None), ("dim_uniform", None),
                  ("head_R", (1.0, 0.0, 0.0)), ("head_U1", (0.0, 1.0, 0.0)),
                  ("head_U2", (0.0, 0.0, 1.0))]


def enc_dir(arm, seed):
    sub, tag = ARMS[arm]
    return os.path.join(CKPT_ROOT, sub, tag.format(s=seed)) if sub else \
        os.path.join(CKPT_ROOT, tag.format(s=seed))


def z_at(h_v, h_t, heads, readout, ro_lam, device):
    """probe.py's own read-out, with the ENCODER already fixed by h_v/h_t."""
    pvr, ptr, pvu, ptu = heads
    P._READOUT[0] = "dim" if readout.startswith("head_") else readout
    try:
        # _apply_heads' argument order is (proj_v_r, proj_v_u, proj_t_r, proj_t_u):
        # run_validation reorders _load_models' return before calling it, and so do we.
        return P._apply_heads(h_v, h_t, pvr, pvu, ptr, ptu, lam=ro_lam,
                              device=device, modality="both", film_mode=FILM)
    finally:
        P._READOUT[0] = "amp"


class Probe:
    """run_validation's selection + test protocol, for one (split pair) of labels."""

    def __init__(self, l_val, l_te):
        self.l_val, self.l_te = l_val, l_te
        n = len(l_val)
        rng = np.random.default_rng(42)                  # run_validation's rng
        self.val_idx = rng.choice(n, size=max(1, n // 5), replace=False)
        self.train_idx = np.setdiff1d(np.arange(n), self.val_idx)
        self.cw = "balanced" if P._is_skewed(l_val[self.train_idx]) else None
        self.maj = P._majority_baseline(l_val[self.val_idx])
        m = P._neutral_mask(DATASET, "valid")
        self.nn_val = m if (m is not None and len(m) == n) else None

    def select(self, z_val):
        """Validation score of ONE preference. Fit on 80% of valid, score on 20%."""
        sc = P._scaler()
        tr = sc.fit_transform(z_val[self.train_idx])
        va = sc.transform(z_val[self.val_idx])
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42,
                                 class_weight=self.cw).fit(tr, self.l_val[self.train_idx])
        pred = clf.predict(va)
        truth = self.l_val[self.val_idx]
        out = {"val_acc": round(float((pred == truth).mean()) * 100, 4),
               "val_bacc": round(float(balanced_accuracy_score(truth, pred)) * 100, 4)}
        if self.nn_val is not None:
            m = self.nn_val[self.val_idx]
            out["val_nn"] = (round(float((pred[m] == truth[m]).mean()) * 100, 4)
                             if m.any() else float("nan"))
        return out

    def test(self, z_val, z_te):
        """The reported numbers: refit on the FULL valid split, score test."""
        a = P._acc2_variants(z_val, self.l_val, z_te, self.l_te, DATASET)
        return {"test_acc": a["zero_included"], "test_nn": a.get("non_neutral"),
                "test_auc": a["auc"], "test_bacc": a["balanced_acc"],
                "lr_C": a["lr_C"]}


def run_seed(arm, seed, device, grid, want_matrix, enc_alpha, do_test, bs):
    t0 = time.time()
    d = enc_dir(arm, seed)
    if not os.path.isdir(d):
        print(f"[skip] {d}", flush=True)
        return [], {}
    P.reset_readout_state()
    meta = json.load(open(os.path.join(d, "train_meta.json")))
    if enc_alpha is not None:                     # testable override, see docstring
        meta_patch = os.path.join(d, "train_meta.json")
        print(f"  [enc-alpha] forcing alpha={enc_alpha} (train_meta says "
              f"{meta.get('lora_alpha')}) -- {meta_patch} is NOT modified")
    enc_v, enc_t, pvr, ptr, pvu, ptu = P._load_models(
        d, APPROACH, DATASET, ENC_DIM, PROJ_DIM, device, None, None, FILM)
    if enc_alpha is not None:
        for e in (enc_v, enc_t):
            for mod in e.modules():
                if hasattr(mod, "scale") and hasattr(mod, "A_r"):
                    mod.scale = enc_alpha / meta.get("lora_rank", 4)
    enc_cond = bool(P._SIMPLEX_ENC[0])
    scale = next((float(m.scale) for m in enc_v.modules()
                  if hasattr(m, "scale") and hasattr(m, "A_r")), 1.0)
    heads = (pvr, ptr, pvu, ptu)

    # ---- encoder forward at every encoder preference (+ the pinned centroid) ----
    enc_pts = list(grid) + [CENTROID]
    h = {}
    labels = {}
    for split in ("valid", "test"):
        for p in enc_pts:
            key = (split, p)
            if enc_cond:
                hv, ht, y = P._extract_backbone(enc_v, enc_t, DATASET, split, bs,
                                                device, lam=p)
            else:
                # lambda-blind arm: plain encoder, called without lam. One forward
                # serves every preference, which is also the exact-zero control.
                if (split, enc_pts[0]) in h:
                    h[key] = h[(split, enc_pts[0])]
                    continue
                hv, ht, y = P._extract_backbone(enc_v, enc_t, DATASET, split, bs,
                                                device, lam=None)
            h[key] = (hv, ht)
            labels[split] = y
    # measured lambda-invariance of the encoder output (0.0 exactly for blind arms)
    inv = float(max((h[("test", p)][0] - h[("test", grid[0])][0]).abs().max()
                    for p in grid))

    pr = Probe(labels["valid"], labels["test"])
    rows = []

    def cell(step, readout, enc_p, ro_p, test=None):
        # The 15x15 matrix is a SELECTION question -- which encoder preference a
        # validation-only rule would pick under each read-out -- so it is scored on
        # validation alone. Reading test at all 225 cells would add 10 probe fits
        # per cell for a column no selection rule is allowed to consult.
        test = (not step == "step4_matrix") if test is None else test
        zv = z_at(*h[("valid", enc_p)], heads, readout, ro_p, device)
        r = {"arm": arm, "seed": seed, "step": step, "readout": readout,
             "enc_R": enc_p[0], "enc_U1": enc_p[1], "enc_U2": enc_p[2],
             "ro_R": ro_p[0], "ro_U1": ro_p[1], "ro_U2": ro_p[2],
             "dim": zv.shape[1], "enc_conditioned": enc_cond,
             "enc_adapter_scale": scale}
        r.update(pr.select(zv))
        if do_test and test:
            r.update(pr.test(zv, z_at(*h[("test", enc_p)], heads, readout, ro_p, device)))
        rows.append(r)

    # ---- step 1: the reported setup -- encoder preference == read-out preference
    for p in grid:
        cell("step1_coupled", "dim", p, p)
    # ---- step 2: FIXED read-outs, encoder preference swept -----------------------
    for ro, ro_lam in FIXED_READOUTS:
        for p in grid:
            cell("step2_fixed_readout", ro, p, ro_lam if ro_lam else p)
    # ---- step 3: encoder PINNED at the centroid, adaptive read-out swept ---------
    for p in grid:
        cell("step3_encoder_pinned", "dim", CENTROID, p)
    # the matched fixed-read-out reading of the pinned encoder, for Experiment 3
    for ro, ro_lam in FIXED_READOUTS:
        cell("step3_encoder_pinned", ro, CENTROID, ro_lam if ro_lam else CENTROID)
    # ---- step 4 (optional): the full 15 x 15 encoder x read-out matrix -----------
    if want_matrix:
        for ep in grid:
            for rp in grid:
                if ep == rp:
                    continue                      # already measured as step 1
                cell("step4_matrix", "dim", ep, rp)

    print(f"[{arm} s{seed}] enc_cond={enc_cond} scale={scale:.3f} "
          f"lam-invariance(h_v,test)={inv:.3e} {len(rows)} cells "
          f"{time.time()-t0:.0f}s", flush=True)
    return rows, {"arm": arm, "seed": seed, "enc_conditioned": enc_cond,
                  "enc_adapter_scale": scale, "lora_alpha_meta": meta.get("lora_alpha"),
                  "lora_rank": meta.get("lora_rank"),
                  "decomp_R_sites": meta.get("decomp_R_sites"),
                  "h_lambda_invariance_max_abs": inv,
                  "n_valid": int(len(labels["valid"])), "n_test": int(len(labels["test"])),
                  "majority_val_sel": round(pr.maj, 2),
                  "class_weight": pr.cw, "selection": "acc"}


def validate_stored(arm, seed, rows):
    """The reproduction gate: step 1 must equal the checkpoint's own stored curve."""
    f = os.path.join(enc_dir(arm, seed), "readout_dim", "probe_validation.json")
    if not os.path.exists(f):
        return {"status": "no stored probe", "file": f}
    j = json.load(open(f))
    stored = dict(zip([tuple(x) for x in j["lambdas"]], j["val_acc_pct"]))
    mine = {(r["enc_R"], r["enc_U1"], r["enc_U2"]): r["val_acc"]
            for r in rows if r["step"] == "step1_coupled"}
    d = {}
    for k, v in stored.items():
        kk = min(mine, key=lambda m: sum((a - b) ** 2 for a, b in zip(m, k)))
        d[str(k)] = round(mine[kk] - v, 4)
    worst = max(abs(x) for x in d.values())
    # probe.py stores val_acc_pct rounded to 2 dp, so anything below 0.005 pp is
    # the rounding and nothing else. Cells beyond that are counted separately: on
    # this machine the ORIGINAL probe.py also misses its own stored curve at a
    # couple of preferences by 1-2 of the 373 selection rows (verified by running
    # probe.py locally), i.e. the residual is the environment, not this harness.
    within = sum(1 for x in d.values() if abs(x) < 0.005)
    return {"status": "OK" if worst < 0.005 else f"{within}/{len(d)} within rounding",
            "max_abs_diff_pp": worst, "n_within_rounding": within,
            "n_lambda": len(d), "per_lambda_diff_pp": d, "stored_file": f}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Output_local/reprobe_20261119_mosei_readout")
    ap.add_argument("--arms", default="paper")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--matrix", action="store_true",
                    help="also sweep the full 15x15 encoder x read-out matrix "
                         "(Experiment 2); expensive, intended for --arms paper")
    ap.add_argument("--no-test", action="store_true",
                    help="validation columns only (selection is validation-only "
                         "either way; this just skips the test read)")
    ap.add_argument("--enc-alpha", default="",
                    help="override the LoRA forward scale to alpha/rank. Empty = "
                         "use train_meta (None -> scale 1.0), which is the trained "
                         "and the published setting on MOSEI.")
    ap.add_argument("--validate-stored", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = sorted(simplex_grid(5))        # run_validation sorts; match it exactly
    seeds = [int(x) for x in a.seeds.split(",")]
    ea = float(a.enc_alpha) if a.enc_alpha else None
    print(f"device={device}  {len(grid)} preferences  seeds={seeds}  "
          f"arms={a.arms}  matrix={a.matrix}", flush=True)

    rows, meta, val = [], [], {}
    for arm in a.arms.split(","):
        for s in seeds:
            r, m = run_seed(arm, s, device, grid, a.matrix, ea, not a.no_test,
                            a.batch_size)
            if not r:
                continue
            rows += r
            meta.append(m)
            if a.validate_stored:
                val[f"{arm}_s{s}"] = validate_stored(arm, s, r)
                print(f"   reproduction vs stored: {val[f'{arm}_s{s}']['status']} "
                      f"(max |diff| {val[f'{arm}_s{s}'].get('max_abs_diff_pp')} pp)",
                      flush=True)

    tag = a.arms.replace(",", "+")
    p = os.path.join(a.out, f"cells_{tag}.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, f"meta_{tag}.json"), "w") as f:
        json.dump({"runs": meta, "validation_vs_stored": val,
                   "grid": [list(g) for g in grid]}, f, indent=1)
    print(f"wrote {len(rows)} cells -> {p}")


if __name__ == "__main__":
    main()
