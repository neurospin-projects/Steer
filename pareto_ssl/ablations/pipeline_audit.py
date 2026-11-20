#!/usr/bin/env python3
"""Tensor-level audit of the Trifeature probing pipeline, and mechanism 1.

Nothing here is a reimplementation. The curve is produced by calling
`benchmark.probe_lambda_cond` itself -- the exact function that wrote every
`results_readout_dim.json` on disk -- so a mismatch against the stored JSON
cannot be blamed on a local rewrite, and a match proves the local environment
reproduces the reported protocol.

What is checked, in order:

  A. ORIGINAL CODE vs STORED JSON.  benchmark.probe_lambda_cond run here,
     readout="dim", k_shot=1, data=CoMM/data/tri15_corr00, against the stored
     curve of the same checkpoint. This is the only test that can separate
     "the reimplementation is wrong" from "the environment differs".

  B. REIMPLEMENTATION vs ORIGINAL CODE.  The same comparison against
     encoder_vs_readout_preference.py's step-1 rows (subsample_seed 42).

  C. TENSOR-LEVEL INVARIANTS, each measured, not asserted:
       labels        : the label vector _extract returns, per task/split
       exemplars     : the index set _kshot_subsample selects, per task
       normalisation : ||z||_2 of every readout row
       allocation    : _dim_split for all 15 preferences
       adapters      : the (w_R, w_U) each modality's LoRA pair receives, and
                       whether h equals the BASE-weight forward pass when both
                       are zero (the reviewer's adapter-disabled hypothesis)
       probe hparams : C grid / max_iter / scaler / val split, read off _probe

  D. NUMERICAL SENSITIVITY.  Relative Gaussian noise of size eps is injected
     into the frozen conv features and the whole 15-point landscape recomputed.
     This measures how large a float-level perturbation has to be to move
     1-shot accuracy by the amount A reports -- evidence, instead of an
     assertion, about whether a conv-kernel difference can account for it.

Usage:
  python3 pareto_ssl/ablations/pipeline_audit.py --parts A,B,C
  python3 pareto_ssl/ablations/pipeline_audit.py --parts D
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import pareto_ssl.benchmark as B                                     # noqa: E402
from pareto_ssl.benchmark import (_dim_split, _kshot_subsample,      # noqa: E402
                                  _probe, _select_dims, probe_lambda_cond,
                                  set_ablation, set_readout, simplex_grid)
from pareto_ssl.ablations.encoder_information_probe import (          # noqa: E402
    conv_feats, load_images, load_run, reps_at)

TASKS = ["share", "unique1", "unique2"]
TNICE = {"share": "Shape", "unique1": "Deformation", "unique2": "Texture"}
REPORTED = ("pareto_ssl/results_corr_sweep/_parts/"
            "corr00_simclr_simplex_enc_decomp_R_s{s}_lc05/"
            "simclr_simplex_enc_decomp_R")
ABL = "pareto_ssl/results_ablation_mech/_parts/{arm}_s{s}"


def stored_curve(part_dir):
    p = os.path.join(part_dir, "results_readout_dim.json")
    d = json.load(open(p))
    c = d[list(d)[0]]["curve"]
    return ([tuple(x) for x in c["preferences"]],
            {t: np.asarray(c[t], float) for t in TASKS})


def run_original(enc_dir, data, device, k_shot, batch_size, arm="full"):
    """benchmark.py's own probe, locally, with the reported settings."""
    set_readout("dim")
    B._EVAL_SPLIT[0] = "test"
    B.set_probe_configs(None)
    set_ablation(arm)
    out = probe_lambda_cond(enc_dir, data, device, latent_dim=512,
                            batch_size=batch_size, k_shot=k_shot, proj_dim=256)
    prefs = [tuple(p) for p in out["preferences"]]
    return prefs, {t: np.asarray(out[t], float) for t in TASKS}


def dev_table(name, prefs_a, a, prefs_b, b):
    assert prefs_a == prefs_b, "preference grids differ"
    print(f"\n  {name}")
    print(f"    {'task':<14}{'mean|Δ| pp':>12}{'max|Δ| pp':>12}"
          f"{'bias pp':>10}{'n exact':>9}{'Spearman':>10}")
    rows = {}
    for t in TASKS:
        d = (a[t] - b[t]) * 100
        rho = _spear(a[t], b[t])
        print(f"    {TNICE[t]:<14}{np.abs(d).mean():>12.3f}{np.abs(d).max():>12.3f}"
              f"{d.mean():>+10.3f}{int((d == 0).sum()):>9d}{rho:>+10.3f}")
        rows[t] = dict(mean_abs=float(np.abs(d).mean()), max_abs=float(np.abs(d).max()),
                       bias=float(d.mean()), n_exact=int((d == 0).sum()), spearman=rho)
    return rows


def _spear(x, y):
    def rk(v):
        v = np.asarray(v, float)
        o = np.argsort(v, kind="mergesort")
        r = np.empty(len(v)); r[o] = np.arange(len(v), dtype=float)
        for u in np.unique(v):
            m = v == u
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    x, y = rk(x), rk(y)
    x = x - x.mean(); y = y - y.mean()
    d = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / d) if d > 0 else float("nan")


# --------------------------------------------------------------------------- C
def part_c(part_dir, data, device, out):
    print("\n=== C. TENSOR-LEVEL INVARIANTS ===")
    # enc_alpha=None reproduces benchmark.py:_load_enc, which never forwards
    # alpha -- the configuration EVERY reported Trifeature number used.
    enc1, enc2, pr1, pr2, pu1, pu2, enc_cond, tm = load_run(part_dir, device,
                                                            enc_alpha=None)
    print(f"  encoder adapter forward scale = {enc1.classifier.scale} "
          f"(train_meta lora_alpha={tm.get('lora_alpha')}, rank={tm.get('lora_rank')}; "
          f"training built it at {(tm.get('lora_alpha') or 0)/ (tm.get('lora_rank') or 4)})")
    imgs = {s: load_images(data, s, device) for s in ("train", "test")}
    grid = simplex_grid(5)
    res = {}

    # --- labels -----------------------------------------------------------
    print("\n  labels returned per (task, split)")
    lab = {}
    for s in ("train", "test"):
        X1, X2, yr, y1, y2 = imgs[s]
        lab[s] = {"share": yr, "unique1": y1, "unique2": y2}
        for t in TASKS:
            y = lab[s][t]
            print(f"    {s:<6} {TNICE[t]:<12} n={len(y):<6} classes={len(np.unique(y)):<3} "
                  f"counts min/max={np.bincount(y).min()}/{np.bincount(y).max()}  "
                  f"first8={y[:8].tolist()}")
    res["labels"] = {s: {t: {"n": int(len(lab[s][t])),
                             "n_class": int(len(np.unique(lab[s][t]))),
                             "first8": lab[s][t][:8].tolist()}
                         for t in TASKS} for s in ("train", "test")}

    # --- exemplar indices --------------------------------------------------
    print("\n  1-shot exemplar indices (_kshot_subsample, seed 42) -- the SAME "
          "index set is used at every preference, so no preference sees an easier draw")
    ex = {}
    for t in TASKS:
        y = lab["train"][t]
        f_, l_ = _kshot_subsample(np.arange(len(y))[:, None].astype(float), y, 1, seed=42)
        idx = f_[:, 0].astype(int)
        ex[t] = idx.tolist()
        print(f"    {TNICE[t]:<12} k=1  n_exemplars={len(idx):<3} idx={idx.tolist()}")
    res["exemplar_idx"] = ex

    # --- dim allocation ----------------------------------------------------
    print("\n  _dim_split allocation over (R, U1, U2) for proj_dim=256")
    alloc = {}
    for p in grid:
        n = _dim_split(p, 256)
        alloc[str(p)] = list(n)
        print(f"    λ=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})  -> {tuple(n)}  total={sum(n)}")
    res["dim_split"] = alloc

    # --- adapter coefficients + the disabled-adapter check -----------------
    print("\n  adapter coefficients actually applied, and ||h - h_base|| "
          "(h_base = both LoRA branches off)")
    X1, X2, _, _, _ = imgs["test"]
    f1, f2 = conv_feats(enc1, enc2, X1, X2, enc_cond, batch_size=512)
    with torch.no_grad():
        h1_base = enc1.head_mix_from_feat(f1, 0.0, 0.0) if enc_cond else f1
        h2_base = enc2.head_mix_from_feat(f2, 0.0, 0.0) if enc_cond else f2
    n1, n2 = float(h1_base.norm()), float(h2_base.norm())
    print(f"    {'λ':<22}{'m1 (w_R,w_U)':>16}{'m2 (w_R,w_U)':>16}"
          f"{'|h1-base|/|base|':>19}{'|h2-base|/|base|':>19}")
    adap = {}
    for p in grid:
        m1 = B._abl_mix(p[0], p[1]); m2 = B._abl_mix(p[0], p[2])
        with torch.no_grad():
            h1 = enc1.head_mix_from_feat(f1, *m1) if enc_cond else f1
            h2 = enc2.head_mix_from_feat(f2, *m2) if enc_cond else f2
        d1 = float((h1 - h1_base).norm()) / n1
        d2 = float((h2 - h2_base).norm()) / n2
        adap[str(p)] = dict(m1=list(m1), m2=list(m2), d1=d1, d2=d2)
        print(f"    ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})       "
              f"{str(tuple(round(x,2) for x in m1)):>16}"
              f"{str(tuple(round(x,2) for x in m2)):>16}"
              f"{d1:>19.3e}{d2:>19.3e}")
    res["adapters"] = adap

    # --- head normalisation ------------------------------------------------
    print("\n  readout row norms (should be exactly 1 after F.normalize)")
    norms = {}
    for p in (grid[0], grid[len(grid) // 2], grid[-1]):
        blocks = tuple(x.cpu() for x in
                       reps_at(p, f1, f2, enc1, enc2, pr1, pr2, pu1, pu2, enc_cond)[2:])
        n = _dim_split(p, 256)
        parts = [_select_dims(b, k, "dim", key=(p, bi))
                 for bi, (b, k) in enumerate(zip(blocks, n)) if k > 0]
        z = F.normalize(torch.cat(parts, dim=-1), dim=-1)
        rn = z.norm(dim=-1)
        blk = [float(b.norm(dim=-1).mean()) for b in blocks]
        norms[str(p)] = dict(dim=int(z.shape[-1]), min=float(rn.min()),
                             max=float(rn.max()), block_mean_norms=blk)
        print(f"    λ=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})  D={z.shape[-1]:<4} "
              f"||z|| in [{rn.min():.6f}, {rn.max():.6f}]   "
              f"mean||R||={blk[0]:.4f} ||U1||={blk[1]:.4f} ||U2||={blk[2]:.4f}")
    res["norms"] = norms

    # --- probe hyperparameters --------------------------------------------
    import inspect
    sig = inspect.signature(_probe)
    print("\n  _probe signature (the original probe, imported not copied):")
    print(f"    {sig}")
    src = inspect.getsource(_probe)
    for key in ("StandardScaler", "max_iter=1000", "random_state=42",
                "n // 5", "default_rng(42)"):
        print(f"    contains {key!r}: {key in src}")
    res["probe"] = {"signature": str(sig),
                    "defaults": {k: str(v.default) for k, v in sig.parameters.items()
                                 if v.default is not inspect._empty}}
    json.dump(res, open(os.path.join(out, "part_c_invariants.json"), "w"), indent=1)
    print(f"\n  -> {out}/part_c_invariants.json")


# --------------------------------------------------------------------------- D
def part_d(part_dir, data, device, out, eps_list, k_shot):
    print("\n=== D. NUMERICAL SENSITIVITY OF THE 1-SHOT LANDSCAPE ===")
    print("  relative Gaussian noise injected into the frozen conv features,")
    print("  then the whole dim-readout landscape recomputed and compared to eps=0.")
    # enc_alpha=None reproduces benchmark.py:_load_enc, which never forwards
    # alpha -- the configuration EVERY reported Trifeature number used.
    enc1, enc2, pr1, pr2, pu1, pu2, enc_cond, tm = load_run(part_dir, device,
                                                            enc_alpha=None)
    print(f"  encoder adapter forward scale = {enc1.classifier.scale} "
          f"(train_meta lora_alpha={tm.get('lora_alpha')}, rank={tm.get('lora_rank')}; "
          f"training built it at {(tm.get('lora_alpha') or 0)/ (tm.get('lora_rank') or 4)})")
    imgs = {s: load_images(data, s, device) for s in ("train", "test")}
    grid = simplex_grid(5)
    base = {}
    for s in ("train", "test"):
        X1, X2, yr, y1, y2 = imgs[s]
        base[s] = conv_feats(enc1, enc2, X1, X2, enc_cond, batch_size=512)
    lab = {s: {"share": imgs[s][2], "unique1": imgs[s][3], "unique2": imgs[s][4]}
           for s in ("train", "test")}

    def landscape(eps, seed):
        g = torch.Generator(device=base["train"][0].device).manual_seed(seed)
        acc = {t: [] for t in TASKS}
        ff = {}
        for s in ("train", "test"):
            f1, f2 = base[s]
            if eps == 0:
                ff[s] = (f1, f2)
            else:
                ff[s] = tuple(
                    f + eps * f.abs().mean() * torch.randn(f.shape, generator=g,
                                                           device=f.device, dtype=f.dtype)
                    for f in (f1, f2))
        for p in grid:
            zz = {}
            for s in ("train", "test"):
                blocks = tuple(x.cpu() for x in
                               reps_at(p, ff[s][0], ff[s][1], enc1, enc2,
                                       pr1, pr2, pu1, pu2, enc_cond)[2:])
                n = _dim_split(p, 256)
                parts = [_select_dims(b, k, "dim", key=(p, bi))
                         for bi, (b, k) in enumerate(zip(blocks, n)) if k > 0]
                zz[s] = F.normalize(torch.cat(parts, dim=-1), dim=-1).numpy()
            for t in TASKS:
                acc[t].append(_probe(zz["train"], lab["train"][t], zz["test"],
                                     lab["test"][t], k_shot=k_shot, subsample_seed=42))
        return {t: np.asarray(acc[t], float) for t in TASKS}

    ref = landscape(0.0, 0)
    rows = []
    print(f"\n  {'eps':>10}{'task':<14}{'mean|Δ| pp':>12}{'max|Δ| pp':>12}{'n changed':>11}")
    for eps in eps_list:
        for rep in (0, 1):
            cur = landscape(eps, 1000 + rep)
            for t in TASKS:
                d = (cur[t] - ref[t]) * 100
                rows.append(dict(eps=eps, rep=rep, task=t,
                                 mean_abs=float(np.abs(d).mean()),
                                 max_abs=float(np.abs(d).max()),
                                 n_changed=int((d != 0).sum())))
                if rep == 0:
                    print(f"  {eps:>10.1e}{TNICE[t]:<14}{np.abs(d).mean():>12.3f}"
                          f"{np.abs(d).max():>12.3f}{int((d != 0).sum()):>11d}")
    with open(os.path.join(out, "part_d_sensitivity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\n  -> {out}/part_d_sensitivity.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="CoMM/data/tri15_corr00")
    ap.add_argument("--out", default="Output_local/reprobe_20261118_audit")
    ap.add_argument("--parts", default="A,B,C")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k-shot", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eps", default="1e-7,1e-6,1e-5,1e-4,1e-3,1e-2")
    ap.add_argument("--mine", default="Output_local/reprobe_20261118_enc_vs_readout/"
                                      "enc_vs_readout.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts = a.parts.split(",")
    enc_dir = REPORTED.format(s=a.seed)
    part_dir = os.path.dirname(enc_dir)
    summary = {}

    if "A" in parts or "B" in parts:
        print("=== A. benchmark.probe_lambda_cond (ORIGINAL CODE, run locally) "
              "vs the STORED curve ===")
        print(f"  checkpoint : {enc_dir}")
        print(f"  data       : {a.data}")
        print(f"  readout=dim  k_shot={a.k_shot}  eval_split=test  "
              f"latent_dim=512  proj_dim=256  batch_size={a.batch_size}")
        pa, ca = run_original(enc_dir, a.data, device, a.k_shot, a.batch_size)
        ps, cs = stored_curve(part_dir)
        summary["A_original_vs_stored"] = dev_table(
            "benchmark.py here  −  stored results_readout_dim.json", pa, ca, ps, cs)

    if "B" in parts:
        rows = list(csv.DictReader(open(a.mine)))
        mine = {t: np.zeros(15) for t in TASKS}
        order = {p: i for i, p in enumerate(pa)}
        for r in rows:
            if (r["run"] != f"reported_s{a.seed}" or r["step"] != "step1_coupled"
                    or r["subsample_seed"] != "42"):
                continue
            p = (float(r["enc_R"]), float(r["enc_U1"]), float(r["enc_U2"]))
            mine[r["task"]][order[p]] = float(r["test_acc"])
        summary["B_mine_vs_original"] = dev_table(
            "encoder_vs_readout_preference.py  −  benchmark.py here", pa, mine, pa, ca)
        summary["B_mine_vs_stored"] = dev_table(
            "encoder_vs_readout_preference.py  −  stored JSON", pa, mine, ps, cs)

    if "C" in parts:
        part_c(enc_dir, a.data, device, a.out)

    if "D" in parts:
        part_d(enc_dir, a.data, device, a.out,
               [float(x) for x in a.eps.split(",")], a.k_shot)

    if summary:
        json.dump(summary, open(os.path.join(a.out, "part_ab_reproduction.json"), "w"),
                  indent=1)
        print(f"\n-> {a.out}/part_ab_reproduction.json")


if __name__ == "__main__":
    main()
