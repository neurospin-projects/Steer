#!/usr/bin/env python3
"""Appendix D's BROJA PID, with the ENCODER and the READ-OUT preference decoupled.

Appendix D measures PID(X1, X2 ; yhat) at 15 preferences where the preference moves
the encoder AND the dimension allocation at once. Appendix C.3 measures encoder
sensitivity. This script puts them on one axis by varying the two independently,
so that "the encoder is conditioned" and "the framework is semantically
controllable" become separate, separately-measurable claims.

EVERYTHING below the sweep is imported from `run_model_pid_steer.py` -- the BROJA
solver, the pair construction, the source collapsing and its independence check,
the shuffled-target floor, the 1-shot probe with its pooled draws and the `dim`
read-out. Nothing is reimplemented, so a difference from Appendix D cannot come
from a different estimator:

    make_pairs  trunk_feats  blocks_at  z_for_pairs  probe_predict
    build_sources  joint  pid_null  broja_pid  RecordImages

Two things this script adds.

1. **The decoupling.** `blocks_at(model, H1, H2, lam_ENC)` is what the preference
   does to the encoder; `z_for_pairs(blocks, pairs, lam_RO)` is what it does to the
   allocation. Appendix D passes the same lambda to both. Here they are separate
   arguments, which is the whole experiment.

2. **The corrected LoRA scale.** `load_steer` builds
   `LoRAAlexNetEncoder(latent, branches=..., rank=...)` and never forwards `alpha`,
   while these checkpoints trained with `lora_alpha = 8.0, rank = 4`, i.e. scale
   alpha/r = 2.0. `scale` is a plain float attribute, so `load_state_dict` cannot
   restore it: Appendix D therefore evaluated W0 + dW(lambda) where training used
   W0 + 2 dW(lambda). `--enc-alpha meta` (the default here) uses the trained scale;
   `--enc-alpha none` reproduces Appendix D's scale bit-for-bit. Both are reported.

Configurations (`--configs`):

    coupled        lam_enc == lam_ro, the 15 points            = Appendix D
    enc_swept      lam_ro FIXED, lam_enc over the 15 points    = encoder only
    enc_centroid   lam_enc FIXED at the centroid, lam_ro swept = allocation only
    (a blind arm run under `coupled` is the preference-independent control: its
     encoder ignores lam by construction, so only the allocation can move.)

Invariant controls and constant components are handled explicitly: a Spearman
correlation against a constant vector is UNDEFINED, not zero, and is reported as
such by `pid_encoder_vs_readout_analyze.py`.

Usage (one arm/seed shard at a time; each writes its own CSV):
    python3 pareto_ssl/ablations/pid_encoder_vs_readout.py \
        --arm reported --seed 42 --configs coupled,enc_centroid \
        --out Output_local/reprobe_20261119_pid_encvsro
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "pareto_ssl", "multibench", "pid_analysis"))

import run_model_pid_steer as D                                       # noqa: E402
from run_model_pid_steer import (RecordImages, blocks_at, broja_pid,   # noqa: E402
                                 build_sources, joint, make_pairs,
                                 pid_null, probe_predict, simplex_grid,
                                 trunk_feats, z_for_pairs)
from pareto_ssl.networks import (AlexNetEncoder, LoRAAlexNetEncoder,   # noqa: E402
                                 ProjectionHead)

DEVICE = D.DEVICE
TARGETS = ["share", "unique1", "unique2"]
CENTROID = (1 / 3, 1 / 3, 1 / 3)
ARMS = {
    # the reported Appendix C/D checkpoints
    "reported": "pareto_ssl/results_corr_sweep/_parts/"
                "corr00_simclr_simplex_enc_decomp_R_s{s}_lc05/simclr_simplex_enc_decomp_R",
    # the matched M=5 mechanism ablation
    "full":      "pareto_ssl/results_ablation_mech/_parts/full_s{s}/simclr_simplex_enc_decomp_R",
    "lora_only": "pareto_ssl/results_ablation_mech/_parts/lora_only_s{s}/simclr_simplex_enc_decomp_R",
    "loss_only": "pareto_ssl/results_ablation_mech/_parts/loss_only_s{s}/simclr_simplex_enc_decomp_R",
    "neither":   "pareto_ssl/results_ablation_mech/_parts/neither_s{s}/simclr_simplex_enc_decomp_R",
}


class _BlindTrunk(torch.nn.Module):
    """A lambda-BLIND encoder behind the lambda-conditioned interface.

    The blind ablation arms (`decomp_R_sites == []`) trained and saved a plain
    `AlexNetEncoder`, so the LoRA class cannot load them. Exposing `.feat` and
    `.head_mix_from_feat` here lets the ORIGINAL `trunk_feats`/`blocks_at` run on
    them unchanged, and makes the preference-independence an identity rather than
    an empirical finding: `head_mix_from_feat` simply drops (w_r, w_u).
    """

    def __init__(self, enc: AlexNetEncoder):
        super().__init__()
        self.enc = enc

    def feat(self, x):
        return torch.flatten(self.enc.avgpool(self.enc.features(x)), 1)

    def head_mix_from_feat(self, f, w_r, w_u):      # noqa: ARG002 -- deliberately unused
        return F.normalize(self.enc.classifier(f), dim=-1)


def load_arm(enc_dir, enc_alpha="meta", device=DEVICE):
    """load_steer's dict, but honouring `decomp_R_sites` and the trained alpha."""
    with open(os.path.join(enc_dir, "train_meta.json")) as f:
        meta = json.load(f)
    latent, proj_dim = meta.get("latent_dim", 512), meta.get("proj_dim", 256)
    sites = meta.get("decomp_R_sites")
    enc_cond = True if sites is None else ("enc" in sites)
    rank = meta.get("lora_rank", meta.get("rank", 4))
    branches = meta.get("branches", meta.get("lora_branches", 2))
    alpha = meta.get("lora_alpha") if enc_alpha == "meta" else enc_alpha

    def _enc(name):
        if enc_cond:
            e = LoRAAlexNetEncoder(latent, branches=branches, rank=rank, alpha=alpha)
        else:
            e = AlexNetEncoder(latent)
        e = e.to(device)
        e.load_state_dict(torch.load(os.path.join(enc_dir, name), map_location=device,
                                     weights_only=True))
        e.eval()
        return e if enc_cond else _BlindTrunk(e).to(device).eval()

    def _head(name):
        h = ProjectionHead(latent, proj_dim).to(device)
        h.load_state_dict(torch.load(os.path.join(enc_dir, name), map_location=device,
                                     weights_only=True))
        return h.eval()

    e1, e2 = _enc("lora_enc_0.pth"), _enc("lora_enc_1.pth")
    scale = (float(e1.classifier.scale) if enc_cond else 1.0)
    return dict(enc1=e1, enc2=e2, pr1=_head("proj_m1_r.pth"), pr2=_head("proj_m2_r.pth"),
                pu1=_head("proj_m1_u.pth"), pu2=_head("proj_m2_u.pth"),
                is_proj=False, proj_dim=proj_dim, meta=meta,
                side=meta.get("simplex_side", 5), lam_club=meta.get("lam_club"),
                enc_cond=enc_cond, enc_scale=scale,
                alpha_meta=meta.get("lora_alpha"), rank=rank)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="reported", choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", default="CoMM/data/tri15_corr00")
    ap.add_argument("--out", default="Output_local/reprobe_20261119_pid_encvsro")
    ap.add_argument("--configs", default="coupled,enc_centroid,enc_swept")
    ap.add_argument("--ro-fixed", default="vertices_centroid",
                    choices=["all", "vertices", "vertices_centroid"],
                    help="which READ-OUT preferences to hold fixed in enc_swept. "
                         "'all' = every one of the 15 (no cherry-picking, 225 cells).")
    ap.add_argument("--ro-list", default="",
                    help="explicit grid indices for the FIXED read-outs in enc_swept, "
                         "e.g. 0,1,2 -- lets the 15-read-out sweep be sharded across "
                         "processes. 'c' selects the off-grid centroid. "
                         "Overrides --ro-fixed.")
    ap.add_argument("--enc-alpha", default="meta",
                    help="'meta' = the TRAINED scale alpha/r = 2.0; 'none' = scale "
                         "1.0, which is what Appendix D actually evaluated")
    ap.add_argument("--readout", default="dim")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--per-record", type=int, default=2)
    ap.add_argument("--k-shot", type=int, default=1)
    ap.add_argument("--k-shot-repeats", type=int, default=5)
    ap.add_argument("--null-perms", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--pair-seed", type=int, default=42,
                    help="seed for folds/pairs; 42 is Appendix D's")
    ap.add_argument("--shard", default="",
                    help="suffix for the output filenames, so parallel shards of the "
                         "same arm/seed/scale do not overwrite each other")
    ap.add_argument("--cell-slice", default="",
                    help='"i/n": keep every n-th cell starting at i, so one '
                         'configuration can be split across n processes')
    ap.add_argument("--limit-cells", type=int, default=0,
                    help="stop after N cells (timing smoke test only)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    ea = None if str(a.enc_alpha).lower() == "none" else (
        "meta" if a.enc_alpha == "meta" else float(a.enc_alpha))
    enc_dir = ARMS[a.arm].format(s=a.seed)
    model = load_arm(enc_dir, enc_alpha=ea)
    grid = simplex_grid(model["side"])
    scale_tag = "meta" if ea == "meta" else ("none" if ea is None else str(ea))
    print(f"arm={a.arm} seed={a.seed} enc_cond={model['enc_cond']} "
          f"alpha_meta={model['alpha_meta']} rank={model['rank']} -> "
          f"adapter scale {model['enc_scale']:.3f}  grid={len(grid)} device={DEVICE}",
          flush=True)

    with open(os.path.join(a.data_dir, "metadata.json")) as f:
        records = json.load(f)
    pair = list(model["meta"].get("modality_pair") or ["M1", "M2"])
    u1_key, u2_key = {"M1": "U1", "M2": "U2", "M3": "U3"}[pair[0]], \
                     {"M1": "U1", "M2": "U2", "M3": "U3"}[pair[1]]
    Rrec = np.array([r["R"] for r in records])
    U1rec = np.array([r[u1_key] for r in records])
    U2rec = np.array([r[u2_key] for r in records])
    print(f"  pair {pair} -> unique1={u1_key} unique2={u2_key}, "
          f"{len(records)} records", flush=True)

    dl = DataLoader(RecordImages(a.data_dir, records,
                                 keys=(f"{pair[0]}_path", f"{pair[1]}_path")),
                    batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)
    t0 = time.time()
    H1, H2 = trunk_feats(model, dl)
    print(f"  trunk features in {time.time() - t0:.0f}s", flush=True)

    # Appendix D's folds and pairs, same seeds
    rng = np.random.default_rng(a.pair_seed)
    folds = np.array_split(rng.permutation(len(records)), a.folds)
    fold_pairs = [make_pairs(Rrec, np.sort(f), a.per_record, a.pair_seed + k)
                  for k, f in enumerate(folds)]
    train_pairs = [make_pairs(Rrec, np.sort(np.concatenate(folds[:k] + folds[k + 1:])),
                              a.per_record, a.pair_seed + 100 + k)
                   for k in range(a.folds)]
    ev = np.concatenate(fold_pairs)
    Rp, U1p, U2p = Rrec[ev[:, 0]], U1rec[ev[:, 0]], U2rec[ev[:, 1]]
    print(f"  {a.folds} folds, {len(ev)} out-of-fold pairs", flush=True)

    # sources + the true-label reference (the end-to-end pipeline check)
    src, dataset_pid = {}, {}
    for t in TARGETS:
        x1, x2, y, checks = build_sources(t, Rp, U1p, U2p, collapse=True)
        src[t] = (x1, x2)
        r = broja_pid(joint(x1, x2, y))
        nl = pid_null(x1, x2, y, a.null_perms) or dict(R=0, U1=0, U2=0, S=0)
        dataset_pid[t] = {k: r[k] - nl.get(k, 0.0) for k in ("R", "U1", "U2", "S")}
        dataset_pid[t]["independence_checks"] = {k: round(v, 4) for k, v in checks.items()}
        print(f"  dataset PID Y={t:8s} R={dataset_pid[t]['R']:.3f} "
              f"U1={dataset_pid[t]['U1']:.3f} U2={dataset_pid[t]['U2']:.3f}", flush=True)

    # ---- encoder sensitivity, the Appendix C.3 quantity, measured HERE ---------
    # How far does the preference actually move the projection blocks? This is the
    # magnitude question, and it is separate from the semantic-direction question
    # the PID answers. For a blind arm it must be 0.000e+00 exactly, which makes the
    # invariant control a measurement rather than an assertion.
    _b0 = blocks_at(model, H1, H2, grid[0])
    sens = {}
    for g in grid:
        _b = blocks_at(model, H1, H2, g)
        dev = max(float((x - y).abs().max()) for x, y in zip(_b, _b0))
        rel = max(float((x - y).norm() / max(y.norm(), 1e-12)) for x, y in zip(_b, _b0))
        sens[str(g)] = {"max_abs_dev": dev, "rel_rms_dev": rel}
    _SENS[0] = sens
    _mx = max(v["max_abs_dev"] for v in sens.values())
    print(f"  encoder sensitivity: max over the grid of max|block(lam)-block(lam0)| "
          f"= {_mx:.3e}" + ("   <-- EXACT invariant control" if _mx == 0.0 else ""),
          flush=True)

    # the (lam_enc, lam_ro) cells to visit
    cfgs = a.configs.split(",")
    if a.ro_list:
        # "c" selects the centroid, which is deliberately OFF the grid so that no
        # operating point is privileged; the integers are grid indices.
        ro_fixed = [CENTROID if x.strip().lower() == "c" else grid[int(x)]
                    for x in a.ro_list.split(",")]
    else:
        ro_fixed = {"all": list(grid),
                    "vertices": [g for g in grid if max(g) == 1.0],
                    "vertices_centroid": [g for g in grid if max(g) == 1.0]
                                         + [CENTROID]}[a.ro_fixed]
    cells = []
    if "coupled" in cfgs:
        cells += [("coupled", g, g) for g in grid]
    if "enc_swept" in cfgs:
        for ro in ro_fixed:
            cells += [("enc_swept", g, ro) for g in grid]
    if "enc_centroid" in cfgs:
        cells += [("enc_centroid", CENTROID, g) for g in grid]
    if a.cell_slice:
        # "i/n" keeps every n-th cell starting at i. Lets ANY configuration be split
        # across processes without changing which cells get computed in total.
        _i, _n = (int(x) for x in a.cell_slice.split("/"))
        cells = cells[_i::_n]
    if a.limit_cells:
        cells = cells[:a.limit_cells]
    print(f"  {len(cells)} cells x {len(TARGETS)} targets", flush=True)

    ylab = {"share": (Rrec, Rp), "unique1": (U1rec, U1p), "unique2": (U2rec, U2p)}
    rows, blk_cache, t_start = [], {grid[0]: _b0}, time.time()
    for ci, (cfg, lam_e, lam_r) in enumerate(cells):
        if lam_e not in blk_cache:
            blk_cache[lam_e] = blocks_at(model, H1, H2, lam_e)
        blocks = blk_cache[lam_e]
        z_cache = {}                 # keyed by (lam_ro, target); blocks just changed
        for t in TARGETS:
            tc = time.time()
            yrec = ylab[t][0]
            reps = max(1, a.k_shot_repeats if a.k_shot > 0 else 1)
            # z depends on (blocks, pairs, lam_ro) and NEVER on the draw index, so it
            # is built once per fold instead of once per (fold, draw). Only the k-shot
            # subsample inside probe_predict depends on rep, through seed+rep, so this
            # is exactly equivalent to Appendix D's loop -- just 5x less work.
            if (lam_r, t) not in z_cache:
                z_cache.clear()          # one read-out/target at a time; keep RAM flat
                z_cache[(lam_r, t)] = [
                    (z_for_pairs(blocks, train_pairs[k], lam_r, a.readout),
                     z_for_pairs(blocks, fold_pairs[k], lam_r, a.readout),
                     yrec[train_pairs[k][:, 0 if t != "unique2" else 1]])
                    for k in range(a.folds)]
            folds_z = z_cache[(lam_r, t)]
            preds = []
            for rep in range(reps):
                yh = np.empty(0, dtype=int)
                for ztr, zte, ytr in folds_z:
                    pred, C = probe_predict(ztr, ytr, zte, seed=a.pair_seed + rep,
                                            k_shot=a.k_shot)
                    yh = np.concatenate([yh, pred])
                preds.append(yh)
            yhat = np.concatenate(preds)
            acc = float(np.mean([(p == ylab[t][1]).mean() for p in preds]))
            x1, x2 = np.tile(src[t][0], reps), np.tile(src[t][1], reps)
            r = broja_pid(joint(x1, x2, yhat))
            nl = pid_null(x1, x2, yhat, a.null_perms) or dict(R=0, U1=0, U2=0, S=0)
            rows.append({
                "arm": a.arm, "seed": a.seed, "config": cfg, "target": t,
                "enc_R": lam_e[0], "enc_U1": lam_e[1], "enc_U2": lam_e[2],
                "ro_R": lam_r[0], "ro_U1": lam_r[1], "ro_U2": lam_r[2],
                "enc_cond": model["enc_cond"], "enc_scale": model["enc_scale"],
                "enc_alpha_setting": scale_tag,
                "probe_acc": round(acc, 6), "probe_C": C,
                # floor-corrected (Appendix D's convention) AND raw, both kept
                "R": round(r["R"] - nl["R"], 6), "U1": round(r["U1"] - nl["U1"], 6),
                "U2": round(r["U2"] - nl["U2"], 6), "S": round(r["S"] - nl["S"], 6),
                "R_raw": round(r["R"], 6), "U1_raw": round(r["U1"], 6),
                "U2_raw": round(r["U2"], 6), "S_raw": round(r["S"], 6),
                "floor_R": round(nl["R"], 6), "floor_U1": round(nl["U1"], 6),
                "floor_U2": round(nl["U2"], 6), "I_total": round(r["I_total"], 6),
                "status": r["status"], "seconds": round(time.time() - tc, 1)})
        # Flush EVERY cell. A cell costs minutes, so the write is free by
        # comparison, and it means an interrupted shard loses at most the cell in
        # flight instead of up to four finished ones.
        el = time.time() - t_start
        print(f"  [{ci+1}/{len(cells)}] {cfg} enc={lam_e} ro={lam_r} "
              f"{el:.0f}s elapsed, {el/(ci+1):.1f}s/cell", flush=True)
        _write(a, rows, dataset_pid, model, scale_tag)
    _write(a, rows, dataset_pid, model, scale_tag)
    print(f"wrote {len(rows)} rows in {time.time()-t_start:.0f}s", flush=True)


_SENS = [None]


def _write(a, rows, dataset_pid, model, scale_tag):
    tag = f"{a.arm}_s{a.seed}_scale{scale_tag}" + (f"_{a.shard}" if a.shard else "")
    p = os.path.join(a.out, f"pid_cells_{tag}.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, f"pid_meta_{tag}.json"), "w") as f:
        json.dump({"arm": a.arm, "seed": a.seed, "enc_cond": model["enc_cond"],
                   "enc_scale": model["enc_scale"], "alpha_meta": model["alpha_meta"],
                   "rank": model["rank"], "enc_alpha_setting": scale_tag,
                   "readout": a.readout, "k_shot": a.k_shot,
                   "k_shot_repeats": a.k_shot_repeats, "folds": a.folds,
                   "per_record": a.per_record, "null_perms": a.null_perms,
                   "configs": a.configs, "ro_fixed": a.ro_fixed,
                   "dataset_pid": dataset_pid, "n_rows": len(rows),
                   "encoder_sensitivity": _SENS[0]}, f, indent=1)


if __name__ == "__main__":
    main()
