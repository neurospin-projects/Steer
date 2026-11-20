#!/usr/bin/env python3
"""E2 + E3: downstream accuracy per read-out, and per DIMENSION BUDGET.

Two reviewer questions share one experiment.

E2 (2AJ7-W2, scXj-Q2) -- the mechanism ablation has only ever been reported through
the `dim` read-out. If a lambda-blind arm matches Full STEER under `dim` but not under
the others, the null was a property of one read-out rather than of the method. So every
arm is scored under every read-out and gets credited with its OWN best one.

E3 (scXj-W1) -- "why not a fixed, information-rich representation plus task-specific
feature selection?" That baseline is exactly the `neither` arm: a lambda-blind encoder
whose blocks are sliced by a lambda-dependent read-out. It matches Full STEER at the
native 256-dimension budget. The hypothesis under test is that it matches only because
the budget is far larger than the tasks need -- Trifeature decodes every factor at
1.000 from a full block -- so the budget is swept down to where capacity actually
binds. FactorCL is the same baseline from outside this codebase (--family factorcl):
a fixed representation, trained with no preference at all, given the identical
lambda-weighted read-out.

PREDICTION, STATED BEFORE RUNNING: full - neither grows as the budget shrinks and is
~0 at 256. If it is flat at every budget, preference conditioning earns nothing at any
capacity and the claim should be dropped rather than defended.

PROTOCOL. Fresh probe per (preference, read-out, budget), fitted on train. lambda and
read-out are selected on VALIDATION and only the selected cell is read off test, so no
test information enters any choice. B._probe's protocol is reproduced exactly
(StandardScaler, logistic regression, C chosen on a held-out fifth of the fitting
split) with one change that cannot affect it: the fitted model scores val and test in
the same call instead of being refitted per split.

DATA. --data_dir must be the corpus the checkpoints were TRAINED on
(data/trifeatures_15shapes_corr00 for results_ablation_mech and results_corr_sweep).
It is not the default of crosslambda_probe.py, which points at a different corpus.

    python3 pareto_ssl/trifeature/readout_budget_probe.py --arms full --seeds 42
    python3 pareto_ssl/trifeature/readout_budget_probe.py --family factorcl --seeds 42
"""
import argparse
import datetime
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark as B  # noqa: E402
import semantic_steering_probe as S  # noqa: E402

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

TASKS = ("share", "unique1", "unique2")
STEER_METHOD = "simclr_simplex_enc_decomp_R"
CS = (1e-2, 0.1, 1.0, 10.0)


# --------------------------------------------------------------------------- probes
def probe_multi(tr_f, tr_l, evals, k_shot=0, subsample_seed=42):
    """B._probe, but scoring several held-out sets from one fit.

    Identical to B._probe line for line (same subsample, same scaler, same C grid,
    same rng seed for the internal split, same refit on the full fitting set); it just
    returns a score per evaluation set so val and test come from ONE model. Refitting
    per split would give a different model to each, which is what we must not do when
    val is used to select and test to report.
    """
    if k_shot > 0:
        tr_f, tr_l = B._kshot_subsample(tr_f, tr_l, k_shot, seed=subsample_seed)
    sc = StandardScaler()
    tr = sc.fit_transform(tr_f)
    n = len(tr)
    rng = np.random.default_rng(42)
    val_idx = rng.choice(n, size=max(1, n // 5), replace=False)
    train_idx = np.setdiff1d(np.arange(n), val_idx)
    best_C, best_val = CS[0], -1.0
    for C in CS:
        clf = LogisticRegression(C=C, max_iter=1000, random_state=42)
        clf.fit(tr[train_idx], tr_l[train_idx])
        v = clf.score(tr[val_idx], tr_l[val_idx])
        if v > best_val:
            best_val, best_C = v, C
    clf = LogisticRegression(C=best_C, max_iter=1000, random_state=42)
    clf.fit(tr, tr_l)
    return {name: float(clf.score(sc.transform(f), l)) for name, f, l in evals}


# ------------------------------------------------------------------- representations
def _select(Bk, k, readout, rand_key=0, pca=None):
    """Which coordinates of a block realise its budget. Mirrors B._select_dims."""
    if readout in ("dim", "amp"):
        return Bk[:, :k]
    if readout == "dim_rand":
        g = torch.Generator().manual_seed(B._DIM_RAND_SEED + 1000 * rand_key)
        idx = torch.randperm(Bk.shape[-1], generator=g)[:k].sort().values
        return Bk[:, idx]
    if readout == "dim_pca":
        mu, V = pca
        return (Bk - mu) @ V[:, :k]
    raise ValueError(readout)


def _fit_joint_pca(Z, k):
    """One basis for the WHOLE concat: 3d -> k, fitted on the fitting split."""
    mu = Z.mean(0, keepdim=True)
    X = Z - mu
    C = (X.T @ X) / max(len(X) - 1, 1)
    _, V = torch.linalg.eigh(C.double())
    return mu, V.flip(-1)[:, :k].float()


def _fit_joint_rand(d3, k, seed=20261110):
    """A seeded Gaussian 3d -> k. Controls for the PCA basis itself doing the work:
    if `fixed_rand` reproduces `fixed_pca`, the fixed column is measuring capacity,
    not a cleverly chosen subspace."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(d3, k, generator=g) / math.sqrt(k)
    return torch.zeros(1, d3), W


def _fit_pca(Bk):
    X = Bk - Bk.mean(0, keepdim=True)
    C = (X.T @ X) / max(len(X) - 1, 1)
    _, V = torch.linalg.eigh(C.double())
    return Bk.mean(0, keepdim=True), V.flip(-1).float()


def build_rep(blocks, lam, spec, pca=None):
    """One representation from the three blocks.

    spec is ("amp", None) -- sqrt(lambda)-weighted concat of the FULL blocks, the
    widest read-out available (3 x block width) -- or (readout, budget), where the
    budget is split across blocks by lambda with largest-remainder rounding and each
    block contributes that many coordinates.
    """
    R, U1, U2 = blocks["R"], blocks["U1"], blocks["U2"]
    readout, budget = spec
    # The lambda-FREE fixed read-outs. Unlike `dim_pca`, which fits one basis PER
    # BLOCK and then hands each block a lambda-allocated budget, these compress the
    # whole 3x-wide concat through ONE map g of fixed output width, and that map is
    # identical at every preference (`pca` is fitted once per checkpoint/task and
    # reused -- see run_checkpoint). That is what makes the column an honest
    # "read-out OFF": lambda can then only reach the score through the ENCODER.
    if readout == "none":
        # The three heads concatenated and nothing else: 3x the block width, no
        # weighting, no projection, no truncation, no fit, and lambda is not
        # consulted. This is the read-out control that was MISSING from the
        # 2026-11-10 run, and it is the one that matters for the claim "the
        # read-out allocates information that already exists in the heads" --
        # if that claim is right, this cell already holds the performance and
        # `dim` cannot beat it. The 256-d fixed controls cannot settle it,
        # because they must discard two thirds of the representation to match
        # `dim`'s width, and on MOSEI that compression alone was worth 1.26 pp.
        return F.normalize(torch.cat([R, U1, U2], dim=-1), dim=-1)
    if readout in ("fixed_pca", "fixed_rand"):
        Z = torch.cat([R, U1, U2], dim=-1)
        mu, W = pca                        # (1, 3d) and (3d, k), already width-capped
        return F.normalize((Z - mu) @ W, dim=-1)
    if readout == "amp":
        s = [float(np.sqrt(max(w, 0.0))) for w in lam]
        return F.normalize(torch.cat([s[0] * R, s[1] * U1, s[2] * U2], dim=-1), dim=-1)
    # A read-out named without a budget runs at its NATIVE width, which for the
    # dim family is the block width -- exactly what benchmark.py's decomp_R path
    # does (_dim_split(lam, R.shape[-1])), so `dim_rand` and `dim_pca` here mean
    # the same thing they mean there.
    ns = B._dim_split(lam, budget if budget else R.shape[-1])
    parts = []
    for bi, (blk, k) in enumerate(zip((R, U1, U2), ns)):
        if k <= 0:
            continue
        parts.append(_select(blk, k, readout, rand_key=bi,
                             pca=(pca[bi] if pca else None)))
    return F.normalize(torch.cat(parts, dim=-1), dim=-1)


# ------------------------------------------------------------------ FactorCL loading
def load_factorcl(enc_dir, device, latent_dim):
    """FactorCL-heads: two plain encoders, a SHARED cross-modal R head, one U head per
    modality. No preference anywhere in training -- this is the fixed representation
    the reviewer proposes, and the read-out is the only thing that will see lambda.

    proj_dim is read off the checkpoint rather than assumed: a silently wrong width
    would load without error and score a different model.
    """
    sd = torch.load(os.path.join(enc_dir, "proj_r.pth"), map_location="cpu",
                    weights_only=True)
    proj_dim = int(sd["net.2.weight"].shape[0])

    def _enc(name):
        e = B.AlexNetEncoder(latent_dim).to(device)
        e.load_state_dict(torch.load(os.path.join(enc_dir, name), map_location=device,
                                     weights_only=True))
        return e.eval()

    def _head(name):
        h = B.ProjectionHead(latent_dim, proj_dim).to(device)
        h.load_state_dict(torch.load(os.path.join(enc_dir, name), map_location=device,
                                     weights_only=True))
        return h.eval()

    return {"enc_m1": _enc("enc_0.pth"), "enc_m2": _enc("enc_1.pth"),
            "pr1": _head("proj_r.pth"), "pr2": _head("proj_r.pth"),
            "pu1": _head("proj_u.pth"), "pu2": _head("proj_m2_u.pth"),
            "enc_cond": False, "head_cond": False,
            "meta": {"ablation": "factorcl", "proj_dim": proj_dim}}


# ------------------------------------------------------------------------- one model
def run_checkpoint(model, data_dir, device, batch_size, workers, prefs, specs,
                   kshots, draw_seeds):
    out = {"enc_cond": model["enc_cond"], "block_dim": {}, "n": {},
           "acc": {}, "block_drift": {}}
    for task in TASKS:
        split_feats = {sp: S.trunk_features(model, data_dir, task, sp, device,
                                            batch_size, workers)
                       for sp in ("train", "val", "test")}
        out["n"][task] = {sp: int(len(v[2])) for sp, v in split_feats.items()}
        res = {f"{r}@{b}" if b else r: {} for r, b in specs}
        ref, drift, blind_hit = None, 0.0, None
        joint = {}          # lambda-free bases, fitted once per (checkpoint, task)
        for lam in prefs:
            blocks = {sp: S.blocks_at(model, f[0], f[1], lam, batch_size)
                      for sp, f in split_feats.items()}
            out["block_dim"][task] = int(blocks["test"]["R"].shape[-1])
            key = torch.cat([blocks["test"][b] for b in ("R", "U1", "U2")], -1)
            if ref is None:
                ref = key.clone()
            else:
                drift = max(drift, float((key - ref).abs().max()))
            # A lambda-blind encoder returns identical blocks, but the READ-OUT still
            # depends on lambda, so unlike the semantic-steering probe the scores do
            # NOT repeat and every preference must be evaluated.
            pca = None
            if any(r == "dim_pca" for r, _ in specs):
                # basis fitted on the FITTING split only, reused on val and test
                pca = [_fit_pca(blocks["train"][b]) for b in ("R", "U1", "U2")]
            # The lambda-free bases are fitted ONCE, at the first preference, and
            # reused at every other one. Refitting per lambda would quietly make the
            # projection a function of lambda and destroy the whole point of the
            # fixed column -- the conditioned arm's blocks DO move with lambda, so a
            # per-lambda fit would differ at each.
            for r, b in specs:
                if r not in ("fixed_pca", "fixed_rand") or r in joint:
                    continue
                Ztr = torch.cat([blocks["train"][x] for x in ("R", "U1", "U2")], -1)
                k = b if b else blocks["train"]["R"].shape[-1]
                joint[r] = (_fit_joint_pca(Ztr, k) if r == "fixed_pca"
                            else _fit_joint_rand(Ztr.shape[-1], k))
            for r, b in specs:
                name = f"{r}@{b}" if b else r
                _basis = (joint[r] if r in ("fixed_pca", "fixed_rand")
                          else (pca if r == "dim_pca" else None))
                reps = {sp: build_rep(blocks[sp], lam, (r, b), pca=_basis)
                        for sp in ("train", "val", "test")}
                ev = [("val", reps["val"].numpy(), split_feats["val"][2]),
                      ("test", reps["test"].numpy(), split_feats["test"][2])]
                tr_f, tr_l = reps["train"].numpy(), split_feats["train"][2]
                for k in kshots:
                    if k == 0:
                        sc = probe_multi(tr_f, tr_l, ev, k_shot=0)
                    else:
                        got = [probe_multi(tr_f, tr_l, ev, k_shot=k, subsample_seed=d)
                               for d in draw_seeds]
                        sc = {s: float(np.mean([g[s] for g in got])) for s in ("val", "test")}
                    res[name].setdefault(f"k{k}", {"val": [], "test": []})
                    res[name][f"k{k}"]["val"].append(round(sc["val"], 4))
                    res[name][f"k{k}"]["test"].append(round(sc["test"], 4))
        out["acc"][task] = res
        out["block_drift"][task] = drift
        best = max(res, key=lambda n: max(res[n][f"k{kshots[0]}"]["val"]))
        print(f"      {task:<9} dim={out['block_dim'][task]:3d} "
              f"best-on-val read-out={best:<10} "
              f"val={max(res[best][f'k{kshots[0]}']['val']):.4f} "
              f"drift={drift:.2e}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=["steer", "factorcl"], default="steer")
    ap.add_argument("--parts_root", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--factorcl_root",
                    default="pareto_ssl/results_corr_sweep/_parts")
    ap.add_argument("--arms", nargs="+",
                    default=["neither", "loss_only", "lora_only", "full"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--data_dir", default="data/trifeatures_15shapes_corr00",
                    help="the corpus the checkpoints were TRAINED on")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--latent_dim", type=int, default=512)
    ap.add_argument("--proj_dim", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--simplex_side", type=int, default=5)
    ap.add_argument("--budgets", nargs="+", type=int, default=[8, 16, 32, 64, 256])
    ap.add_argument("--readouts", nargs="+", default=["amp", "dim_rand", "dim_pca"],
                    help="read-outs evaluated at their native width, alongside `dim` "
                         "at each --budgets value. `fixed_pca`/`fixed_rand` are the "
                         "lambda-INDEPENDENT 3d->d compressions of the whole concat, "
                         "i.e. the fair 'read-out OFF' column of the 2x2.")
    ap.add_argument("--kshots", nargs="+", type=int, default=[1, 0],
                    help="first one drives the printed best-read-out line; 1 is the "
                         "reported Trifeature protocol")
    ap.add_argument("--draw_seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = ap.parse_args()

    prefs = [tuple(p) for p in B.simplex_grid(args.simplex_side)]
    specs = [(r, None) for r in args.readouts] + [("dim", b) for b in args.budgets]
    out_dir = args.out or f"reprobe_{datetime.date.today():%Y%m%d}_readout_budget"
    os.makedirs(out_dir, exist_ok=True)
    print(f"family={args.family}  data={args.data_dir}  -> {out_dir}/")
    print(f"{len(prefs)} preferences x {len(specs)} read-outs "
          f"({', '.join(f'{r}@{b}' if b else r for r, b in specs)}) x {len(TASKS)} tasks")

    arms = args.arms if args.family == "steer" else ["factorcl"]
    for arm in arms:
        for seed in args.seeds:
            if args.family == "steer":
                enc_dir = os.path.join(args.parts_root, f"{arm}_s{seed}", STEER_METHOD)
                loader = lambda d: S.load_checkpoint(d, args.device, args.latent_dim,
                                                     args.proj_dim)
            else:
                enc_dir = os.path.join(args.factorcl_root,
                                       f"corr00_factorcl_heads_s{seed}", "factorcl_heads")
                loader = lambda d: load_factorcl(d, args.device, args.latent_dim)
            if not os.path.isdir(enc_dir):
                print(f"  [{arm} s{seed}] no checkpoint at {enc_dir} -- skipping")
                continue
            dst = os.path.join(out_dir, f"{arm}_s{seed}.json")
            if os.path.exists(dst):
                print(f"  [{arm} s{seed}] already done -- {dst}")
                continue
            print(f"\n  [{arm} s{seed}] {enc_dir}", flush=True)
            model = loader(enc_dir)
            res = run_checkpoint(model, args.data_dir, args.device, args.batch_size,
                                 args.workers, prefs, specs, args.kshots,
                                 args.draw_seeds)
            json.dump({"arm": arm, "seed": seed, "family": args.family,
                       "enc_dir": enc_dir, "data_dir": args.data_dir,
                       "kshots": args.kshots, "draw_seeds": args.draw_seeds,
                       "specs": [[r, b] for r, b in specs],
                       "preferences": [list(p) for p in prefs], **res},
                      open(dst, "w"), indent=2)
    print(f"\nwrote -> {out_dir}/")


if __name__ == "__main__":
    main()
