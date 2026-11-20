#!/usr/bin/env python3
"""MOSEI E2/E3: downstream accuracy per arm with its OWN best read-out, and a
dimension-budget sweep. The MOSEI twin of pareto_ssl/trifeature/readout_budget_probe.py.

WHY THIS EXISTS. On Trifeature the four mechanism arms were indistinguishable in
downstream accuracy at every read-out and every dimension budget, and the
val-selected preference was the correct vertex even for the lambda-blind arms. That
is the reviewers' "preference-independent encoder + preference-dependent read-out"
hypothesis confirmed -- but Trifeature decodes all three factors at 1.000 from the
full block, so it has little room to show a difference. MOSEI does not saturate:
five genuinely different labels share two modalities and accuracy sits well below
ceiling. If encoder conditioning buys anything measurable, this is where it shows.

PROTOCOL. Three disjoint splits, which is what makes selection legitimate:
  fit      = train   (the probe is fitted here; C chosen on a held-out fifth of it,
                      exactly P._lr_predict's rule)
  select   = valid   (the preference AND the read-out are chosen here)
  report   = test    (read once, at the selected cell, never used for any choice)
This is probe_fit="train", the standard linear-evaluation protocol and the mode the
AV-MNIST selection-leak fix settled on. It is NOT the historical probe_fit="valid"
default, under which selecting on valid would be selecting on the fitting split.

Metrics stored per cell: acc, balanced_acc, auc. MOSEI's emotion labels are skewed,
so acc alone is not comparable across tasks; balanced_acc and auc are reported
alongside and the analyzer can select and report on any of them. The probe applies
class_weight="balanced" on a skewed label, as P._lr_predict does.

NOTHING IN probe.py IS MODIFIED. The blocks are rebuilt here with the same algebra
_apply_heads uses for film_mode="simplex_enc_decomp_R":
    R = normalize((proj_v_r(h_v) + proj_t_r(h_t)) / 2),  U1 = proj_v_u(h_v),  U2 = proj_t_u(h_t)
and the read-outs mirror _select_dims, including dim_rand's coordinate seed, so
`dim` at budget 64 reproduces what probe.py calls `dim`. The one thing probe.py
cannot do is vary the budget (it is hardwired to R.shape[-1]=proj_dim), which is
the whole point of E3.

PRE-REGISTERED PREDICTION, so the result cannot be re-read after the fact:
  E2. If conditioning contributes to downstream accuracy, full > neither with the
      gap surviving each arm's own best read-out. A null here means the published
      Delta_enc > 0 does not translate into accuracy on MOSEI either, and the
      mechanism claim should be dropped rather than defended.
  E3. The capacity hypothesis says full - neither GROWS as the budget shrinks and
      is ~0 at the native 64. Flat at every budget = conditioning earns nothing at
      any capacity.
  A lambda-blind arm (neither, loss_only) must show block_drift == 0 EXACTLY: its
  encoder ignores lambda, so h cannot move. A nonzero drift there is a loader bug,
  not a finding.

    python3 pareto_ssl/multibench/mosei_readout_budget.py --arms full --seeds 42
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

# probe.py imports itself absolutely, so the REPO ROOT has to be importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from pareto_ssl.multibench import probe as P  # noqa: E402
from pareto_ssl.multibench import mosei_multitask as MM  # noqa: E402

ARM_DIR = ("simclr_single_per_batch_filmsimplex_enc_decomp_R_loralinear_lc025"
           "_abl{arm}_{variant}_seed{seed}")
FILM = "simplex_enc_decomp_R"


# --------------------------------------------------------------------- read-outs

def _dim_split(weights, D):
    """Largest-remainder allocation of D coordinates across the three blocks.

    Byte-for-byte the rule in probe.py's _apply_heads, lifted out so the budget D
    can be something other than the block width.
    """
    raw = [w * D for w in weights]
    base = [int(x) for x in raw]
    for i in sorted(range(3), key=lambda i: raw[i] - base[i],
                    reverse=True)[:D - sum(base)]:
        base[i] += 1
    return base


def _select(B, n, readout, bi, lam, pca_cache, can_fit):
    if readout == "dim":
        return B[:, :n]
    if readout == "dim_rand":
        # Same generator seeding as probe.py's _select_dims, so the kept
        # coordinates are the same ones the reported numbers used.
        g = torch.Generator().manual_seed(P._DIM_RAND_SEED + 1000 * bi)
        idx = torch.randperm(B.shape[-1], generator=g)[:n].sort().values
        return B[:, idx]
    if readout == "dim_pca":
        key = (tuple(lam), bi)
        if key not in pca_cache:
            if not can_fit:
                raise RuntimeError(f"dim_pca: no basis for {key} and fitting is "
                                   f"disabled on this split -- refusing to fit on test.")
            X = B - B.mean(0, keepdim=True)
            C = (X.T @ X) / max(len(X) - 1, 1)
            _, V = torch.linalg.eigh(C.double())
            pca_cache[key] = (B.mean(0, keepdim=True), V.flip(-1).float())
        mu, V = pca_cache[key]
        return (B - mu) @ V[:, :n]
    raise ValueError(f"unknown readout {readout!r}")


def build_rep(blocks, lam, spec, pca_cache, can_fit):
    R, U1, U2 = blocks
    readout, budget = spec
    if readout == "amp":
        s = [float(np.sqrt(max(w, 0.0))) for w in lam]
        return F.normalize(torch.cat([s[0] * R, s[1] * U1, s[2] * U2], dim=-1),
                           dim=-1).numpy()
    # A read-out named without a budget runs at its NATIVE width, which for the dim
    # family is the block width -- exactly what probe.py does (D = R.shape[-1]).
    ns = _dim_split(lam, budget if budget else R.shape[-1])
    parts = []
    for bi, (blk, n) in enumerate(zip((R, U1, U2), ns)):
        if n <= 0:
            continue
        parts.append(_select(blk, n, readout, bi, lam, pca_cache, can_fit))
    return F.normalize(torch.cat(parts, dim=-1), dim=-1).numpy()


# ------------------------------------------------------------------------ probe

def subsample(n, size, draw):
    """Fixed row subset for a given (size, draw) -- IDENTICAL across arms.

    The seed depends only on size and draw, never on the arm, the preference or the
    read-out, so every arm's probe is fitted on the SAME labelled rows. Without that
    the arm contrast would partly measure which rows each arm happened to get.
    """
    if size is None or size >= n:
        return None
    rng = np.random.default_rng(10_000 * draw + size)
    return rng.choice(n, size=size, replace=False)


def probe_multi(tr_z, tr_l, evals, seed=42):
    """P._lr_predict's protocol, scoring several held-out sets from ONE fit.

    Identical to the no-_C_SEL branch of _lr_predict: standard scaler, C tuned on a
    held-out fifth of the fitting split with the same rng seed, class_weight
    balanced on a skewed label, refit on the full fitting split. Only the scoring
    loop is new -- re-fitting once per eval set would be the same number at 3x
    the cost.
    """
    sc = P._scaler()
    tr = sc.fit_transform(tr_z)
    rng = np.random.default_rng(seed)
    n = len(tr)
    val_idx = rng.choice(n, size=max(1, n // 5), replace=False)
    train_idx = np.setdiff1d(np.arange(n), val_idx)
    skew = P._is_skewed(tr_l)
    cw = "balanced" if skew else None
    score = ((lambda c, X, y: balanced_accuracy_score(y, c.predict(X))) if skew
             else (lambda c, X, y: c.score(X, y)))
    grid = P._lr_grid()
    best_C, best_val = grid[0], -1.0
    for C in grid:
        c = LogisticRegression(C=C, max_iter=1000, random_state=seed, class_weight=cw)
        c.fit(tr[train_idx], tr_l[train_idx])
        v = score(c, tr[val_idx], tr_l[val_idx])
        if v > best_val:
            best_val, best_C = v, C
    clf = LogisticRegression(C=best_C, max_iter=1000, random_state=seed, class_weight=cw)
    clf.fit(tr, tr_l)
    out = {}
    for name, z, l in evals:
        X = sc.transform(z)
        pred = clf.predict(X)
        l = np.asarray(l).reshape(-1)
        auc = float("nan")
        try:
            if len(np.unique(l)) == 2:
                auc = float(roc_auc_score(l, clf.predict_proba(X)[:, 1])) * 100.0
        except Exception:
            pass
        out[name] = {"acc": float((pred == l).mean()) * 100.0,
                     "balanced_acc": float(balanced_accuracy_score(l, pred)) * 100.0,
                     "auc": auc}
    return out, float(best_C)


# ------------------------------------------------------------------ one run

@torch.no_grad()
def blocks_at(h_v, h_t, heads, device, chunk=512):
    """R / U1 / U2 at FULL width, exactly as _apply_heads builds them."""
    pv_r, pt_r, pv_u, pt_u = heads
    Rs, U1s, U2s = [], [], []
    for i in range(0, len(h_v), chunk):
        hv = h_v[i:i + chunk].to(device)
        ht = h_t[i:i + chunk].to(device)
        R = F.normalize((pv_r(hv) + pt_r(ht)) / 2.0, dim=-1)
        Rs.append(R.cpu()); U1s.append(pv_u(hv).cpu()); U2s.append(pt_u(ht).cpu())
    return torch.cat(Rs), torch.cat(U1s), torch.cat(U2s)


def run_checkpoint(enc_dir, args, prefs, specs, tasks):
    meta = json.load(open(os.path.join(enc_dir, "train_meta.json")))
    sites = meta.get("decomp_R_sites")
    enc_cond = None if sites is None else ("enc" in sites)
    P._MT_TASK[0] = None          # y is the raw 7-vector -> every task from ONE pass
    enc_v, enc_t, pv_r, pt_r, pv_u, pt_u = P._load_models(
        enc_dir, args.approach, args.dataset, args.enc_dim, args.proj_dim,
        args.device, None, None, FILM)
    heads = (pv_r, pt_r, pv_u, pt_u)
    print(f"  decomp_R_sites={sites!r} -> encoder {'CONDITIONED' if enc_cond else 'blind'}",
          flush=True)

    # Labels, once per split: _extract_backbone flattens the (B, 7) target, so it is
    # reshaped back here and binarised per task the way MoseiMultitask._y does.
    def labels_for(flat, task):
        y = np.asarray(flat, dtype=np.float32).reshape(-1, 7)
        return (y[:, MM.task_index(task)] > 0).astype(np.int64)

    splits = ("train", "valid", "test")
    _names = [f"{r}@{b}" if b else r for r, b in specs]
    acc = {t: {s: {"val": [], "test": [], "C": []} for s in _names} for t in tasks}
    fit_sizes = args.fit_sizes
    fit = {t: {s: {str(z): {"val": [], "test": []} for z in fit_sizes}
               for s in _names} for t in tasks}
    h_cache, drift_ref, drift = {}, None, 0.0

    for li, lam in enumerate(prefs):
        # A lambda-blind encoder cannot move with lambda, so h is extracted ONCE and
        # reused. That is both the cheap path and the null control: block_drift must
        # come out exactly 0 for those arms.
        key = tuple(lam) if enc_cond else "blind"
        if key not in h_cache:
            h_cache.clear()
            h_cache[key] = {s: P._extract_backbone(enc_v, enc_t, args.dataset, s,
                                                   args.batch_size, args.device,
                                                   lam=(tuple(lam) if enc_cond else None))
                            for s in splits}
        H = h_cache[key]
        blocks = {s: blocks_at(H[s][0], H[s][1], heads, args.device) for s in splits}
        if drift_ref is None:
            drift_ref = blocks["test"][0].clone()
        else:
            drift = max(drift, float((blocks["test"][0] - drift_ref).abs().max()))

        pca = {}
        for spec in specs:
            name = f"{spec[0]}@{spec[1]}" if spec[1] else spec[0]
            Z = {}
            for s in splits:
                Z[s] = build_rep(blocks[s], lam, spec, pca, can_fit=(s == "train"))
            for task in tasks:
                ys = {s: labels_for(H[s][2], task) for s in splits}
                ev = [("val", Z["valid"], ys["valid"]), ("test", Z["test"], ys["test"])]
                res, bc = probe_multi(Z["train"], ys["train"], ev)
                acc[task][name]["val"].append(res["val"])
                acc[task][name]["test"].append(res["test"])
                acc[task][name]["C"].append(bc)
                # FITTING-SET-SIZE SWEEP. The published MOSEI protocol fits the probe
                # on VALID (1869 rows); this script fits on TRAIN (16265), 8.7x more
                # labels. If STEER's contribution is making a factor linearly
                # accessible with FEW labels, a probe handed 8.7x the labels is the
                # wrong instrument: it can recover from any representation and the arm
                # contrast washes out. Sweeping the fitting-set size turns that from
                # an excuse into a measurement, with the full split as one end of the
                # sweep so the two regimes are read off one run.
                for sz in fit_sizes:
                    key = str(sz)
                    reps = 1 if sz >= len(Z["train"]) else args.draws
                    vv, tt = [], []
                    for dr in range(reps):
                        idx = subsample(len(Z["train"]), sz, dr)
                        zz = Z["train"] if idx is None else Z["train"][idx]
                        ll = ys["train"] if idx is None else ys["train"][idx]
                        if len(np.unique(ll)) < 2:
                            continue
                        r2, _ = probe_multi(zz, ll, ev)
                        vv.append(r2["val"]); tt.append(r2["test"])
                    if not vv:
                        continue
                    fit[task][name][key]["val"].append(
                        {k: float(np.mean([x[k] for x in vv])) for k in vv[0]})
                    fit[task][name][key]["test"].append(
                        {k: float(np.mean([x[k] for x in tt])) for k in tt[0]})
        print(f"    lam={li:2d} ({', '.join(f'{v:.2f}' for v in lam)})  done",
              flush=True)

    return {"arm": meta.get("ablation"), "enc_dir": enc_dir,
            "decomp_R_sites": sites, "enc_cond": enc_cond,
            "preferences": [list(p) for p in prefs],
            "specs": [list(s) for s in specs], "tasks": list(tasks),
            "acc": acc, "fit_sizes": list(fit_sizes), "draws": args.draws,
            "fit": fit, "block_drift": drift,
            "n": {s: int(len(H[s][2]) // 7) for s in splits}}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=["full", "lora_only",
                                                  "loss_only", "neither"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--variant", default="base",
                    help="`base` = 1 preference per batch, which is what the "
                         "reported MOSEI numbers use; `m5` = 5 per batch")
    ap.add_argument("--enc_root", default="pareto_ssl/multibench/results/Output/"
                                          "multibench/mosei_multitask/approach5/ablation")
    ap.add_argument("--dataset", default="mosei_multitask")
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--approach", type=int, default=5)
    ap.add_argument("--enc_dim", type=int, default=40)
    ap.add_argument("--proj_dim", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--simplex_side", type=int, default=5)
    ap.add_argument("--budgets", nargs="+", type=int, default=[8, 16, 32, 64])
    ap.add_argument("--readouts", nargs="+", default=["amp", "dim_rand", "dim_pca"])
    ap.add_argument("--fit_sizes", nargs="*", type=int, default=[],
                    help="probe fitting-set sizes to sweep, e.g. 250 500 1000 2000 "
                         "4000 16265. Empty = no sweep. 1869 is the size the published "
                         "MOSEI protocol fits on.")
    ap.add_argument("--draws", type=int, default=3,
                    help="random subsets averaged per fitting size (the full split is "
                         "deterministic and always uses 1)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = args.out or f"reprobe_{datetime.date.today():%Y%m%d}_mosei_readout_budget"
    os.makedirs(out_dir, exist_ok=True)
    # probe_fit is recorded for provenance; this script owns its own fitting split.
    P._PROBE_FIT[0] = "train"
    prefs = [tuple(p) for p in P.simplex_grid(args.simplex_side)]
    specs = ([(r, None) for r in args.readouts]
             + [("dim", b) for b in args.budgets])
    tasks = args.tasks or MM.USABLE_TASKS
    print(f"dataset={args.dataset} variant={args.variant} -> {out_dir}/")
    print(f"{len(prefs)} preferences x {len(specs)} read-outs x {len(tasks)} tasks")
    print(f"tasks: {', '.join(tasks)}\n", flush=True)

    for arm in args.arms:
        for seed in args.seeds:
            enc_dir = os.path.join(args.enc_root, ARM_DIR.format(
                arm=arm, variant=args.variant, seed=seed))
            if not os.path.isdir(enc_dir):
                print(f"  [skip] missing {enc_dir}")
                continue
            dst = os.path.join(out_dir, f"{arm}_s{seed}.json")
            if os.path.exists(dst):
                print(f"  [{arm} s{seed}] reusing {dst}")
                continue
            print(f"  [{arm} s{seed}] {enc_dir}", flush=True)
            P.reset_readout_state()
            P._RAW_CACHE.clear() if hasattr(P, "_RAW_CACHE") else None
            r = run_checkpoint(enc_dir, args, prefs, specs, tasks)
            r["seed"] = seed
            json.dump(r, open(dst, "w"), indent=2)
            print(f"      block_drift={r['block_drift']:.3e}  n={r['n']}", flush=True)
    print(f"\nwrote -> {out_dir}/")


if __name__ == "__main__":
    main()
