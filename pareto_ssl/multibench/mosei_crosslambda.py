#!/usr/bin/env python3
"""MOSEI: encoder-lambda x read-out-lambda matrix, answering "is it just the read-out?"

Same experiment as pareto_ssl/trifeature/crosslambda_figure.py, on MOSEI. The two
lambdas are treated as independent variables:

    lambda_enc   -> _extract_backbone(..., lam=lambda_enc)   rows
    lambda_read  -> _apply_heads(..., lam=lambda_read)        columns

probe.py already takes those as separate arguments, so nothing in it needs
changing: this script imports it and drives the two loops itself.

    Delta_read = mean over ROWS of (max - min along that row)
    Delta_enc  = mean over COLUMNS of (max - min down that column)

Delta_enc > 0 is direct evidence that the encoder contributes beyond dimension
allocation. Delta_enc = 0 would mean the whole front is the read-out.

PROTOCOL. Deliberately the `matched` rule every lambda-method in this project is
reported under: probe fitted on the split named by --probe_fit (default valid,
the project default), C tuned inside _lr_accuracy, plain top-1 on test. No lambda
selection happens here -- the point is to report the entire 15x15 matrix, not to
pick a winner from it.

WHAT IS AND IS NOT AVAILABLE ON MOSEI. The 5-seed checkpoints are the enc arm
(`simplex_enc_decomp_R`), i.e. full STEER. There is no trained lambda-blind arm
on MOSEI, so the Delta_enc = 0 control row cannot be produced here the way it can
on Trifeature. That does not weaken the positive result: Delta_enc > 0 on a
conditioned encoder refutes "read-out only" on its own. The control arm is
corroboration, and needs `--ablation neither` training runs on MOSEI first.

Usage (one arm, all seeds, every usable task):
    python3 pareto_ssl/multibench/mosei_crosslambda.py \
        --enc_root pareto_ssl/multibench/results/Output/multibench/mosei_multitask/approach5 \
        --pattern 'simclr_single_per_batch_filmsimplex_enc_decomp_R_loralinear_lc025_base_seed*'
"""
import argparse
import datetime
import glob
import json
import os
import statistics as st
import sys

import numpy as np

# probe.py imports itself absolutely (`from pareto_ssl.multibench...`), so the REPO
# ROOT has to be importable -- adding only this file's directory makes `import probe`
# succeed and then fail inside it on the first absolute import.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from pareto_ssl.multibench import probe as P  # noqa: E402
# simplex_grid / usable_tasks / is_multitask_dataset are imported INTO probe's
# namespace rather than defined there, so P.<name> is the right access path.


def _label(lam):
    return "(" + ",".join(f"{x:.2f}" for x in lam) + ")"


def one_checkpoint(enc_dir, dataset, approach, enc_dim, proj_dim, batch_size,
                   device, film_mode, task, fit_split, metric="acc"):
    """-> {"preferences": [...], "acc": [[...]]} with rows = lambda_enc.

    metric names the scalar stored in the grid. "acc" is top-1 and keeps the
    cheap _lr_accuracy path. The others come from _lr_metrics, which fits the
    SAME logistic probe and only reads a different number off it -- "auc" is the
    one the per-task preference table in the paper reports, and on labels with a
    20-50% positive rate it does not have to agree in sign with top-1. The grid
    key stays "acc" whatever the metric, so every downstream reader is unchanged;
    the metric is recorded next to it.
    """
    P._MT_TASK[0] = task
    enc_v, enc_t, pv_r, pt_r, pv_u, pt_u = P._load_models(
        enc_dir, approach, dataset, enc_dim, proj_dim, device, None, None, film_mode)
    grid = [tuple(p) for p in P.simplex_grid(P._SIMPLEX_SIDE[0])]

    # The backbone is the expensive part and depends ONLY on lambda_enc, so it is
    # extracted once per row and reused for all 15 read-out columns. That makes the
    # 225-cell matrix cost the same number of encoder passes as the ordinary
    # 15-point sweep; only the cheap head applications and probe fits multiply.
    acc = []
    for lam_enc in grid:
        P._PCA_CAN_FIT[0] = (fit_split != "test")
        h_f, ht_f, l_f = P._extract_backbone(enc_v, enc_t, dataset, fit_split,
                                             batch_size, device, lam=lam_enc)
        P._PCA_CAN_FIT[0] = False
        h_e, ht_e, l_e = P._extract_backbone(enc_v, enc_t, dataset, "test",
                                             batch_size, device, lam=lam_enc)
        row = []
        for lam_read in grid:
            P._PCA_CAN_FIT[0] = (fit_split != "test")
            z_f = P._apply_heads(h_f, ht_f, pv_r, pv_u, pt_r, pt_u, lam_read,
                                 device, film_mode=film_mode)
            P._PCA_CAN_FIT[0] = False
            z_e = P._apply_heads(h_e, ht_e, pv_r, pv_u, pt_r, pt_u, lam_read,
                                 device, film_mode=film_mode)
            if metric == "acc":
                row.append(float(P._lr_accuracy(z_f, l_f, z_e, l_e)) * 100.0)
            else:
                row.append(float(P._lr_metrics(z_f, l_f, z_e, l_e)[metric]))
        acc.append(row)
        print(f"      lam_enc={_label(lam_enc)}  "
              f"row[min,max]=({min(row):.2f},{max(row):.2f})", flush=True)
    return {"preferences": [list(p) for p in grid], "acc": acc, "metric": metric,
            "n_fit": int(len(l_f)), "n_test": int(len(l_e))}


def deltas(M):
    M = np.asarray(M)
    return (float(np.mean(M.max(axis=0) - M.min(axis=0))),
            float(np.mean(M.max(axis=1) - M.min(axis=1))))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enc_root", required=True)
    ap.add_argument("--pattern", default="*seed*",
                    help="glob under --enc_root selecting the checkpoints")
    ap.add_argument("--dataset", default="mosei_multitask")
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="default = every usable task of the dataset")
    ap.add_argument("--approach", type=int, default=5)
    ap.add_argument("--enc_dim", type=int, default=40)
    ap.add_argument("--proj_dim", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--film_mode", default="simplex_enc_decomp_R")
    ap.add_argument("--readout", default="dim",
                    help="the read-out under test; `dim` is the reported one")
    ap.add_argument("--probe_fit", default="valid", choices=["valid", "train", "trainval"])
    ap.add_argument("--metric", default="acc", choices=["acc", "auc", "balanced_acc"],
                    help="scalar stored in each cell. acc=top-1 (default). auc is what "
                         "the per-task preference table reports and is the one to use "
                         "when comparing signs against it.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = args.out or f"reprobe_{datetime.date.today():%Y%m%d}_mosei_crosslambda"
    os.makedirs(out_dir, exist_ok=True)
    P._PROBE_FIT[0] = args.probe_fit
    if hasattr(P, "set_readout"):
        P.set_readout(args.readout)
    elif hasattr(P, "_READOUT"):
        P._READOUT[0] = args.readout
    tasks = args.tasks or (P.usable_tasks(args.dataset)
                           if P.is_multitask_dataset(args.dataset) else [None])

    ckpts = sorted(glob.glob(os.path.join(args.enc_root, args.pattern)))
    ckpts = [c for c in ckpts if os.path.isdir(c)]
    if not ckpts:
        raise SystemExit(f"no checkpoints matched {args.enc_root}/{args.pattern}")
    print(f"dataset={args.dataset}  read-out={args.readout}  "
          f"probe_fit={args.probe_fit}  -> {out_dir}/")
    print(f"tasks: {', '.join(str(t) for t in tasks)}")
    print(f"{len(ckpts)} checkpoint(s):")
    for c in ckpts:
        print(f"  {os.path.basename(c)}")

    res = {}
    for task in tasks:
        for c in ckpts:
            tag = f"{os.path.basename(c)}__{task}"
            dst = os.path.join(out_dir, f"{tag}.json")
            if os.path.exists(dst):
                print(f"\n  [{tag}] reusing {dst}")
                r = json.load(open(dst))
            else:
                print(f"\n  [{tag}]", flush=True)
                r = one_checkpoint(c, args.dataset, args.approach, args.enc_dim,
                                   args.proj_dim, args.batch_size, args.device,
                                   args.film_mode, task, args.probe_fit, args.metric)
                r.update(enc_dir=c, task=task, readout=args.readout)
                json.dump(r, open(dst, "w"), indent=2)
            res.setdefault(task, []).append(r)

    print("\n" + "=" * 78)
    print("Delta_enc  = accuracy range when ONLY the encoder lambda moves")
    print("Delta_read = accuracy range when ONLY the read-out lambda moves")
    print("  Delta_enc > 0  =>  the encoder contributes beyond dimension allocation")
    print("=" * 78)
    print(f"\n  {'task':<12}{'n':>3}{'Delta_enc':>20}{'Delta_read':>20}{'enc/read':>11}")
    summary = {}
    for task, runs in res.items():
        de, dr = [], []
        for r in runs:
            a, b = deltas(r["acc"]); de.append(a); dr.append(b)
        sde = f"±{st.stdev(de):.3f}" if len(de) > 1 else ""
        sdr = f"±{st.stdev(dr):.3f}" if len(dr) > 1 else ""
        rat = st.mean(de) / st.mean(dr) if st.mean(dr) else float("nan")
        print(f"  {str(task):<12}{len(runs):>3}{st.mean(de):>12.3f}{sde:<8}"
              f"{st.mean(dr):>12.3f}{sdr:<8}{rat:>11.3f}")
        summary[str(task)] = {"n": len(runs),
                              "delta_enc_mean": st.mean(de), "delta_enc_per_seed": de,
                              "delta_read_mean": st.mean(dr), "delta_read_per_seed": dr,
                              "ratio": rat}

    # heatmap per task, averaged over seeds
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from importlib import util as _u
    _spec = _u.spec_from_file_location(
        "_clf", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "trifeature", "crosslambda_figure.py"))
    _clf = _u.module_from_spec(_spec); _spec.loader.exec_module(_clf)

    tl = list(res)
    fig, axes = plt.subplots(1, len(tl), figsize=(4.6 * len(tl), 4.4), squeeze=False)
    prefs = res[tl[0]][0]["preferences"]
    order = _clf.band_order(prefs)
    doms = [max(range(3), key=lambda k: prefs[i][k]) for i in order]
    for ci, task in enumerate(tl):
        ax = axes[0][ci]
        M = np.mean([np.asarray(r["acc"])[np.ix_(order, order)] for r in res[task]],
                    axis=0)
        im = ax.imshow(M, cmap="viridis", origin="upper", interpolation="nearest")
        d_e, d_r = deltas(M)
        ax.set_title(f"MOSEI — {task}\n$\\Delta_{{enc}}$={d_e:.3f}  "
                     f"$\\Delta_{{read}}$={d_r:.3f}", fontsize=9)
        ax.set_xlabel(r"$\lambda_{read}$", fontsize=8)
        if ci == 0:
            ax.set_ylabel(r"$\lambda_{enc}$", fontsize=9)
        for b in range(1, len(order)):
            if doms[b] != doms[b - 1]:
                ax.axhline(b - 0.5, color="w", lw=0.8)
                ax.axvline(b - 0.5, color="w", lw=0.8)
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    stem = os.path.join(out_dir, "mosei_crosslambda")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=160, bbox_inches="tight")
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    print(f"\nwrote {stem}.png|pdf and {out_dir}/summary.json")


if __name__ == "__main__":
    main()
