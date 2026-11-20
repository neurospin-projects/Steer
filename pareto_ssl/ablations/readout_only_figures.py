#!/usr/bin/env python3
"""Figures for the readout-only control, drawn from families_15pt.csv.

Reads the CSV that readout_only_control.py writes, so the deliverable is what is
plotted -- a figure that disagreed with the CSV would be a bug, not a style choice.

Style is inherited from crosslambda_figure.py: the 15 preferences are put in
`band_order` (R-dominant block, then U1-dominant, then U2-dominant, each sorted by
its dominant weight), with white/grey rules at the band boundaries, so the x axis
reads as three interpretable blocks instead of the simplex_grid raster order.

Usage:
    python3 pareto_ssl/ablations/readout_only_figures.py reprobe_20261108_readout_only
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "pareto_ssl"))
from trifeature.crosslambda_figure import band_order  # noqa: E402

# Readout-only families are the reviewer's proposal; Full is ours. Colour encodes
# that split: greys/blues for fixed-encoder controls, red for Full STEER.
STYLE = {
    "Readout-only (Neither)":   dict(color="#1f77b4", marker="o", ls="-",  lw=1.8, z=3),
    "Readout-only (Loss-only)": dict(color="#17becf", marker="s", ls="--", lw=1.5, z=2),
    "LoRA-only (diagonal)":     dict(color="#999999", marker="^", ls=":",  lw=1.3, z=1),
    "Full STEER (diagonal)":    dict(color="#d62728", marker="D", ls="-",  lw=2.0, z=4),
}
TRI_NICE = {"share": "Shape (R)", "unique1": "Deformation (U1)",
            "unique2": "Texture (U2)"}
MOSEI_ORDER = ["sentiment", "happy", "sad", "disgust", "anger"]


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            r["acc_pp"] = float(r["acc_pp"])
            for k in ("lam_R", "lam_U1", "lam_U2"):
                r[k] = float(r[k])
            r["seed"] = int(r["seed"])
            rows.append(r)
    return rows


def curves(rows, dataset, task):
    """-> {family: (prefs, mean_over_seeds, sd_over_seeds)} in band order."""
    sel = [r for r in rows if r["dataset"] == dataset and r["task"] == task]
    by = defaultdict(dict)
    for r in sel:
        by[r["family"]].setdefault(r["seed"], []).append(
            ((r["lam_R"], r["lam_U1"], r["lam_U2"]), r["acc_pp"]))
    out, prefs_ref = {}, None
    for fam, per_seed in by.items():
        mats = []
        for s in sorted(per_seed):
            pts = per_seed[s]
            prefs = [p for p, _ in pts]
            if prefs_ref is None:
                prefs_ref = prefs
                order = band_order(prefs)
            # The CSV preserves write order, which is the band order used when it
            # was written; re-derive it anyway so the figure cannot silently
            # depend on row order.
            idx = {p: i for i, (p, _) in enumerate(pts)}
            mats.append([pts[idx[prefs_ref[j]]][1] for j in range(len(prefs_ref))])
        A = np.array(mats, float)
        out[fam] = (A.mean(axis=0), A.std(axis=0, ddof=1) if len(A) > 1 else A[0] * 0)
    order = band_order(prefs_ref)
    return prefs_ref, order, {f: (m[order], s[order]) for f, (m, s) in out.items()}


def band_edges(prefs, order):
    doms = [max(range(3), key=lambda k: prefs[i][k]) for i in order]
    return [b - 0.5 for b in range(1, len(doms)) if doms[b] != doms[b - 1]]


def panel(ax, prefs, order, cur, title, ylabel, show_legend=False):
    x = np.arange(len(order))
    for fam in STYLE:
        if fam not in cur:
            continue
        m, s = cur[fam]
        st = STYLE[fam]
        ax.plot(x, m, color=st["color"], marker=st["marker"], ls=st["ls"],
                lw=st["lw"], ms=3.5, zorder=st["z"], label=fam)
        ax.fill_between(x, m - s, m + s, color=st["color"], alpha=0.13,
                        lw=0, zorder=st["z"] - 0.5)
    for e in band_edges(prefs, order):
        ax.axvline(e, color="0.75", lw=0.8, ls="-", zorder=0)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(r"$\lambda_{read}$   (R-band | U1-band | U2-band)", fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xticks([])
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    if show_legend:
        ax.legend(fontsize=7.5, framealpha=0.9, loc="best")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    args = ap.parse_args()
    rows = load(os.path.join(args.root, "families_15pt.csv"))
    stats = json.load(open(os.path.join(args.root, "stats.json")))

    # ---------------------------------------------------------------- Trifeature
    tasks = ["share", "unique1", "unique2"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))
    for ci, t in enumerate(tasks):
        prefs, order, cur = curves(rows, "trifeature", t)
        panel(axes[ci], prefs, order, cur, TRI_NICE[t],
              "probe accuracy (%)" if ci == 0 else None, show_legend=(ci == 0))
    ax = axes[3]
    hv = stats["tri_hv"]
    fams = [f for f in STYLE if f in hv]
    for i, f in enumerate(fams):
        v = np.array(hv[f]["hv"], float)
        ax.bar(i, v.mean(), yerr=v.std(ddof=1), color=STYLE[f]["color"],
               alpha=0.65, capsize=4, width=0.62, zorder=2)
        ax.plot(np.full(len(v), i) + np.linspace(-0.13, 0.13, len(v)), v, "k.",
                ms=4, zorder=3)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([f.replace(" (", "\n(") for f in fams], fontsize=7.5)
    ax.set_ylabel("hypervolume (frac. of $[0,1]^3$)", fontsize=9)
    ax.set_title("3-task Pareto hypervolume\n(dots = seeds)", fontsize=10)
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    ax.tick_params(labelsize=8)
    fig.suptitle("Trifeature — can a preference-INDEPENDENT encoder plus the same "
                 "preference-dependent read-out reproduce Full STEER?  "
                 "(mean over 5 seeds, band = ±1 sd)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.root, f"trifeature_readout_only.{ext}"),
                    dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------- MOSEI
    mt = [t for t in MOSEI_ORDER
          if any(r["dataset"] == "mosei" and r["task"] == t for r in rows)]
    if mt:
        fig, axes = plt.subplots(1, len(mt), figsize=(3.6 * len(mt), 3.7))
        axes = np.atleast_1d(axes)
        for ci, t in enumerate(mt):
            prefs, order, cur = curves(rows, "mosei", t)
            ttl = t + ("  (excluded from headline)" if t == "anger" else "")
            panel(axes[ci], prefs, order, cur, ttl,
                  "test accuracy (%)" if ci == 0 else None, show_legend=(ci == 0))
        fig.suptitle("CMU-MOSEI — readout-only (fixed encoder) vs Full STEER, "
                     "per task (mean over 5 seeds, band = ±1 sd). "
                     "No λ is selected here: the whole simplex is shown.",
                     fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.89])
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.root, f"mosei_readout_only.{ext}"),
                        dpi=160, bbox_inches="tight")
        plt.close(fig)
    print(f"wrote {args.root}/trifeature_readout_only.(png|pdf)"
          + (f" and mosei_readout_only.(png|pdf)" if mt else ""))


if __name__ == "__main__":
    main()
