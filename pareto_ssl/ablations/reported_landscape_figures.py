#!/usr/bin/env python3
"""Figures for the reviewer response: the reported landscape + its controls.

  fig1_reported_landscape.pdf   the three simplex heatmaps of the reported M=15
                                dim-readout landscape, Pearson r on each panel
  fig2_direction.pdf            accuracy vs its own coordinate, seed mean with
                                the per-level means that establish monotonicity,
                                one line per pretraining arm so the preference-
                                BLIND control is visible on the same axes
  fig3_corr3x3.pdf              the full 3x3 Pearson matrix per arm; the claim
                                needs a positive diagonal AND negative off-diag
Everything is read from the stored results_readout_dim.json files.
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reported_landscape_stats import (CNAME, CO, FAMILIES, SEEDS, TASKS,  # noqa
                                      TNICE, VX, load, pear)

V_R, V_U1, V_U2 = (np.array([0.5, 3 ** 0.5 / 2]), np.array([0.0, 0.0]),
                   np.array([1.0, 0.0]))
ARMS = [("abl_neither_m5", "Neither\n(blind enc, uniform loss)"),
        ("abl_loss_only_m5", "Loss-only\n(blind enc, weighted loss)"),
        ("abl_lora_only_m5", "LoRA-only\n(cond enc, uniform loss)"),
        ("abl_full_m5", "Full STEER\n(cond enc, weighted loss)")]


def bary(prefs):
    P = np.array([p[0] * V_R + p[1] * V_U1 + p[2] * V_U2 for p in prefs])
    return P[:, 0], P[:, 1]


def fig1(fam, out):
    D = load(fam); prefs = D[SEEDS[0]][0]
    x, y = bary(prefs); tri = mtri.Triangulation(x, y)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    for ax, t in zip(axes, TASKS):
        z = np.mean([D[s][1][t] for s in SEEDS], 0)
        r = np.mean([pear([p[CO[t]] for p in prefs], D[s][1][t]) for s in SEEDS])
        tc = ax.tripcolor(tri, z, shading="gouraud", cmap="viridis")
        ax.scatter(x, y, s=20, c="w", edgecolors="k", linewidths=0.6, zorder=3)
        iv = prefs.index(VX[t])
        ax.scatter([x[iv]], [y[iv]], s=150, marker="*", c="crimson",
                   edgecolors="k", linewidths=0.6, zorder=4)
        for (vx, vy), lab in ((V_R, r"$\lambda_R$"), (V_U1, r"$\lambda_{U_1}$"),
                              (V_U2, r"$\lambda_{U_2}$")):
            ax.annotate(lab, (vx, vy), ha="center",
                        va="bottom" if vy > 0 else "top", fontsize=10)
        ax.plot(*zip(V_R, V_U1, V_U2, V_R), color="k", lw=0.9)
        ax.set_axis_off()
        ax.set_title(f"{TNICE[t]}   (target coord {CNAME[CO[t]]})\n"
                     f"Pearson $r$ = {r:+.3f}   range {z.max()-z.min():.1f} pp\n"
                     f"★ = own vertex, {z[iv]:.2f} %", fontsize=9)
        fig.colorbar(tc, ax=ax, fraction=0.045, label="1-shot test acc (%)")
    fig.suptitle("Reported Trifeature landscape (M=15, adaptive `dim` read-out, "
                 "1-shot, 5 seeds): each factor peaks at its own vertex",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, format="pdf"); plt.close(fig)


def fig2(out):
    fams = [("reported_m15", "Reported STEER (M=15)")] + ARMS
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    for ax, t in zip(axes, TASKS):
        for fam, nice in fams:
            D = load(fam); prefs = D[SEEDS[0]][0]
            per = []
            for lv in levels:
                idx = [i for i, p in enumerate(prefs) if abs(p[CO[t]] - lv) < 1e-9]
                per.append(np.mean([np.mean(D[s][1][t][idx]) for s in SEEDS]))
            r = np.mean([pear([p[CO[t]] for p in prefs], D[s][1][t]) for s in SEEDS])
            blind = "blind" in nice
            ax.plot(levels, per, marker="s" if blind else "o",
                    ls="--" if blind else "-", lw=2.0 if fam == "reported_m15" else 1.2,
                    label=f"{nice.replace(chr(10),' ')}  r={r:+.2f}")
        ax.set_xlabel(CNAME[CO[t]]); ax.set_title(TNICE[t], fontsize=10)
        ax.grid(alpha=0.3)
        if t == "share":
            ax.set_ylabel("1-shot test acc (%), seed mean")
        ax.legend(fontsize=6.2, loc="upper left")
    fig.suptitle("Direction of change along each preference coordinate. Dashed = "
                 "preference-BLIND encoder: it reproduces the same monotone rise",
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, format="pdf"); plt.close(fig)


def fig3(out):
    fams = [("reported_m15", "Reported STEER\n(M=15)")] + ARMS
    fig, axes = plt.subplots(1, len(fams), figsize=(3.1 * len(fams), 3.7))
    for ax, (fam, nice) in zip(np.atleast_1d(axes), fams):
        D = load(fam); prefs = D[SEEDS[0]][0]
        M = np.zeros((3, 3)); S = np.zeros((3, 3))
        for ci in range(3):
            for tj, t in enumerate(TASKS):
                v = [pear([p[ci] for p in D[s][0]], D[s][1][t]) for s in SEEDS]
                M[ci, tj], S[ci, tj] = np.mean(v), np.std(v, ddof=1)
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i,j]:+.2f}\n±{S[i,j]:.2f}", ha="center",
                        va="center", fontsize=7,
                        color="w" if abs(M[i, j]) > 0.55 else "k")
        ax.set_xticks(range(3), [TNICE[t] for t in TASKS], fontsize=7, rotation=20)
        ax.set_yticks(range(3), [CNAME[i] for i in range(3)], fontsize=8)
        ax.set_title(nice, fontsize=8.5)
    fig.colorbar(im, ax=np.atleast_1d(axes).tolist(), fraction=0.02,
                 label="Pearson r (mean over 5 seeds)")
    fig.suptitle("Preference coordinate × factor, r over the 15 operating points. "
                 "Positive diagonal, negative off-diagonal — in every arm, "
                 "conditioned or not.", fontsize=9.5)
    fig.savefig(out, format="pdf", bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Output_local/reprobe_20261118_audit/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig1("reported_m15", os.path.join(a.out, "fig1_reported_landscape.pdf"))
    fig2(os.path.join(a.out, "fig2_direction.pdf"))
    fig3(os.path.join(a.out, "fig3_corr3x3.pdf"))
    print(f"figures -> {a.out}")


if __name__ == "__main__":
    main()
