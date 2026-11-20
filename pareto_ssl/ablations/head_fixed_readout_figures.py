#!/usr/bin/env python3
"""Figures + vertex table for head_fixed_readout_probe.py.

Everything is drawn from fixed_readout_measures.csv; nothing is recomputed.
Values are the variational lower bound H(Y) - CE_test in bits, seed-averaged,
because top-1 accuracy saturates on Trifeature.
"""
import argparse
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from head_fixed_readout_analyze import (ARMS, CONFIGS, NICE, TASKS, TNICE,  # noqa
                                        VERTEX, build, load, spearman)

V_R, V_U1, V_U2 = (np.array([0.5, 3 ** 0.5 / 2]), np.array([0.0, 0.0]),
                   np.array([1.0, 0.0]))
COORD_OF = {"share": (r"$\lambda_R$", 0), "unique1": (r"$\lambda_{U_1}$", 1),
            "unique2": (r"$\lambda_{U_2}$", 2)}


def bary(lams):
    P = np.array([l[0] * V_R + l[1] * V_U1 + l[2] * V_U2 for l in lams])
    return P[:, 0], P[:, 1]


def seed_mean(tb, arm, cfg, lams, task):
    v = [[tb[(arm, cfg, s)][task][l] for l in lams]
         for (a, c, s) in tb if a == arm and c == cfg]
    return np.mean(np.array(v), 0)


def fig_simplex(tb, lams, cfg, out):
    x, y = bary(lams)
    tri = mtri.Triangulation(x, y)
    arms = [a for a in ARMS if any(k[0] == a and k[1] == cfg for k in tb)]
    fig, axes = plt.subplots(len(arms), 3, figsize=(12.6, 3.5 * len(arms)))
    axes = np.atleast_2d(axes)
    for ri, arm in enumerate(arms):
        for ci, task in enumerate(TASKS):
            ax = axes[ri, ci]
            z = seed_mean(tb, arm, cfg, lams, task)
            tc = ax.tripcolor(tri, z, shading="gouraud", cmap="viridis")
            ax.scatter(x, y, s=14, c="w", edgecolors="k", lw=0.5, zorder=3)
            for (vx, vy), lab in ((V_R, r"$\lambda_R$"), (V_U1, r"$\lambda_{U_1}$"),
                                  (V_U2, r"$\lambda_{U_2}$")):
                ax.annotate(lab, (vx, vy), ha="center",
                            va="bottom" if vy > 0 else "top", fontsize=9)
            ax.plot(*zip(V_R, V_U1, V_U2, V_R), color="k", lw=0.8)
            ax.set_axis_off()
            ax.set_title(f"{TNICE[task]}   range {z.max() - z.min():.4f} bits",
                         fontsize=8.5)
            fig.colorbar(tc, ax=ax, fraction=0.045)
        axes[ri, 0].text(-0.12, 0.5, NICE[arm], transform=axes[ri, 0].transAxes,
                         rotation=90, va="center", ha="center", fontsize=8.5)
    fig.suptitle(f"Fixed readout `{cfg}` — downstream information across the "
                 f"2-simplex, $I_{{LB}}$ (bits), seed mean of 5", fontsize=11)
    fig.tight_layout(rect=(0.015, 0, 1, 0.965))
    fig.savefig(out, format="pdf"); plt.close(fig)


def fig_scatter(tb, lams, out):
    arms = [a for a in ARMS if any(k[0] == a for k in tb)]
    fig, axes = plt.subplots(len(CONFIGS), 3, figsize=(12.4, 3.4 * len(CONFIGS)))
    for ri, cfg in enumerate(CONFIGS):
        for ci, task in enumerate(TASKS):
            ax = axes[ri, ci]
            xlab, c = COORD_OF[task]
            cv = np.array([l[c] for l in lams])
            for ai, arm in enumerate(arms):
                if not any(k[0] == arm and k[1] == cfg for k in tb):
                    continue
                z = seed_mean(tb, arm, cfg, lams, task)
                ax.scatter(cv + 0.010 * ai, z, s=20,
                           label=NICE[arm].split(" (")[0])
                o = np.argsort(cv)
                ax.plot(cv[o], z[o], lw=0.7, alpha=0.4)
            ax.set_xlabel(xlab, fontsize=9)
            ax.set_title(f"{cfg} — {TNICE[task]}", fontsize=9)
            ax.grid(alpha=0.25)
            if ci == 0:
                ax.set_ylabel("$I_{LB}$ (bits)")
            if ri == 0 and ci == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Downstream information vs the coordinate that is supposed to "
                 "control it (fixed readout, preference acts only in the encoder)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out, format="pdf"); plt.close(fig)


def fig_corr(stats, out):
    lc = [r"$\lambda_R$", r"$\lambda_{U_1}$", r"$\lambda_{U_2}$"]
    lm = ["Shape", "Deformation", "Texture"]
    keys = [(a, c) for c in CONFIGS for a in ("lora_only", "full")
            if f"{a}|{c}" in stats["mi"]["corr"]]
    fig, axes = plt.subplots(len(CONFIGS), 2, figsize=(7.6, 3.5 * len(CONFIGS)))
    for ax, (arm, cfg) in zip(axes.ravel(), keys):
        M = np.array(stats["mi"]["corr"][f"{arm}|{cfg}"]["mean"])
        S = np.array(stats["mi"]["corr"][f"{arm}|{cfg}"]["sd"])
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:+.2f}\n$\\pm${S[i, j]:.2f}",
                        ha="center", va="center", fontsize=7.5,
                        color="k" if abs(M[i, j]) < 0.6 else "w")
        ax.set_xticks(range(3)); ax.set_xticklabels(lm, fontsize=8)
        ax.set_yticks(range(3)); ax.set_yticklabels(lc, fontsize=9)
        ax.set_title(f"{NICE[arm].split(' (')[0]} — {cfg}", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.045)
    fig.suptitle("Spearman $\\rho$(preference coordinate, downstream $I_{LB}$)\n"
                 "the claim is the POSITIVE diagonal; $|\\rho|\\geq0.52$ is "
                 "p<0.05 at n=15", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(out, format="pdf"); plt.close(fig)


def vertex_table(stats, d):
    hdr = ["config", "arm", "vertex", "Shape", "Deformation", "Texture"]
    lines, rows = ["| " + " | ".join(hdr) + " |",
                   "|" + "---|" * len(hdr)], []
    for cfg in CONFIGS:
        for arm in ARMS:
            k = f"{arm}|{cfg}"
            if k not in stats["mi"]["vertices"]:
                continue
            for vn in TASKS:
                v = stats["mi"]["vertices"][k][vn]
                r = [cfg, arm, f"lam_{ {'share':'R','unique1':'U1','unique2':'U2'}[vn] }=1"]
                r += [f"{v[t][0]:.4f} ± {v[t][1]:.4f}" for t in TASKS]
                rows.append(r); lines.append("| " + " | ".join(r) + " |")
    open(os.path.join(d, "vertex_table.md"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(d, "vertex_table.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_head_fixed")
    a = ap.parse_args()
    rows = load(os.path.join(a.dir, "fixed_readout_measures.csv"))
    tb, lams = build(rows, "mi_lb_bits")
    stats = json.load(open(os.path.join(a.dir, "stats_fixed_readout.json")))
    fd = os.path.join(a.dir, "figures"); os.makedirs(fd, exist_ok=True)
    for cfg in CONFIGS:
        fig_simplex(tb, lams, cfg, os.path.join(fd, f"simplex_{cfg}.pdf"))
    fig_scatter(tb, lams, os.path.join(fd, "scatter_vs_coordinate.pdf"))
    fig_corr(stats, os.path.join(fd, "spearman_3x3.pdf"))
    vertex_table(stats, a.dir)
    print("wrote figures and vertex_table.{md,csv} ->", a.dir)


if __name__ == "__main__":
    main()
