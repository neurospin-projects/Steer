#!/usr/bin/env python3
"""Figures + tables for the encoder-level information analysis (section 7).

All panels are drawn from per_lambda_measures.csv; nothing is recomputed.
Values are the variational lower bound H(Y) - CE_test in bits, seed-averaged.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from encoder_information_analyze import (ARMS, NICE, VERTEX, build, load,
                                         targeted, spearman)

V_R, V_U1, V_U2 = np.array([0.5, 3 ** 0.5 / 2]), np.array([0.0, 0.0]), np.array([1.0, 0.0])
MEAS = [("shared", r"shared: $\min(I_{LB}(h_1;R),\,I_{LB}(h_2;R))$", r"$\lambda_R$", 0),
        ("deform_h1", r"$I_{LB}(h_1;U_1\mid R)$  deformation", r"$\lambda_{U1}$", 1),
        ("texture_h2", r"$I_{LB}(h_2;U_2\mid R)$  texture", r"$\lambda_{U2}$", 2)]


def bary(lams):
    P = np.array([l[0] * V_R + l[1] * V_U1 + l[2] * V_U2 for l in lams])
    return P[:, 0], P[:, 1]


def seed_mean(tbls, arm, lams, measure):
    vals = [targeted(tbls[(arm, s)], lams)[measure]
            for (a, s) in tbls if a == arm]
    return np.mean(np.array(vals), 0)


def fig_simplex(tbls, lams, arms, out):
    x, y = bary(lams)
    tri = mtri.Triangulation(x, y)
    fig, axes = plt.subplots(len(arms), 3, figsize=(12.6, 3.6 * len(arms)))
    axes = np.atleast_2d(axes)
    for ri, arm in enumerate(arms):
        for ci, (m, title, _, _) in enumerate(MEAS):
            ax = axes[ri, ci]
            z = seed_mean(tbls, arm, lams, m)
            rng = z.max() - z.min()
            tc = ax.tripcolor(tri, z, shading="gouraud", cmap="viridis")
            ax.scatter(x, y, s=16, c="w", edgecolors="k", linewidths=0.5, zorder=3)
            for (vx, vy), lab in ((V_R, r"$\lambda_R$"), (V_U1, r"$\lambda_{U1}$"),
                                  (V_U2, r"$\lambda_{U2}$")):
                ax.annotate(lab, (vx, vy), ha="center",
                            va="bottom" if vy > 0 else "top", fontsize=9)
            ax.plot(*zip(V_R, V_U1, V_U2, V_R), color="k", lw=0.8)
            ax.set_axis_off()
            ax.set_title(f"{title}\nrange {rng:.3f} bits", fontsize=8)
            fig.colorbar(tc, ax=ax, fraction=0.045)
        axes[ri, 0].text(-0.12, 0.5, NICE[arm], transform=axes[ri, 0].transAxes,
                         rotation=90, va="center", ha="center", fontsize=9)
    fig.suptitle("Encoder-level information across the 2-simplex "
                 "(frozen h, no read-out) — seed mean, 5 seeds", fontsize=11)
    fig.tight_layout(rect=(0.015, 0, 1, 0.97))
    fig.savefig(out, format="pdf"); plt.close(fig)


def fig_scatter(tbls, lams, arms, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for ci, (m, title, xlab, coord) in enumerate(MEAS):
        ax = axes[ci]
        cv = np.array([l[coord] for l in lams])
        for arm in arms:
            z = seed_mean(tbls, arm, lams, m)
            ax.scatter(cv + 0.012 * arms.index(arm), z, s=22, label=NICE[arm].split(" (")[0])
            o = np.argsort(cv)
            ax.plot(cv[o], z[o], lw=0.7, alpha=0.4)
        ax.set_xlabel(xlab); ax.set_title(title, fontsize=9)
        if ci == 0:
            ax.set_ylabel("lower bound (bits)"); ax.legend(fontsize=7)
    fig.suptitle("Targeted information vs its own preference coordinate", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, format="pdf"); plt.close(fig)


def fig_corr(stats, arms, out):
    labs_c = [r"$\lambda_R$", r"$\lambda_{U1}$", r"$\lambda_{U2}$"]
    labs_m = ["shared", "deform($h_1$)", "texture($h_2$)"]
    fig, axes = plt.subplots(1, len(arms), figsize=(3.4 * len(arms), 3.6))
    axes = np.atleast_1d(axes)
    for ax, arm in zip(axes, arms):
        M = np.array(stats["mi"]["corr"][arm]["mean"])
        S = np.array(stats["mi"]["corr"][arm]["sd"])
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(3):
            for j in range(3):
                v = M[i, j]
                ax.text(j, i, "n/a" if np.isnan(v) else f"{v:+.2f}\n±{S[i, j]:.2f}",
                        ha="center", va="center", fontsize=7,
                        color="w" if abs(v) > 0.55 else "k")
        ax.set_xticks(range(3), labs_m, fontsize=7, rotation=20)
        ax.set_yticks(range(3), labs_c, fontsize=8)
        ax.set_title(NICE[arm].split(" (")[0], fontsize=9)
    fig.colorbar(im, ax=axes.tolist(), fraction=0.02, label="Spearman ρ (mean over seeds)")
    fig.suptitle("Preference coordinate × encoder-level information, ρ over the 15 preferences",
                 fontsize=10)
    fig.savefig(out, format="pdf", bbox_inches="tight"); plt.close(fig)


def table_vertices(stats, arms, out_csv, out_md):
    rows = []
    for arm in arms:
        for vn in ("share", "unique1", "unique2"):
            c = stats["mi"]["vertices"][arm][vn]
            rows.append({"arm": arm, "vertex": vn,
                         "lambda": str(VERTEX[vn]),
                         "shared_mean": round(c["shared"][0], 4),
                         "shared_sd": round(c["shared"][1], 4),
                         "deform_h1_mean": round(c["deform_h1"][0], 4),
                         "deform_h1_sd": round(c["deform_h1"][1], 4),
                         "texture_h2_mean": round(c["texture_h2"][0], 4),
                         "texture_h2_sd": round(c["texture_h2"][1], 4)})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(out_md, "w") as f:
        f.write("| arm | vertex | shared | deform(h1) | texture(h2) |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['arm']} | {r['vertex']} | "
                    f"{r['shared_mean']:.4f} ± {r['shared_sd']:.4f} | "
                    f"{r['deform_h1_mean']:.4f} ± {r['deform_h1_sd']:.4f} | "
                    f"{r['texture_h2_mean']:.4f} ± {r['texture_h2_sd']:.4f} |\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_encoder_info")
    a = ap.parse_args()
    rows = load(os.path.join(a.dir, "per_lambda_measures.csv"))
    stats = json.load(open(os.path.join(a.dir, "stats.json")))
    tbls, lams = build(rows, "mi_lb_bits")
    arms = [x for x in ARMS if any(k[0] == x for k in tbls)]
    fd = os.path.join(a.dir, "figures"); os.makedirs(fd, exist_ok=True)
    fig_simplex(tbls, lams, arms, os.path.join(fd, "simplex_heatmaps.pdf"))
    fig_scatter(tbls, lams, arms, os.path.join(fd, "measure_vs_coordinate.pdf"))
    fig_corr(stats, arms, os.path.join(fd, "spearman_3x3.pdf"))
    table_vertices(stats, arms, os.path.join(a.dir, "vertex_table.csv"),
                   os.path.join(a.dir, "vertex_table.md"))
    print(f"figures -> {fd}")


if __name__ == "__main__":
    main()
