#!/usr/bin/env python3
"""Figures + vertex table for the k-shot fixed-readout experiment.

Values are test top-1 (%), averaged over the independent k-shot draws then over
the 5 seeds. The paper's single fixed draw is excluded from every panel and
lives in the report instead.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from head_fixed_readout_kshot_analyze import (ARMS, CONFIGS, NICE, TASKS,  # noqa
                                              TNICE, VERTEX, build, load)

V_R, V_U1, V_U2 = (np.array([0.5, 3 ** 0.5 / 2]), np.array([0.0, 0.0]),
                   np.array([1.0, 0.0]))
COORD_OF = {"share": (r"$\lambda_R$", 0), "unique1": (r"$\lambda_{U_1}$", 1),
            "unique2": (r"$\lambda_{U_2}$", 2)}
COL = {"neither": "#7f8c8d", "loss_only": "#d4a017",
       "lora_only": "#2471a3", "full": "#c0392b"}


def curves(tb, lams, arm, cfg, task):
    ss = sorted({s for (a, c, s) in tb if a == arm and c == cfg})
    return np.array([[np.mean(tb[(arm, cfg, s)][task][l]) for l in lams]
                     for s in ss]) * 100.0


def fig_simplex(tb, lams, cfg, shots, out):
    x = np.array([l[0] * V_R[0] + l[1] * V_U1[0] + l[2] * V_U2[0] for l in lams])
    y = np.array([l[0] * V_R[1] + l[1] * V_U1[1] + l[2] * V_U2[1] for l in lams])
    tri = mtri.Triangulation(x, y)
    arms = [a for a in ARMS if any(k[0] == a and k[1] == cfg for k in tb)]
    fig, axes = plt.subplots(len(arms), 3, figsize=(12.6, 3.5 * len(arms)))
    axes = np.atleast_2d(axes)
    for ri, arm in enumerate(arms):
        for ci, task in enumerate(TASKS):
            ax = axes[ri, ci]
            z = curves(tb, lams, arm, cfg, task).mean(0)
            tc = ax.tripcolor(tri, z, shading="gouraud", cmap="viridis")
            ax.scatter(x, y, s=14, c="w", edgecolors="k", lw=0.5, zorder=3)
            for (vx, vy), lab in ((V_R, r"$\lambda_R$"), (V_U1, r"$\lambda_{U_1}$"),
                                  (V_U2, r"$\lambda_{U_2}$")):
                ax.annotate(lab, (vx, vy), ha="center",
                            va="bottom" if vy > 0 else "top", fontsize=9)
            ax.plot(*zip(V_R, V_U1, V_U2, V_R), color="k", lw=0.8)
            ax.set_axis_off()
            ax.set_title(f"{TNICE[task]}   range {z.max() - z.min():.2f} pp",
                         fontsize=8.5)
            fig.colorbar(tc, ax=ax, fraction=0.045)
        axes[ri, 0].text(-0.12, 0.5, NICE[arm], transform=axes[ri, 0].transAxes,
                         rotation=90, va="center", ha="center", fontsize=8.5)
    fig.suptitle(f"{shots}-shot, fixed readout `{cfg}` — test top-1 (%) across "
                 f"the 2-simplex, seed mean of 5", fontsize=11)
    fig.tight_layout(rect=(0.015, 0, 1, 0.965))
    fig.savefig(out, format="pdf"); plt.close(fig)


def fig_scatter(tb, lams, shots, out):
    arms = [a for a in ARMS if any(k[0] == a for k in tb)]
    fig, axes = plt.subplots(len(CONFIGS), 3, figsize=(12.4, 3.4 * len(CONFIGS)))
    for ri, cfg in enumerate(CONFIGS):
        for ci, task in enumerate(TASKS):
            ax = axes[ri, ci]
            xlab, c = COORD_OF[task]
            cv = np.array([l[c] for l in lams])
            o = np.argsort(cv)
            for arm in arms:
                if not any(k[0] == arm and k[1] == cfg for k in tb):
                    continue
                Y = curves(tb, lams, arm, cfg, task)
                m, sd = Y.mean(0), Y.std(0)
                ax.plot(cv[o], m[o], "-o", ms=3.5, lw=1.4, color=COL[arm],
                        label=NICE[arm].split(" (")[0])
                ax.fill_between(cv[o], (m - sd)[o], (m + sd)[o], color=COL[arm],
                                alpha=0.13, lw=0)
            ax.set_xlabel(xlab, fontsize=9)
            ax.set_title(f"{cfg} — {TNICE[task]}", fontsize=9)
            ax.grid(alpha=0.25)
            if ci == 0:
                ax.set_ylabel("test top-1 (%)")
            if ri == 0 and ci == 0:
                ax.legend(fontsize=7)
    fig.suptitle(f"{shots}-shot: downstream accuracy vs the coordinate that is "
                 f"supposed to control it (fixed readout; band = sd over 5 seeds)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out, format="pdf"); plt.close(fig)


def fig_corr(stats, shots, out):
    lc = [r"$\lambda_R$", r"$\lambda_{U_1}$", r"$\lambda_{U_2}$"]
    lm = ["Shape", "Deformation", "Texture"]
    keys = [(a, c) for c in CONFIGS for a in ("lora_only", "full")]
    fig, axes = plt.subplots(len(CONFIGS), 2, figsize=(7.6, 3.4 * len(CONFIGS)))
    for ax, (arm, cfg) in zip(axes.ravel(), keys):
        k = f"{arm}|{cfg}"
        M = np.array(stats["acc"]["corr"][k]["mean"])
        S = np.array(stats["acc"]["corr"][k]["sd"])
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
    fig.suptitle(f"{shots}-shot Spearman $\\rho$(coordinate, test accuracy)\n"
                 f"the claim is the POSITIVE diagonal; $|\\rho|\\geq0.52$ is "
                 f"p<0.05 at n=15", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(out, format="pdf"); plt.close(fig)


def fig_decay(dirs, out):
    """Amplitude and diagonal rho as the label budget grows."""
    xs, amp, rho = [], {t: [] for t in TASKS}, {t: [] for t in TASKS}
    for lab, d, key in dirs:
        p = os.path.join(d, key)
        if not os.path.exists(p):
            continue
        j = json.load(open(p))["acc"]
        xs.append(lab)
        for t in TASKS:
            amp[t].append(j["range"][f"full|concat768"][t][0] * 100)
        dg = j["corr"]["full|concat768"]["diag"]
        for i, t in enumerate(TASKS):
            rho[t].append(dg[i]["mean"])
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.9))
    xi = np.arange(len(xs))
    for t in TASKS:
        ax[0].plot(xi, amp[t], "-o", label=TNICE[t])
        ax[1].plot(xi, rho[t], "-o", label=f"$\\lambda$→{TNICE[t]}")
    ax[0].set_ylabel("accuracy range across the 15 preferences (pp)")
    ax[0].set_title("Amplitude of the preference effect, Full STEER / concat768",
                    fontsize=9.5)
    ax[1].axhspan(-0.521, 0.521, color="0.85", zorder=0)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("diagonal Spearman $\\rho$"); ax[1].set_ylim(-1, 1)
    ax[1].set_title("Direction of the effect (grey = not significant at n=15)",
                    fontsize=9.5)
    for a in ax:
        a.set_xticks(xi); a.set_xticklabels(xs); a.set_xlabel("label budget")
        a.grid(alpha=0.25); a.legend(fontsize=8)
    fig.suptitle("The preference effect is a LABEL-BUDGET effect for Shape, and "
                 "is absent in the claimed direction for both unique factors",
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, format="pdf"); plt.close(fig)


def vertex_table(stats, d):
    hdr = ["config", "arm", "vertex", "Shape", "Deformation", "Texture"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    rows = []
    for cfg in CONFIGS:
        for arm in ARMS:
            k = f"{arm}|{cfg}"
            if k not in stats["acc"]["vertices"]:
                continue
            for vn in TASKS:
                v = stats["acc"]["vertices"][k][vn]
                r = [cfg, arm,
                     "lam_" + {"share": "R", "unique1": "U1", "unique2": "U2"}[vn] + "=1"]
                r += [f"{v[t][0]*100:.2f} ± {v[t][1]*100:.2f}" for t in TASKS]
                rows.append(r); lines.append("| " + " | ".join(r) + " |")
    open(os.path.join(d, "vertex_table.md"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(d, "vertex_table.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_head_fixed_1shot")
    a = ap.parse_args()
    rows = load(os.path.join(a.dir, "kshot_measures.csv"))
    shots = rows[0]["shots"]
    tb, lams = build(rows, "test_acc")
    stats = json.load(open(os.path.join(a.dir, "stats_kshot.json")))
    fd = os.path.join(a.dir, "figures"); os.makedirs(fd, exist_ok=True)
    for cfg in CONFIGS:
        fig_simplex(tb, lams, cfg, shots, os.path.join(fd, f"simplex_{cfg}.pdf"))
    fig_scatter(tb, lams, shots, os.path.join(fd, "scatter_vs_coordinate.pdf"))
    fig_corr(stats, shots, os.path.join(fd, "spearman_3x3.pdf"))
    fig_decay([("1-shot", "Output_local/reprobe_20261118_head_fixed_1shot",
                "stats_kshot.json"),
               ("5-shot", "Output_local/reprobe_20261118_head_fixed_5shot",
                "stats_kshot.json"),
               ("10-shot", "Output_local/reprobe_20261118_head_fixed_10shot",
                "stats_kshot.json"),
               ("full", "Output_local/reprobe_20261118_head_fixed",
                "stats_fixed_readout.json")],
              os.path.join(fd, "label_budget_decay.pdf"))
    vertex_table(stats, a.dir)
    print("wrote figures and vertex_table.{md,csv} ->", a.dir)


if __name__ == "__main__":
    main()
