#!/usr/bin/env python3
"""Simplex heat-maps for the MOSEI read-out comparison, on ONE shared colour scale.

Experiment 1 asks for identical colour scales, which is the whole point: a
per-panel scale makes a 1 pp landscape look like a 10 pp one. The scale here spans
every panel drawn, and each panel's own range is printed in its title so the
flattening is readable as a number too.
"""
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mosei_readout_analyze import (RO_NICE, FIXED, curves, grid_of, load,  # noqa: E402
                                   fmt_lam, pearson)

V_R, V_U1, V_U2 = (np.array([0.5, 3 ** 0.5 / 2]), np.array([0.0, 0.0]),
                   np.array([1.0, 0.0]))


def bary(lams):
    P = np.array([l[0] * V_R + l[1] * V_U1 + l[2] * V_U2 for l in lams])
    return P[:, 0], P[:, 1]


def panel(ax, tri, x, y, z, title, vmin, vmax):
    tc = ax.tripcolor(tri, z, shading="gouraud", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.scatter(x, y, s=14, c="w", edgecolors="k", linewidths=0.5, zorder=3)
    ax.scatter([x[int(np.argmax(z))]], [y[int(np.argmax(z))]], s=90, marker="*",
               c="red", edgecolors="k", linewidths=0.5, zorder=4)
    for (vx, vy), lab in ((V_R, r"$\lambda_R$"), (V_U1, r"$\lambda_{U1}$"),
                          (V_U2, r"$\lambda_{U2}$")):
        ax.annotate(lab, (vx, vy), ha="center",
                    va="bottom" if vy > 0 else "top", fontsize=8)
    ax.plot(*zip(V_R, V_U1, V_U2, V_R), color="k", lw=0.8)
    ax.set_axis_off()
    ax.set_title(title, fontsize=8)
    return tc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261119_mosei_readout")
    ap.add_argument("--arm", default="paper")
    ap.add_argument("--key", default="val_acc")
    a = ap.parse_args()
    rows = load(sorted(glob.glob(os.path.join(a.dir, "cells_*.csv"))))
    rows = [r for r in rows if r["arm"] == a.arm]
    grid = grid_of(rows)
    x, y = bary(grid)
    tri = mtri.Triangulation(x, y)

    zs = []
    ad = curves(rows, a.arm, "step1_coupled", "dim", key=a.key)
    seeds = sorted(ad)
    zs.append(("dim", np.array([[ad[s][l] for l in grid] for s in seeds]).mean(0)))
    for ro in FIXED:
        c = curves(rows, a.arm, "step2_fixed_readout", ro, key=a.key)
        if c:
            zs.append((ro, np.array([[c[s][l] for l in grid] for s in seeds]).mean(0)))
    pin = curves(rows, a.arm, "step3_encoder_pinned", "dim", key=a.key, axis="ro")
    if pin:
        zs.append(("centroid_dim",
                   np.array([[pin[s][l] for l in grid] for s in seeds]).mean(0)))

    vmin = min(z.min() for _, z in zs)
    vmax = max(z.max() for _, z in zs)
    n = len(zs)
    fig, axes = plt.subplots(1, n, figsize=(2.9 * n, 3.5))
    axes = np.atleast_1d(axes)
    ref = zs[0][1]
    for ax, (ro, z) in zip(axes, zs):
        nice = ("centroid encoder + dim@64" if ro == "centroid_dim" else RO_NICE[ro])
        r = "" if ro == "dim" else f"\nr vs adaptive {pearson(ref, z):+.2f}"
        tc = panel(ax, tri, x, y, z, f"{nice}\nrange {z.max()-z.min():.2f} pp"
                                     f"  argmax {fmt_lam(grid[int(np.argmax(z))])}{r}",
                   vmin, vmax)
    fig.colorbar(tc, ax=axes.tolist(), fraction=0.015,
                 label=f"{a.key} (%, seed mean, n={len(seeds)}) — SHARED scale")
    fig.suptitle(f"CMU-MOSEI, arm={a.arm}: the preference landscape under an adaptive "
                 f"read-out and under four fixed read-outs\n"
                 f"(for a fixed read-out the preference reaches the ENCODER only; "
                 f"red star = seed-mean argmax)", fontsize=10)
    fd = os.path.join(a.dir, "figures")
    os.makedirs(fd, exist_ok=True)
    p = os.path.join(fd, f"mosei_simplex_{a.arm}_{a.key}.pdf")
    fig.savefig(p, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {p}   shared scale [{vmin:.2f}, {vmax:.2f}]")


if __name__ == "__main__":
    main()
