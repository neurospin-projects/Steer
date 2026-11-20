"""Compact 3x3 Spearman matrices for the semantic-steering probe.

rho(preference coordinate, probe accuracy) for LoRA-only and Full STEER, one cell per
(factor, coordinate). The intended relations are the diagonal, outlined in black.

The off-diagonals are NOT independent of the diagonal: the three coordinates sum to 1,
so raising one lowers the mean of the other two and a negative off-diagonal is the
default expectation, not evidence of suppression. The matrix is here to show that the
diagonal stands out WITHIN its row, nothing stronger.

    python3 figures/semantic_steering/plot_semantic_heatmap.py [reprobe_dir]
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

_PROG = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
ROWS = ("Shape", "Deformation", "Texture")
COLS = (r"$\lambda_R$", r"$\lambda_{U_1}$", r"$\lambda_{U_2}$")
ARMS = (("lora_only", "LoRA-only"), ("full", "Full STEER"))


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else None
    if out_dir is None:
        cands = sorted(glob.glob(str(_PROG / "reprobe_*_semantic_steering")))
        if not cands:
            sys.exit("no reprobe_*_semantic_steering directory found")
        out_dir = cands[-1]
    field = os.environ.get("FIELD", "acc_k1")
    S = json.load(open(os.path.join(out_dir, f"summary_{field}.json")))

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.35))
    im = None
    for ax, (arm, lab) in zip(axes, ARMS):
        M = np.array(S["arms"][arm]["rho_matrix_mean"], float)
        D = np.array(S["arms"][arm]["rho_matrix_sd"], float)
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:+.2f}\n$\\pm${D[i, j]:.2f}",
                        ha="center", va="center", fontsize=6.8,
                        color="white" if abs(M[i, j]) > 0.55 else "#1a1a1a")
            ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="black", linewidth=1.3))
        ax.set_xticks(range(3)); ax.set_xticklabels(COLS, fontsize=8.5)
        ax.set_yticks(range(3)); ax.set_yticklabels(ROWS, fontsize=8)
        ax.set_title(lab, fontsize=9, pad=5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[1].set_yticklabels([])
    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.03, ticks=[-1, 0, 1])
    cb.set_label(r"Spearman $\rho$ over the 15 preferences", fontsize=8)
    cb.outline.set_linewidth(0.5)
    stem = OUT_DIR / f"steer_semantic_heatmap_{field}"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.02,
                    facecolor="white")
    plt.close(fig)
    print(f"written -> {stem}.pdf / .svg / .png")


if __name__ == "__main__":
    main()
