"""Semantic steering on Trifeature: does raising a preference coordinate raise the
corresponding ground-truth factor's decodability from the encoder block itself?

Panels (one per factor): accuracy of a FRESH linear probe on the full pre-read-out
block, against the preference coordinate that is supposed to control that factor.
Every one of the 15 simplex preferences is drawn -- several share a coordinate value,
so they are spread horizontally inside their group rather than averaged away. The
heavy line joins the group means.

Nothing is hard-coded: everything is recomputed from the per-seed probe JSONs.

    python3 figures/semantic_steering/plot_semantic_steering.py [reprobe_dir]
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
from matplotlib.lines import Line2D

_PROG = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
FACTORS = (("share", "Shape", 0, r"$\lambda_R$"),
           ("unique1", "Deformation", 1, r"$\lambda_{U_1}$"),
           ("unique2", "Texture", 2, r"$\lambda_{U_2}$"))
STYLE = {"lora_only": ("LoRA-only", "#5A9BC4", "#2F6E96", "o"),
         "full": ("Full STEER", "#50449A", "#352E6E", "s")}
BLIND = ("neither", "loss_only")


def load(out_dir, field):
    runs = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "*_s4?.json"))):
        d = json.load(open(f))
        runs.setdefault(d["arm"], {})[int(d["seed"])] = d
    prefs = np.array(next(iter(next(iter(runs.values())).values()))["preferences"], float)
    acc = {a: {t: np.stack([runs[a][s][field][t] for s in sorted(runs[a])])
               for t, _, _, _ in FACTORS} for a in runs}
    return prefs, acc


def _setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "font.size": 8.5, "axes.labelsize": 9, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def _spread(xv):
    """Horizontal offsets so the several preferences sharing a coordinate value stay
    visible as separate points instead of stacking into one marker."""
    off = np.zeros(len(xv))
    for v in np.unique(xv):
        k = np.where(xv == v)[0]
        if len(k) > 1:
            off[k] = np.linspace(-0.035, 0.035, len(k))
    return off


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else None
    if out_dir is None:
        cands = sorted(glob.glob(str(_PROG / "reprobe_*_semantic_steering")))
        if not cands:
            sys.exit("no reprobe_*_semantic_steering directory found")
        out_dir = cands[-1]
    field = os.environ.get("FIELD", "acc_k1")
    if field == "fisher":
        ylab = r"Fisher ratio  tr$(S_b)/$tr$(S_w)$"
    elif field == "acc_k0":
        ylab = "linear-probe accuracy (full train)"
    else:
        ylab = f"linear-probe accuracy ({field[5:]}-shot)"
    prefs, acc = load(out_dir, field)
    print(f"reading {out_dir}  field={field}")

    _setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.65))
    for ax, (task, fac, c, xlab) in zip(axes, FACTORS):
        xv = prefs[:, c]
        # lambda-blind reference: those arms return one constant, so they are a
        # horizontal line, not a curve. Drawn once, pooled over both blind arms.
        bl = [acc[a][task].mean() for a in BLIND if a in acc]
        if bl:
            ax.axhline(float(np.mean(bl)), color="#9aa3ab", linewidth=0.9,
                       linestyle=(0, (4, 2.5)), zorder=1)
        for arm, (lab, face, edge, mk) in STYLE.items():
            if arm not in acc:
                continue
            A = acc[arm][task]                      # (n_seeds, 15)
            m, sd = A.mean(0), A.std(0, ddof=1)
            xs = xv + _spread(xv)
            ax.errorbar(xs, m, yerr=sd, fmt="none", ecolor=edge, elinewidth=0.7,
                        capsize=1.6, capthick=0.7, alpha=0.75, zorder=3)
            ax.plot(xs, m, marker=mk, markersize=3.1, linestyle="none",
                    markerfacecolor=face, markeredgecolor=edge, markeredgewidth=0.6,
                    zorder=4)
            gm = [m[xv == v].mean() for v in np.unique(xv)]
            ax.plot(np.unique(xv), gm, color=edge, linewidth=1.5, zorder=5, alpha=0.9)
        ax.set_xlabel(xlab)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
        ax.set_xlim(-0.09, 1.09)
        ax.set_title(fac, fontsize=9, pad=4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#ececec", linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(ylab)

    handles = [Line2D([], [], marker=mk, linestyle="-", color=edge,
                      markerfacecolor=face, markeredgecolor=edge, markersize=3.6,
                      linewidth=1.5, label=lab)
               for lab, face, edge, mk in STYLE.values()]
    handles.append(Line2D([], [], color="#9aa3ab", linewidth=0.9,
                          linestyle=(0, (4, 2.5)), label=r"$\lambda$-blind encoder"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.015), columnspacing=1.8, handlelength=2.2)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.90, bottom=0.30, wspace=0.26)
    stem = OUT_DIR / f"steer_semantic_steering_{field}"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.02,
                    facecolor="white")
    plt.close(fig)
    print(f"written -> {stem}.pdf / .svg / .png")


if __name__ == "__main__":
    main()
