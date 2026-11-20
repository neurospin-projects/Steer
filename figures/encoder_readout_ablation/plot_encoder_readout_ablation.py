"""Encoder vs read-out steering: Delta_enc across the four mechanism-ablation arms.

Delta_enc(seed) = mean over lambda_read of [ max over lambda_enc A - min over lambda_enc A ],
averaged over tasks, in accuracy points. The lambda-blind arms give EXACTLY 0 because the
encoder ignores lambda_enc, so every column of the 15x15 matrix is constant -- that is a
structural zero, not a small number, which is why no error bar is drawn for them.

Raw sources (per-seed 15x15 matrices; nothing is hard-coded):
  Trifeature : reprobe_20261102_crosslambda15/<arm>_s<seed>.json   tasks share/unique1/unique2
  CMU-MOSEI  : .../reprobe_20261104_mosei_crosslambda/..._abl<arm>_base_seed<seed>__<task>.json
               tasks sentiment/disgust/happy/sad (the four reported in the paper)

The seed is the independent replicate, so each seed's tasks are averaged FIRST and the sd is
taken across the 5 seeds. Treating (seed, task) as 20 independent units inflates the sd by
roughly 2x, because tasks within a seed share an encoder.

    python3 figures/encoder_readout_ablation/plot_encoder_readout_ablation.py
"""
import json
import glob
import os
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

_PROG = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
ARMS = ("neither", "loss_only", "lora_only", "full")
LABELS = ("Neither", "Loss-only", "LoRA-only", "Full STEER")
TRI_TASKS = ("share", "unique1", "unique2")
MOSEI_TASKS = ("sentiment", "disgust", "happy", "sad")


def _delta_enc(A):
    """A: (n_lambda_enc, n_lambda_read). Mean column range, in accuracy points."""
    return float(np.mean(A.max(axis=0) - A.min(axis=0)))


def load_trifeature():
    root = _PROG / "reprobe_20261102_crosslambda15"
    out = {a: {} for a in ARMS}
    for f in sorted(glob.glob(str(root / "*_s4?.json"))):
        d = json.load(open(f))
        arm, seed = d["arm"], str(d["seed"])
        if arm not in out:
            continue
        rows = [k for k in d["matrix"] if k != "matched"]
        vals = [_delta_enc(np.array([d["matrix"][r][t] for r in rows], float) * 100.0)
                for t in TRI_TASKS]
        out[arm][seed] = float(np.mean(vals))
    return out


def load_mosei():
    root = (_PROG / "pareto_ssl" / "multibench" / "results" / "Output"
            / "reprobe_20261104_mosei_crosslambda")
    acc = {a: {} for a in ARMS}
    for f in glob.glob(str(root / "*__*.json")):
        m = re.search(r"_abl([a-z_]+)_base_seed(\d+)__([a-z]+)\.json$", os.path.basename(f))
        if not m:
            continue
        arm, seed, task = m.group(1), m.group(2), m.group(3)
        if arm not in acc or task not in MOSEI_TASKS:
            continue
        A = np.array(json.load(open(f))["acc"], float)
        acc[arm].setdefault(seed, {})[task] = _delta_enc(A)
    return {a: {s: float(np.mean([v[t] for t in MOSEI_TASKS]))
                for s, v in acc[a].items()} for a in ARMS}


def _setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "font.size": 8.5,
        "axes.labelsize": 9,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


# Colour encodes the DESIGN, not just the ordering: amber marks the lambda-weighted
# objective, blue marks the preference-conditioned encoder, and Full STEER -- which has
# both sites live -- gets the deep indigo. Neither is neutral grey. Saturation still
# rises with effect size, so the ordering also reads without relying on hue.
FACE = ("#CBD2D9", "#E8B468", "#5A9BC4", "#50449A")
HATCH = ("", "", "", "")
EDGE = ("#8C98A4", "#B8863A", "#2F6E96", "#352E6E")
SYM = FontProperties(family="DejaVu Sans", size=8.5)


def _panel(ax, data, title, panel_tag, annotate_from=2):
    seeds = sorted(data["full"])
    means, sds, raw = [], [], []
    for a in ARMS:
        xs = np.array([data[a][s] for s in seeds], float)
        raw.append(xs)
        means.append(xs.mean())
        sds.append(xs.std(ddof=1))
    x = np.arange(len(ARMS))
    for i in range(len(ARMS)):
        ax.bar(x[i], means[i], width=0.58, facecolor=FACE[i], edgecolor=EDGE[i],
               linewidth=0.9 if i < 3 else 1.2, hatch=HATCH[i], zorder=2)
    # error bars only where there is variance to show; the blind arms are exact zeros
    for i in range(len(ARMS)):
        if means[i] > 0:
            ax.errorbar(x[i], means[i], yerr=sds[i], fmt="none", ecolor=EDGE[i],
                        elinewidth=0.9, capsize=2.5, capthick=0.9, zorder=4)
    # Every arm shows its seeds, including the blind ones. A zero-height bar draws
    # nothing, so without this the two lambda-blind columns would be blank; drawing
    # their five seeds straddling the axis says "all five are exactly 0" and cannot be
    # misread as a short bar, which a thick baseline rule could be.
    rng = np.random.default_rng(0)
    for i in range(len(ARMS)):
        # The blind arms have five IDENTICAL values, so random jitter overlaps them and
        # the column looks like fewer than five seeds; space those evenly instead.
        jit = (np.linspace(-0.17, 0.17, len(raw[i])) if sds[i] == 0
               else rng.uniform(-0.13, 0.13, len(raw[i])))
        ax.plot(x[i] + jit, raw[i], marker="o", markersize=2.6, linestyle="none",
                markerfacecolor="white", markeredgecolor=EDGE[i],
                markeredgewidth=0.7, zorder=5, clip_on=False)
    # headroom must clear the scatter as well as the error bars, or the mean label
    # lands on top of the highest seed dot (it did, on Trifeature seed 44).
    top = max(max(m + s for m, s in zip(means, sds)),
              max(r.max() for r in raw))
    for i in range(annotate_from, len(ARMS)):
        hi = max(means[i] + sds[i], raw[i].max())
        ax.annotate(f"{means[i]:.2f}", (x[i], hi + top * 0.05),
                    ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, top * 1.16)
    ax.set_xlim(-0.56, len(ARMS) - 0.44)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=7.9)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_ylabel(r"$\Delta_{\mathrm{enc}}$  (accuracy points)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.annotate(panel_tag, (-0.175, 1.045), xycoords="axes fraction",
                fontsize=10, fontweight="bold", ha="left", va="bottom")
    ax.annotate(title, (0.5, 1.045), xycoords="axes fraction", fontsize=9,
                ha="center", va="bottom")
    # design matrix, aligned to the ticks via the data x-coordinates
    enc = ("✗", "✗", "✓", "✓")
    los = ("✗", "✓", "✗", "✓")
    # The check marks carry the factor colours, so the palette stays legible even
    # where the bar has zero height: blue = encoder site live, amber = loss site
    # live, and Full STEER (both ticks) is the indigo that combines them.
    ROW_INK = ("#2F6E96", "#B8863A")
    for row, (vals, name) in enumerate(((enc, "Encoder cond."), (los, r"$\lambda$-weighted loss"))):
        yy = -0.135 - row * 0.085
        ax.annotate(name, (-0.035, yy), xycoords="axes fraction",
                    fontsize=7.6, ha="right", va="center", color=ROW_INK[row],
                    annotation_clip=False)
        for i, v in enumerate(vals):
            ax.annotate(v, (x[i], yy), xycoords=("data", "axes fraction"),
                        ha="center", va="center", fontproperties=SYM,
                        color=ROW_INK[row] if v == "✓" else "#b9bfc5",
                        annotation_clip=False)
    return seeds, means, sds, raw


def main():
    tri, mos = load_trifeature(), load_mosei()
    print("Recovered per-seed Delta_enc (accuracy points)\n")
    for name, data, tasks in (("TRIFEATURE", tri, TRI_TASKS), ("CMU-MOSEI", mos, MOSEI_TASKS)):
        seeds = sorted(data["full"])
        print(f"{name}  (mean over {len(tasks)} tasks: {', '.join(tasks)})")
        print(f"  {'arm':11s}" + "".join(f"{'s'+s:>8s}" for s in seeds) + f"{'mean':>9s}{'sd':>8s}")
        for a, lab in zip(ARMS, LABELS):
            xs = np.array([data[a][s] for s in seeds], float)
            print(f"  {lab:11s}" + "".join(f"{v:8.3f}" for v in xs)
                  + f"{xs.mean():9.4f}{xs.std(ddof=1):8.4f}")
        for p, q in (("loss_only", "neither"), ("lora_only", "neither"),
                     ("full", "lora_only"), ("full", "neither")):
            d = np.array([data[p][s] - data[q][s] for s in seeds])
            print(f"    {p:10s} - {q:10s} = {d.mean():+7.4f} +/- {d.std(ddof=1):6.4f}"
                  f"  [{int((d>0).sum())}/{len(d)}]")
        print()

    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.05))
    _panel(axes[0], tri, "Trifeature", "(a)")
    _panel(axes[1], mos, "CMU-MOSEI", "(b)")
    fig.subplots_adjust(left=0.145, right=0.985, top=0.90, bottom=0.275, wspace=0.46)
    stem = OUT_DIR / "steer_encoder_readout_ablation"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.02,
                    facecolor="white")
    plt.close(fig)
    print(f"written -> {stem}.pdf / .svg / .png")


if __name__ == "__main__":
    main()
