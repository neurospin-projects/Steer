"""
Pareto trajectory plot for a single lambda-conditioned method against the
fixed-method baselines (clip, gmc, comm, simclr_both, factorcl), with the
area under the trajectory's full 11-point line shaded.

x = share probe                      (shared / redundant information)
y = mean(unique1, unique2) probes    (unique information)

Produces one figure per method in --methods (default: both lambda curves
found in results_final/results.json), each saved as
pareto_trajectory_<method>.png in --out_dir.
"""

import os
import json
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASELINE_STYLES = {
    "clip":        dict(marker="s", color="#FF9800", s=120),
    "gmc":         dict(marker="P", color="#795548", s=160),
    "comm":        dict(marker="*", color="#F44336", s=240),
    "simclr_both": dict(marker="o", color="#2196F3", s=120),
    "factorcl":    dict(marker="D", color="#4CAF50", s=140),
}

BASELINE_LABELS = {
    "clip": "CLIP",
    "gmc": "GMC",
    "comm": "CoMM",
    "simclr_both": "SimCLR",
    "factorcl": "FactorCL",
}

LAMBDA_STYLES = {
    "simclr_single_per_batch": dict(color="#00897B", label="SimCLR-Lambda"),
    "factorcl_warmup":         dict(color="#3F51B5", label="FactorCL-Warmup"),
}


def _xy(probes):
    return probes["share"], (probes["unique1"] + probes["unique2"]) / 2


def _trapezoid_area(xs, ys):
    return sum(0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i]) for i in range(len(xs) - 1))


def plot_trajectory(results: dict, method: str, out_dir: str):
    curve = results[method]["curve"]
    lambdas = curve["lambdas"]
    xs = curve["share"]
    ys = [(curve["unique1"][i] + curve["unique2"][i]) / 2 for i in range(len(lambdas))]

    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    # ── baseline points ────────────────────────────────────────────────
    for name, style in BASELINE_STYLES.items():
        if name not in results:
            continue
        x, y = _xy(results[name]["probes"])
        ax.fill_between([0, x], [y, y], 0, color=style["color"], alpha=0.18)
        ax.scatter(x, y, label=BASELINE_LABELS[name], zorder=5, **style)
        ax.annotate(BASELINE_LABELS[name], (x, y), textcoords="offset points",
                    xytext=(6, 4), fontsize=9)

    # ── lambda trajectory (11 points) ─────────────────────────────────
    sty = LAMBDA_STYLES.get(method, dict(color="#607D8B", label=method))

    # extend fill to x=0 so shaded region reaches the reference point (0, 0)
    xs_fill = [0] + list(xs)
    ys_fill = [ys[0]] + list(ys)
    area = _trapezoid_area(xs_fill, ys_fill)
    ax.fill_between(xs_fill, ys_fill, 0, color=sty["color"], alpha=0.18,
                     label=f"area under curve = {area:.3f}")

    ax.plot(xs, ys, color=sty["color"], linewidth=2, zorder=6,
            label=f"{sty['label']} (λ trajectory)")
    ax.scatter(xs, ys, color=sty["color"], s=45, zorder=7,
               edgecolors="white", linewidths=0.6)
    for i, lam in enumerate(lambdas):
        ax.annotate(f"λ={lam:.1f}", (xs[i], ys[i]), textcoords="offset points",
                    xytext=(5, -10), fontsize=6, color=sty["color"])

    ax.set_xlabel("share probe  (shared / redundant info)", fontsize=11)
    ax.set_ylabel("mean(unique1, unique2)  (unique info)", fontsize=11)
    ax.set_title(f"Pareto trajectory — {sty['label']}\nshaded = area under λ-curve",
                 fontsize=12)
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-0.02, max(ys + [0.45]) * 1.1)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)

    out_path = os.path.join(out_dir, f"pareto_trajectory_{method}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        default="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/results_final/results.json",
    )
    parser.add_argument(
        "--out_dir",
        default="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/results_final",
    )
    parser.add_argument(
        "--methods", nargs="+",
        default=["simclr_single_per_batch", "factorcl_warmup"],
    )
    args = parser.parse_args()

    with open(args.results) as f:
        data = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    for method in args.methods:
        plot_trajectory(data, method, args.out_dir)
