#!/usr/bin/env python3
"""Two panels for the capacity experiment: accessibility vs D, and the
preference correlation vs D. Drawn from stats_mi_lb_bits.json; nothing recomputed."""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoder_information_analyze import ARMS, NICE   # noqa: E402

DIMS = (4, 8, 16, 32, 64, 128, 256, 512)
TGT = [("shared", r"shared  $\min_m I_{LB}(h_m;R)$", r"$\lambda_R$"),
       ("deform_h1", r"$I_{LB}(h_1;U_1\!\mid\!R)$ deformation", r"$\lambda_{U1}$"),
       ("texture_h2", r"$I_{LB}(h_2;U_2\!\mid\!R)$ texture", r"$\lambda_{U2}$")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_capacity_global")
    ap.add_argument("--basis", default="pca")
    a = ap.parse_args()
    st = json.load(open(os.path.join(a.dir, "stats_mi_lb_bits.json")))
    fd = os.path.join(a.dir, "figures"); os.makedirs(fd, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.4), sharex=True)
    for ci, (tgt, title, coord) in enumerate(TGT):
        ax = axes[0, ci]
        for arm in ARMS:
            k = f"{a.basis}|{tgt}|{arm}"
            if k in st["accessibility"]:
                ax.plot(DIMS, st["accessibility"][k], marker="o", ms=3.5,
                        label=NICE[arm].split(" (")[0])
        ax.set_xscale("log", base=2); ax.set_title(title, fontsize=9)
        ax.axvline(64, color="k", lw=0.6, ls=":")
        if ci == 0:
            ax.set_ylabel("lower bound (bits)"); ax.legend(fontsize=7)

        ax = axes[1, ci]
        for arm in ("lora_only", "full"):
            m, s = [], []
            for D in DIMS:
                e = st["organisation"].get(f"{a.basis}|{arm}|{D}", {}).get(tgt)
                m.append(e["mean"] if e else np.nan)
                s.append(e["sd"] if e else np.nan)
            ax.errorbar(DIMS, m, yerr=s, marker="o", ms=3.5, capsize=2,
                        label=NICE[arm].split(" (")[0])
        ax.axhline(0, color="k", lw=0.6)
        ax.axhspan(-0.521, 0.521, color="0.85", zorder=0)
        ax.set_xscale("log", base=2); ax.set_ylim(-1.05, 1.05)
        ax.axvline(64, color="k", lw=0.6, ls=":")
        ax.set_xlabel("representation budget D")
        if ci == 0:
            ax.set_ylabel(r"Spearman $\rho$ with " + "\nits own coordinate")
            ax.legend(fontsize=7, loc="lower left")
        ax.set_title(rf"$\rho($among 15 prefs$)$ vs {coord}", fontsize=9)
    fig.suptitle("Preference-independent budget (pooled PCA): accessibility (top) and "
                 "preference control (bottom). Grey band = not significant at n=15.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(fd, f"capacity_{a.basis}.pdf"), format="pdf")
    print(f"-> {fd}/capacity_{a.basis}.pdf")


if __name__ == "__main__":
    main()
