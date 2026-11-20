#!/usr/bin/env python3
"""Figures for the normalised-coefficient re-run.

Top row    information vs the coordinate that is supposed to control it, now a
           single scalar per modality because the coefficients were rescaled to
           sum to 1 (bar_lam_U1 drives h1, bar_lam_U2 drives h2). One thin line
           per seed, thick line = mean, dashed = the lambda-blind arm, which is
           exactly flat by construction.
Bottom row the same information against the Frobenius norm of the effective
           LoRA update at that preference, ||dW(bar_lam)||/||W||. Normalising
           the coefficients does NOT normalise the update, so this axis still
           sweeps; a tight relation here means the measure tracks how far the
           weights move, not which branch they move along.
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from pareto_ssl.ablations.encoder_information_norm_analyze import (  # noqa: E402
    build, load, spearman, targeted)

PANELS = [("shared", "mean $\\bar{\\lambda}_R$", "shared (Shape), min over $h_1,h_2$"),
          ("deform_h1", "$\\bar{\\lambda}_{U_1}$", "Deformation from $h_1$ | Shape"),
          ("texture_h2", "$\\bar{\\lambda}_{U_2}$", "Texture from $h_2$ | Shape")]
COL = {"full": "#c0392b", "lora_only": "#2471a3", "neither": "#7f8c8d"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_encoder_info_norm")
    a = ap.parse_args()
    rows = load(os.path.join(a.dir, "per_lambda_measures.csv"))
    tbl, lams, mix = build(rows, "mi_lb_bits")
    st = json.load(open(os.path.join(a.dir, "stats_norm.json")))
    dw = st.get("residual_dW_axis", {})

    xs = {"shared": [1.0 - (mix[l][0] + mix[l][1]) / 2.0 for l in lams],
          "deform_h1": [mix[l][0] for l in lams],
          "texture_h2": [mix[l][1] for l in lams]}
    dwx = {"shared": "per_lambda_mean_m1", "deform_h1": "per_lambda_mean_m1",
           "texture_h2": "per_lambda_mean_m2"}

    fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.4))
    for ci, (meas, xlab, title) in enumerate(PANELS):
        top, bot = ax[0, ci], ax[1, ci]
        for arm in ("neither", "lora_only", "full"):
            seeds = sorted({s for (x, s) in tbl if x == arm})
            if not seeds:
                continue
            ys = np.array([targeted(tbl[(arm, s)], lams)[meas] for s in seeds])
            x = np.array(xs[meas])
            o = np.argsort(x)
            ls = "--" if arm == "neither" else "-"
            for y in ys:
                top.plot(x[o], y[o], ls, color=COL[arm], lw=0.6, alpha=0.35)
            top.plot(x[o], ys.mean(0)[o], ls, color=COL[arm], lw=2.2,
                     marker="o", ms=4, label=arm)
            if arm in dw:
                d = np.array(dw[arm][dwx[meas]])
                r = st["residual_dW_axis"][arm]["rho_vs_info"][
                    {"shared": "shared_m1"}.get(meas, meas)]
                bot.scatter(np.tile(d, len(seeds)), ys.ravel(), s=14,
                            color=COL[arm], alpha=0.55,
                            label=f"{arm}  $\\rho$={r['mean']:+.2f} "
                                  f"[{r['n_sign']}/{r['n']} neg]")
        top.set_title(title, fontsize=10)
        top.set_xlabel(xlab); top.set_ylabel("$I_{LB}$ (bits)")
        top.grid(alpha=0.25); top.legend(fontsize=7.5)
        bot.set_xlabel("$\\|\\Delta W(\\bar{\\lambda})\\|_F / \\|W\\|_F$")
        bot.set_ylabel("$I_{LB}$ (bits)")
        bot.grid(alpha=0.25); bot.legend(fontsize=7)
    fig.suptitle("Inference-time normalised adapter coefficients "
                 "($\\bar{\\lambda}_{R,m}+\\bar{\\lambda}_{U_m}=1$), frozen "
                 "checkpoints, 13 preferences x 5 seeds", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    os.makedirs(os.path.join(a.dir, "figures"), exist_ok=True)
    p = os.path.join(a.dir, "figures", "normalised_coefficients.pdf")
    fig.savefig(p); fig.savefig(p.replace(".pdf", ".png"), dpi=150)
    print("wrote", p)

    # ---- raw vs normalised side-by-side on the diagonal ----------------------
    cmp = st.get("raw_vs_normalised_same_13", {})
    if cmp:
        fig, ax = plt.subplots(1, 1, figsize=(7.4, 4.0))
        labels, w = ["shared", "deform_h1", "texture_h2"], 0.18
        xb = np.arange(3)
        for k, (arm, mode, hatch) in enumerate([
                ("lora_only", "raw", ""), ("lora_only", "normalised", "//"),
                ("full", "raw", ""), ("full", "normalised", "//")]):
            m = [cmp[arm][L][mode]["mean"] for L in labels]
            e = [cmp[arm][L][mode]["sd"] for L in labels]
            ax.bar(xb + (k - 1.5) * w, m, w, yerr=e, capsize=2, hatch=hatch,
                   color=COL[arm], alpha=0.55 if mode == "raw" else 1.0,
                   edgecolor="k", lw=0.5, label=f"{arm} / {mode}")
        for y in (0.560, -0.560):
            ax.axhline(y, color="k", ls=":", lw=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(xb)
        ax.set_xticklabels(["$\\lambda_R\\to$shared", "$\\lambda_{U_1}\\to$deform",
                            "$\\lambda_{U_2}\\to$texture"])
        ax.set_ylabel("Spearman $\\rho$ over the same 13 preferences")
        ax.set_title("Raw vs inference-time normalised coefficients\n"
                     "(dotted = p<0.05 at n=13; positive is the claimed direction)",
                     fontsize=10)
        ax.grid(alpha=0.25, axis="y"); ax.legend(fontsize=7.5, ncol=2)
        fig.tight_layout()
        p = os.path.join(a.dir, "figures", "raw_vs_normalised.pdf")
        fig.savefig(p); fig.savefig(p.replace(".pdf", ".png"), dpi=150)
        print("wrote", p)


if __name__ == "__main__":
    main()
