"""Exp08 label-budget analysis (protocol v2): absolute curves, paired preference effects, variance split.

Reads <date>_probes_v2 (probe.py --protocol v2) and writes <date>_summary_budget; the original
analyze.py outputs are untouched. Every number keeps its (training seed, exemplar draw) identity:
  value matrix M[seed, draw] for one (condition, factor, k); full supervision has one "draw".
  seed sd  = sd over seeds of the per-seed draw mean        (training-seed variability)
  draw sd  = mean over seeds of the sd over draws            (exemplar-draw variability, within a model)
Paired effects subtract two conditions on the SAME (seed, draw) cells -- the same labelled examples,
because probe subsets depend only on (k, draw) -- and report the mean, both sds, the number of seeds
with a positive effect, and a hierarchical bootstrap 95% CI (resample seeds, then draws within seed).
With 3 seeds the CI is coarse; the seed-sign count is reported next to it for that reason.

Families (each probed with a FIXED representation at every lambda, read-outs kept separate):
  fixed      8A fixed-lambda models, encoder output h            (objective-level steering)
  cond       8B conditional model, encoder output h at lambda    (conditional, fixed dims)
  cond-none  8B heads, lambda-free 768-d read-out                (encoder only, head level)
  cond-dim   8B heads, V1 `dim` read-out                         (full STEER)
  off-dim    preference-off heads, V1 `dim` read-out             (read-out only)
  off        preference-off encoder output h                     (reference, no lambda anywhere)
A trade-off (conflict) is only flagged when, within ONE family at ONE label budget, moving the
preference from vertex a to vertex b raises factor b (CI > 0) AND lowers factor a (CI < 0).

    python steer_v2/exp08_steer_preference/analyze_budget.py --probes <...>/<date>_probes_v2
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREFS, PATHS, lam_key          # noqa: E402
from lib.paths import out_dir                     # noqa: E402

ORDER = ["R", "U1", "U2", "C", "RU1", "RU2", "U1U2"]
VERT = ["R", "U1", "U2"]
KS = [1, 5, 10, 25, 50, 0]
FAC = {"R": ("m1", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}      # encoder-level probe of each factor
FLAB = {"R": "R←M1", "U1": "U1←M1", "U2": "U2←M2"}
FAMILIES = ["fixed", "cond", "cond-none", "cond-dim", "off-dim"]
FDESC = {"fixed": "8A fixed-λ models, h", "cond": "8B conditional, h at λ (encoder only, 512-d)",
         "cond-none": "8B heads, λ-free read-out (encoder only, 768-d)", "cond-dim": "8B heads, dim read-out (full STEER)",
         "off-dim": "pref-off heads, dim read-out (read-out only)", "off": "preference off, h"}
B = 4000


def klab(k):
    return "all" if k == 0 else str(k)


class Data:
    def __init__(self, pdir):
        rows = []
        for f in sorted(glob.glob(os.path.join(pdir, "*", "probes.json"))):
            rows += json.load(open(f))
        d = pd.DataFrame(rows)
        d["readout"] = d["readout"].fillna("enc")
        d["draw"] = d["draw"].fillna(-1).astype(int)
        self.d = d[d.which == "best"]
        self.final = d[d.which == "final"]

    def sel(self, fam, lab, d=None):
        """rows of one condition: family x preference name (or raw lam key)."""
        d = self.d if d is None else d
        lk = lam_key(PREFS[lab]) if lab in PREFS else lab
        if fam == "fixed":
            return d[(d.arm == "fixed") & (d.level == "enc") & (d.lam == lk)]
        if fam == "cond":
            return d[(d.arm == "cond") & (d.level == "enc") & (d.lam == lk)]
        if fam == "off":
            return d[(d.arm == "off") & (d.level == "enc")]
        arm, ro = fam.split("-")
        return d[(d.arm == arm) & (d.level == "head") & (d.readout == ro) & (d.lam == lk)]

    def M(self, fam, lab, factor, k, d=None):
        q = self.sel(fam, lab, d)
        rep, f = ("z", factor) if fam in ("cond-none", "cond-dim", "off-dim") else FAC[factor]
        q = q[(q.rep == rep) & (q.factor == f) & (q.k == k)]
        if len(q) == 0:
            return None
        return q.pivot_table(index="seed", columns="draw", values="heldout", aggfunc="mean") * 100


def stats(M):
    if M is None:
        return None
    sm = M.mean(axis=1)
    return dict(mean=float(M.values.mean()), seed_sd=float(sm.std(ddof=1)) if len(sm) > 1 else np.nan,
                draw_sd=float(M.std(axis=1, ddof=1).mean()) if M.shape[1] > 1 else 0.0, n_seeds=len(sm), n_draws=M.shape[1])


def boot(D, rng):
    """hierarchical bootstrap of the grand mean of D[seed, draw]."""
    V = D.values
    S, K = V.shape
    si = rng.integers(0, S, (B, S))
    di = rng.integers(0, K, (B, S, K))
    vals = V[si[:, :, None], di].mean((1, 2))
    return np.percentile(vals, [2.5, 97.5])


def paired(Ma, Mb, rng):
    """effect a - b on matched (seed, draw) cells."""
    if Ma is None or Mb is None:
        return None
    seeds = Ma.index.intersection(Mb.index); draws = Ma.columns.intersection(Mb.columns)
    if len(seeds) == 0 or len(draws) == 0:
        return None
    D = Ma.loc[seeds, draws] - Mb.loc[seeds, draws]
    st = stats(D)
    lo, hi = boot(D, rng)
    return dict(st, lo=float(lo), hi=float(hi), pos_seeds=int((D.mean(1) > 0).sum()))


def fmt_abs(s):
    if s is None:
        return "–"
    t = f"{s['mean']:.1f}"
    sd = [f"s {s['seed_sd']:.1f}" if not np.isnan(s["seed_sd"]) else None, f"d {s['draw_sd']:.1f}" if s["n_draws"] > 1 else None]
    sd = [x for x in sd if x]
    return t + (f" ({', '.join(sd)})" if sd else "")


def fmt_eff(e):
    if e is None:
        return "–"
    return f"{e['mean']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}] {e['pos_seeds']}/{e['n_seeds']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    D = Data(a.probes)
    rng = np.random.default_rng(0)
    out = Path(a.out) if a.out else out_dir("exp08", "summary_budget")
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Exp08 — label-budget evaluation (protocol v2; held-out 3000, best-validation checkpoints)", "",
         "Cells: mean (s = training-seed sd, d = exemplar-draw sd within seed), in accuracy points. "
         "Same labelled subsets for every model and preference at a given (k, draw).", ""]
    res = {"abs": {}, "eff": {}, "conflict": {}}

    # ---------------------------------------------------------------- 1. absolute curves
    for fac in VERT:
        L.extend([f"## Absolute accuracy, {FLAB[fac]} (encoder output h, fixed 512-d at every λ)", "",
                  "| model | λ | " + " | ".join(f"k={klab(k)}" for k in KS) + " |", "|---|---|" + "---|" * len(KS)])
        for fam, labs in (("fixed", ORDER), ("cond", ORDER + ["adapter_off"]), ("off", ["–"])):
            for lab in labs:
                ss = [stats(D.M(fam, lab, fac, k)) for k in KS]
                if all(s is None for s in ss):
                    continue
                res["abs"][f"{fam}|{lab}|{fac}"] = ss
                L.append(f"| {fam} | {lab} | " + " | ".join(fmt_abs(s) for s in ss) + " |")
        L.append("")
    L.extend(["## Absolute accuracy, read-out ablation (head level, bimodal z; k = 1, 25, all)", "",
              "| family | λ | factor | k=1 | k=25 | k=all |", "|---|---|---|---|---|---|"])
    for fam in ("cond-none", "cond-dim", "off-dim"):
        for lab in ORDER:
            for fac in VERT:
                ss = [stats(D.M(fam, lab, fac, k)) for k in (1, 25, 0)]
                if any(s is not None for s in ss):
                    L.append(f"| {fam} | {lab} | {fac} | " + " | ".join(fmt_abs(s) for s in ss) + " |")
    L.append("")

    # ---------------------------------------------------------------- 2. variance split
    L.extend(["## Where the variability comes from (mean over all conditions)", "",
              "| factor | k | mean seed sd | mean draw sd | ratio draw/seed |", "|---|---|---|---|---|"])
    for fac in VERT:
        for k in KS:
            ss = [s[KS.index(k)] for key, s in res["abs"].items() if key.endswith("|" + fac) and s[KS.index(k)] is not None]
            sd_s = np.nanmean([s["seed_sd"] for s in ss]) if ss else np.nan
            sd_d = np.nanmean([s["draw_sd"] for s in ss]) if ss and k else np.nan
            L.append(f"| {FLAB[fac]} | {klab(k)} | {sd_s:.2f} | {'–' if np.isnan(sd_d) else f'{sd_d:.2f}'} | "
                     f"{'–' if np.isnan(sd_d) or not sd_s else f'{sd_d / sd_s:.2f}'} |")
    L.append("")

    # ---------------------------------------------------------------- 3. targeted / non-targeted effects
    L.extend(["## Paired preference effects: vertex v − centroid, same family, same (seed, draw)", "",
              "Cell: Δ [95% hierarchical-bootstrap CI] seeds-with-Δ>0. Targeted = the factor the vertex weights; "
              "the other two columns are the non-targeted changes.", ""])
    for k in (1, 25, 0):
        L.extend([f"**k = {klab(k)}**", "", "| family | vertex | Δ R | Δ U1 | Δ U2 |", "|---|---|---|---|---|"])
        for fam in FAMILIES:
            for v in VERT:
                cells = []
                for fac in VERT:
                    e = paired(D.M(fam, v, fac, k), D.M(fam, "C", fac, k), rng)
                    res["eff"][f"{fam}|{v}-C|{fac}|{klab(k)}"] = e
                    c = fmt_eff(e)
                    cells.append(f"**{c}**" if fac == v and e else c)
                if any(c != "–" for c in cells):
                    L.append(f"| {fam} | {v} | " + " | ".join(cells) + " |")
        L.append("")
    L.extend(["## Does preference conditioning beat the preference-independent model? (λ = vertex v) − (preference off), paired by seed and draw", "",
              "| family | vertex | factor | k=1 | k=25 | k=all |", "|---|---|---|---|---|---|"])
    for fam in ("fixed", "cond"):
        for v in VERT + ["C"]:
            for fac in VERT:
                cells = [fmt_eff(paired(D.M(fam, v, fac, k), D.M("off", "–", fac, k), rng)) for k in (1, 25, 0)]
                L.append(f"| {fam} | {v} | {FLAB[fac]}{' (targeted)' if fac == v else ''} | " + " | ".join(cells) + " |")
    L.append("")

    # ---------------------------------------------------------------- 4. conflict test
    L.extend(["## Trade-off test: vertex a → vertex b within one family and one label budget", "",
              "conflict = Δ factor b > 0 (CI > 0) AND Δ factor a < 0 (CI < 0). Otherwise no trade-off is claimed.", "",
              "| family | k | a → b | Δ factor b (gain?) | Δ factor a (loss?) | verdict |", "|---|---|---|---|---|---|"])
    for fam in FAMILIES:
        for k in (25, 0):
            for va, vb in (("R", "U1"), ("R", "U2"), ("U1", "U2"), ("U1", "R"), ("U2", "R"), ("U2", "U1")):
                gb = paired(D.M(fam, vb, vb, k), D.M(fam, va, vb, k), rng)
                la = paired(D.M(fam, vb, va, k), D.M(fam, va, va, k), rng)
                if gb is None or la is None:
                    continue
                if gb["lo"] > 0 and la["hi"] < 0:
                    vd = "CONFLICT (trade-off)"
                elif gb["lo"] > 0:
                    vd = "gain without loss"
                elif la["hi"] < 0:
                    vd = "loss without gain"
                else:
                    vd = "no reliable change"
                res["conflict"][f"{fam}|{klab(k)}|{va}->{vb}"] = vd
                L.append(f"| {fam} | {klab(k)} | {va} → {vb} | {fmt_eff(gb)} | {fmt_eff(la)} | {vd} |")
    L.append("")

    # ---------------------------------------------------------------- 5. mixed-budget diagnostics (explicitly not a frontier)
    L.extend(["## Factor-specific diagnostics at mixed budgets (R 1-shot, U1 full, U2 full)", "",
              "These three use different label budgets and are NOT read as one Pareto frontier.", "",
              "| model | λ | R←M1 k=1 | U1←M1 all | U2←M2 all |", "|---|---|---|---|---|"])
    for fam, labs in (("fixed", ORDER), ("cond", ORDER + ["adapter_off"]), ("off", ["–"])):
        for lab in labs:
            c = [stats(D.M(fam, lab, "R", 1)), stats(D.M(fam, lab, "U1", 0)), stats(D.M(fam, lab, "U2", 0))]
            if any(x is not None for x in c):
                L.append(f"| {fam} | {lab} | " + " | ".join(fmt_abs(x) for x in c) + " |")
    L.append("")
    # final vs best
    L.extend(["## Final-epoch checkpoints (primary factors, k = 1, 25, all)", "", "| model | λ | factor | k=1 | k=25 | k=all |", "|---|---|---|---|---|---|"])
    for fam, labs in (("fixed", ORDER), ("cond", ORDER), ("off", ["–"])):
        for lab in labs:
            for fac in VERT:
                ss = [stats(D.M(fam, lab, fac, k, d=D.final)) for k in (1, 25, 0)]
                if any(s is not None for s in ss):
                    L.append(f"| {fam} | {lab} | {FLAB[fac]} | " + " | ".join(fmt_abs(s) for s in ss) + " |")
    L.append("")

    # ---------------------------------------------------------------- figures
    def curves():
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
        xs = [k if k else 240 for k in KS]
        for ax, fac in zip(axs, VERT):
            for i, lab in enumerate(VERT + ["C"]):
                for fam, ls in (("fixed", "-"), ("cond", "--")):
                    ss = [stats(D.M(fam, lab, fac, k)) for k in KS]
                    if all(s is None for s in ss):
                        continue
                    m = np.array([s["mean"] if s else np.nan for s in ss]); sd = np.array([s["seed_sd"] if s else np.nan for s in ss])
                    ax.plot(xs, m, ls, marker="o", c=f"C{i}", label=f"{fam} λ={lab}")
                    ax.fill_between(xs, m - sd, m + sd, color=f"C{i}", alpha=.1)
            ss = [stats(D.M("off", "–", fac, k)) for k in KS]
            if any(s is not None for s in ss):
                ax.plot(xs, [s["mean"] if s else np.nan for s in ss], "k:", marker="*", label="preference off")
            ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([klab(k) for k in KS])
            ax.set_title(f"{FLAB[fac]} (bands: ± seed sd)"); ax.set_xlabel("labelled examples per class"); ax.grid(alpha=.3)
        axs[0].set_ylabel("held-out accuracy (%)"); axs[0].legend(fontsize=6, ncol=2)
        fig.tight_layout(); fig.savefig(out / "budget_curves.png", dpi=120); plt.close(fig)

    def tradeoff(k):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
        for ax, (u, pth) in zip(axs, (("U1", "R-U1"), ("U2", "R-U2"))):
            for fam, mk, c in (("fixed", "o", "C0"), ("cond", "s", "C1")):
                for lab in ORDER:
                    x, y = stats(D.M(fam, lab, "R", k)), stats(D.M(fam, lab, u, k))
                    if x and y:
                        ax.errorbar(x["mean"], y["mean"], xerr=x["seed_sd"], yerr=y["seed_sd"], fmt=mk, c=c, capsize=2)
                        ax.annotate(lab, (x["mean"], y["mean"]), fontsize=7, color=c)
            pts = [(stats(D.M("cond", lam_key(p), "R", k)), stats(D.M("cond", lam_key(p), u, k))) for p in PATHS[pth]]
            pts = [(x["mean"], y["mean"]) for x, y in pts if x and y]
            if pts:
                ax.plot(*zip(*pts), "-", c="C1", alpha=.6, label=f"conditional, path {pth}")
            x, y = stats(D.M("off", "–", "R", k)), stats(D.M("off", "–", u, k))
            if x and y:
                ax.errorbar(x["mean"], y["mean"], xerr=x["seed_sd"], yerr=y["seed_sd"], fmt="*", c="k", ms=12, label="preference off")
            ax.scatter([], [], c="C0", label="fixed-λ (8A)"); ax.scatter([], [], c="C1", marker="s", label="conditional (8B)")
            ax.set_xlabel(f"R←M1, k={klab(k)} (%)"); ax.set_ylabel(f"{FLAB[u]}, k={klab(k)} (%)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.suptitle(f"common label budget k = {klab(k)} on both axes")
        fig.tight_layout(); fig.savefig(out / f"tradeoff_k{klab(k)}.png", dpi=120); plt.close(fig)

    def effects():
        fig, axs = plt.subplots(2, 3, figsize=(16, 8), sharey="row")
        for r, k in enumerate((25, 0)):
            for ax, v in zip(axs[r], VERT):
                for j, fam in enumerate(FAMILIES):
                    for i, fac in enumerate(VERT):
                        e = res["eff"].get(f"{fam}|{v}-C|{fac}|{klab(k)}")
                        if e:
                            x = j + (i - 1) * 0.25
                            ax.bar(x, e["mean"], width=.24, color=f"C{i}", alpha=1 if fac == v else .45, edgecolor="k" if fac == v else None)
                            ax.plot([x, x], [e["lo"], e["hi"]], "k-", lw=1)
                ax.axhline(0, c="k", lw=.8); ax.set_xticks(range(len(FAMILIES))); ax.set_xticklabels(FAMILIES, fontsize=8)
                ax.set_title(f"vertex {v} − centroid, k={klab(k)} (outlined = targeted)", fontsize=9)
        for i, fac in enumerate(VERT):
            axs[0, 0].bar([], [], color=f"C{i}", label=FLAB[fac])
        axs[0, 0].legend(fontsize=8); axs[0, 0].set_ylabel("Δ accuracy (points)"); axs[1, 0].set_ylabel("Δ accuracy (points)")
        fig.tight_layout(); fig.savefig(out / "paired_effects.png", dpi=120); plt.close(fig)

    for fn in (curves, lambda: tradeoff(25), lambda: tradeoff(0), effects):
        try:
            fn()
        except Exception as e:
            print(f"[warn] figure: {e}")
    (out / "tables.md").write_text("\n".join(L))
    json.dump(res, open(out / "summary_budget.json", "w"), indent=1, default=float)
    print("\n".join(L)); print("->", out)


if __name__ == "__main__":
    main()
