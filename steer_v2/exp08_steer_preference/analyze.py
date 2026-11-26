"""Exp08 summary: Tables A/B/C, preference-response statistics, figures, CKA / transfer / class geometry.

All accuracies are held-out (3000 records), mean over exemplar draws, then mean ± sd over seeds.
Nothing here selects anything; checkpoints were fixed by the validation rule in train.py.

    python steer_v2/exp08_steer_preference/analyze.py --probes icml_outputs/exp08_steer_preference_diagnosis/<date>_probes
"""
import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, PREFS, PATHS, lam_key                     # noqa: E402
from lib.paths import out_dir, PHASES                              # noqa: E402

NAMES = {lam_key(v): k for k, v in PREFS.items()}
ORDER = ["R", "U1", "U2", "C", "RU1", "RU2", "U1U2"]
PRIMARY = [("R M1 1-shot", "m1", "R", 1), ("R M1 full", "m1", "R", 0), ("U1 M1 full", "m1", "U1", 0),
           ("U2 M2 1-shot", "m2", "U2", 1), ("U2 M2 full", "m2", "U2", 0)]
SECONDARY = [("R M2 1-shot", "m2", "R", 1), ("R M2 full", "m2", "R", 0), ("R cat 1-shot", "cat", "R", 1),
             ("R cat full", "cat", "R", 0), ("U1 cat full", "cat", "U1", 0), ("U2 cat full", "cat", "U2", 0),
             ("ctrl U2←M1 full", "m1", "U2", 0), ("ctrl U1←M2 full", "m2", "U1", 0)]
BUDGETS = [1, 5, 10, 25, 50, 0]
FACTOR_COL = {"R": "R M1 1-shot", "U1": "U1 M1 full", "U2": "U2 M2 full"}


def fmt(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.1f}"


def ms(x):
    x = np.asarray(x, float) * 100
    return (np.nan, np.nan) if len(x) == 0 else (x.mean(), x.std())


def cell(x):
    m, s = ms(x)
    return "–" if np.isnan(m) else f"{m:.1f} ± {s:.1f}"


def load_rows(pdir):
    rows = []
    for f in sorted(glob.glob(os.path.join(pdir, "*", "probes.json"))):
        rows += json.load(open(f))
    df = pd.DataFrame(rows)
    df["readout"] = df["readout"].fillna("enc")
    # mean over draws -> one value per (model, which, level, readout, lam, rep, factor, k)
    g = df.groupby(["tag", "arm", "seed", "which", "level", "readout", "lam", "rep", "factor", "k"], dropna=False)
    return g["heldout"].mean().reset_index(), df


def per_seed(d, rep, f, k, **sel):
    q = d[(d.rep == rep) & (d.factor == f) & (d.k == k)]
    for c, v in sel.items():
        q = q[q[c] == v]
    return q.sort_values("seed")["heldout"].values


def model_label(row):
    if row["arm"] == "fixed":
        return "fixed " + NAMES.get(row["lam"], row["lam"])
    return row["arm"]


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def class_ratio(X, y):
    """mean within-class distance to centroid / mean distance between class centroids."""
    cs = np.stack([X[y == c].mean(0) for c in np.unique(y)])
    within = np.mean([np.linalg.norm(X[y == c] - cs[i], axis=1).mean() for i, c in enumerate(np.unique(y))])
    between = np.mean([np.linalg.norm(a - b) for a, b in itertools.combinations(cs, 2)])
    return within / between


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", default=None, help="override output dir (testing)")
    a = ap.parse_args()
    d, raw = load_rows(a.probes)
    out = out_dir("exp08", "summary") if a.out is None else __import__("pathlib").Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Exp08 — does STEER steer its encoder? (held-out 3000; mean ± sd over seeds)", ""]
    enc = d[(d.level == "enc")]
    best = enc[enc.which == "best"]

    # ------------------------------------------------------------- Table A / B
    def table(title, sel_fn, labels, cols):
        L.extend([f"## {title}", "", "| preference | n seeds | " + " | ".join(c[0] for c in cols) + " |",
                  "|---|---|" + "---|" * len(cols)])
        for lab in labels:
            q = sel_fn(lab)
            if q is None or len(q) == 0:
                continue
            n = q.seed.nunique()
            L.append(f"| {lab} | {n} | " + " | ".join(cell(per_seed(q, r, f, k)) for _, r, f, k in cols) + " |")
        L.append("")

    fixed_sel = lambda lab: best[(best.arm == "fixed") & (best.lam == lam_key(PREFS[lab]))]   # noqa: E731
    cond_sel = lambda lab: best[(best.arm == "cond") & (best.lam == (lam_key(PREFS[lab]) if lab in PREFS else lab))]  # noqa
    off_sel = best[best.arm == "off"]
    sets = (("primary", PRIMARY), ("secondary (saturated / controls)", SECONDARY))
    for nm, cols in sets:
        table(f"Table A — fixed-preference models, encoder output h (512-d per modality), {nm}", fixed_sel, ORDER, cols)
        if len(off_sel):
            L.insert(len(L) - 1, "| preference off (retrained, uniform loss) | %d | " % off_sel.seed.nunique()
                     + " | ".join(cell(per_seed(off_sel, r, f, k)) for _, r, f, k in cols) + " |")
    for nm, cols in sets:
        table(f"Table B — one conditional model, lambda varied at inference, encoder output h, {nm}", cond_sel,
              ORDER + ["adapter_off"], cols)
    # paths
    L.extend(["## Table B2 — conditional model along preference paths (evaluation-time sweep)", ""])
    for pname, pts in PATHS.items():
        L.extend([f"**{pname}**, t = " + ", ".join(f"{t:.2f}" for t in np.linspace(0, 1, len(pts))), "",
                  "| t | lambda | " + " | ".join(c[0] for c in PRIMARY) + " |", "|---|---|" + "---|" * len(PRIMARY)])
        for t, p in zip(np.linspace(0, 1, len(pts)), pts):
            q = best[(best.arm == "cond") & (best.lam == lam_key(p))]
            L.append(f"| {t:.2f} | {lam_key(p)} | " + " | ".join(cell(per_seed(q, r, f, k)) for _, r, f, k in PRIMARY) + " |")
        L.append("")

    # ------------------------------------------------------------- final vs best
    L.extend(["## Best-validation vs final checkpoint (primary metrics, encoder output)", "",
              "| model | ckpt | " + " | ".join(c[0] for c in PRIMARY[:3] + PRIMARY[4:]) + " |",
              "|---|---|" + "---|" * 4])
    for arm, lab in [("fixed", x) for x in ORDER] + [("cond", x) for x in ORDER] + [("off", None)]:
        for which in ("best", "final"):
            q = enc[(enc.arm == arm) & (enc.which == which)]
            if lab:
                q = q[q.lam == lam_key(PREFS[lab])]
            if len(q):
                L.append(f"| {arm} {lab or ''} | {which} | " + " | ".join(
                    cell(per_seed(q, r, f, k)) for _, r, f, k in PRIMARY[:3] + PRIMARY[4:]) + " |")
    L.append("")

    # ------------------------------------------------------------- U1 label budget
    L.extend(["## U1 from M1: label-budget curve (examples per class; all = 240)", "",
              "| model | lambda | " + " | ".join(f"k={k or 'all'}" for k in BUDGETS) + " |", "|---|---|" + "---|" * len(BUDGETS)])
    bud = {}
    for arm, lab in [("fixed", x) for x in ORDER] + [("cond", x) for x in ORDER] + [("off", None)]:
        q = best[(best.arm == arm)]
        if lab:
            q = q[q.lam == lam_key(PREFS[lab])]
        if len(q) == 0 or not (q.k == 5).any():
            continue
        vals = [per_seed(q, "m1", "U1", k) for k in BUDGETS]
        bud[f"{arm} {lab or ''}".strip()] = [ms(v) for v in vals]
        L.append(f"| {arm} | {lab or '–'} | " + " | ".join(cell(v) for v in vals) + " |")
    L.append("")

    # ------------------------------------------------------------- preference response
    def contrast(q_at, factor, col):
        """A_k(vertex k) - mean_j!=k A_k(vertex j), per seed; plus the range over the 7 preferences."""
        _, rep, f, k = next(c for c in PRIMARY if c[0] == col)
        own = per_seed(q_at(lam_key(PREFS[factor])), rep, f, k)
        oth = [per_seed(q_at(lam_key(PREFS[j])), rep, f, k) for j in ("R", "U1", "U2") if j != factor]
        n = min([len(own)] + [len(o) for o in oth]) if len(own) else 0
        if n == 0:
            return None
        dlt = own[:n] - np.mean([o[:n] for o in oth], 0)
        allp = [per_seed(q_at(lam_key(PREFS[j])), rep, f, k) for j in ORDER]
        allp = [x for x in allp if len(x)]
        rng = np.ptp([x.mean() for x in allp]) if allp else np.nan
        sd = np.mean([x.std() for x in allp if len(x) > 1]) if allp else np.nan
        return dict(delta=dlt.mean() * 100, delta_sd=dlt.std() * 100, sign=int((np.sign(dlt) > 0).sum()), n=n,
                    range=rng * 100, seed_sd=sd * 100)

    head = d[(d.level == "head") & (d.which == "best")]
    conds = {
        "Objective-level (fixed-λ models, h)": lambda lk: best[(best.arm == "fixed") & (best.lam == lk)],
        "Encoder only, h 512-d (cond)": lambda lk: best[(best.arm == "cond") & (best.lam == lk)],
        "Encoder only, heads, readout none 768-d (cond)": lambda lk: head[(head.arm == "cond") & (head.readout == "none") & (head.lam == lk)],
        "Readout only, heads, readout dim (off)": lambda lk: head[(head.arm == "off") & (head.readout == "dim") & (head.lam == lk)],
        "Full STEER, heads, readout dim (cond)": lambda lk: head[(head.arm == "cond") & (head.readout == "dim") & (head.lam == lk)],
    }
    flags = {"Objective-level (fixed-λ models, h)": ("objective", "no"), "Encoder only, h 512-d (cond)": ("yes", "no"),
             "Encoder only, heads, readout none 768-d (cond)": ("yes", "no"),
             "Readout only, heads, readout dim (off)": ("no", "yes"), "Full STEER, heads, readout dim (cond)": ("yes", "yes")}
    L.extend(["## Table C — preference response by condition", "",
              "Δ_k = A_k(vertex k) − mean A_k(other two vertices), per seed, then mean ± sd; "
              "`+` = seeds with Δ_k > 0; range = max − min of the seed-mean A_k over the 7 preferences; "
              "seed sd = mean over preferences of the across-seed sd at a fixed preference (the noise floor). "
              "Head-level rows probe the bimodal z (R from z, U1 from z, U2 from z); encoder rows use R←M1, U1←M1, U2←M2.", "",
              "| condition | intrinsic steering enabled? | adaptive read-out? | factor | metric | Δ_k | + | range | seed sd |",
              "|---|---|---|---|---|---|---|---|---|"])
    resp = {}
    for cname, q_at in conds.items():
        for fac in ("R", "U1", "U2"):
            for col in ([FACTOR_COL[fac]] + (["R M1 full"] if fac == "R" else ["U2 M2 1-shot"] if fac == "U2" else [])):
                _, rep, f, k = next(c for c in PRIMARY if c[0] == col)
                if cname.startswith(("Encoder only, heads", "Readout", "Full")):
                    qq = lambda lk, q_at=q_at: q_at(lk).assign(rep=lambda x: x.rep.replace({"z": rep}))   # noqa: E731
                else:
                    qq = q_at
                r = contrast(qq, fac, col)
                if r is None:
                    continue
                resp[(cname, fac, col)] = r
                shown = col.replace(" M1", " z").replace(" M2", " z") if "heads" in cname else col
                L.append(f"| {cname} | {flags[cname][0]} | {flags[cname][1]} | {fac} | {shown} | "
                         f"{r['delta']:+.1f} ± {r['delta_sd']:.1f} | {r['sign']}/{r['n']} | {r['range']:.1f} | {r['seed_sd']:.1f} |")
    if len(off_sel):
        L.append("| Preference off (retrained) | no | no | all | – | 0 by construction (one representation) | – | – | "
                 + " / ".join(f"{c[0]} sd {ms(per_seed(off_sel, c[1], c[2], c[3]))[1]:.1f}" for c in PRIMARY[:3] + PRIMARY[4:]) + " |")
    L.append("")
    # head-level absolute values
    L.extend(["## Table C (values) — head-level probes of z, by read-out and preference", "",
              "| model | read-out | preference | R 1-shot | R full | U1 full | U2 1-shot | U2 full |", "|---|---|---|---|---|---|---|---|"])
    for arm in ("cond", "off"):
        for ro in ("dim", "none"):
            for lab in ORDER:
                q = head[(head.arm == arm) & (head.readout == ro) & (head.lam == lam_key(PREFS[lab]))]
                if len(q):
                    L.append(f"| {arm} | {ro} | {lab} | " + " | ".join(cell(per_seed(q, "z", f, k)) for f, k in
                             (("R", 1), ("R", 0), ("U1", 0), ("U2", 1), ("U2", 0))) + " |")
    L.append("")

    # ------------------------------------------------------------- training diagnostics
    ck_root = PHASES["checkpoints"]
    L.extend(["## Training diagnostics", "", "| run | best epoch | val@best | val@final | train-eval@final | gap final | dW/W m1 (r,u) | dW/W m2 (r,u) | min |",
              "|---|---|---|---|---|---|---|---|---|"])
    logs = {}
    for ck in sorted(glob.glob(str(ck_root / "exp08_*"))):
        if not os.path.exists(os.path.join(ck, "config.json")):
            continue
        cfg = json.load(open(os.path.join(ck, "config.json"))); lg = json.load(open(os.path.join(ck, "train_log.json")))
        logs[cfg["name"]] = lg
        f = lg[-1]
        dw = lambda x: "–" if x is None else f"{x['r']:.3f}, {x['u']:.3f}"   # noqa: E731
        L.append(f"| {cfg['name']} | {cfg['best_epoch']} | {cfg['best_val']:.3f} | {f['val']['total']:.3f} | "
                 f"{f['train_eval']['total']:.3f} | {f['val']['total'] - f['train_eval']['total']:+.3f} | {dw(f['dw_m1'])} | "
                 f"{dw(f['dw_m2'])} | {cfg['minutes']:.0f} |")
    L.append("")
    # probe-side diagnostics
    L.extend(["## Restoration and adapter diagnostics", "", "| probe run | restore max abs diff | cos(h at V1 loader scale 1.0, h at trained scale) C-pref m1/m2 | LoRA output share ‖ΔW f‖/‖W f‖ at R / U1 / U2 / C (m1) |",
              "|---|---|---|---|"])
    for f in sorted(glob.glob(os.path.join(a.probes, "*", "diag.json"))):
        g = json.load(open(f))
        v1 = g.get("v1_loader_scale", {}).get("cos_h_v1_vs_trained", {}).get("C")
        lr = g.get("lora_output_ratio", {})
        share = " / ".join(fmt(lr[lam_key(PREFS[x])][0] * 100) + "%" if lam_key(PREFS[x]) in lr else "–" for x in ("R", "U1", "U2", "C"))
        L.append(f"| {g['tag']}_{g['which']} | {g['restore_max_abs_diff']:.1e} | {'–' if v1 is None else f'{v1[0]:.4f} / {v1[1]:.4f}'} | {share} |")
    L.append("")

    # ------------------------------------------------------------- geometry: CKA, transfer, class ratios
    held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    yh = {f: np.array([r[f] for r in held]) for f in ("R", "U1", "U2")}
    feats = {}
    for fd in glob.glob(os.path.join(a.probes, "*_best", "feats")):
        tag = os.path.basename(os.path.dirname(fd))[:-5]
        for fz in glob.glob(os.path.join(fd, "*.npz")):
            z = np.load(fz)
            feats[(tag, os.path.basename(fz)[:-4])] = {"m1": z["m1"].astype(np.float32), "m2": z["m2"].astype(np.float32)}
    sub = np.random.default_rng(0).choice(len(held), 1500, replace=False)
    geo = {}
    # cond: within-model CKA across preferences (mean over seeds)
    ck_lams = [lam_key(PREFS[x]) for x in ORDER] + ["adapter_off"]
    cond_tags = sorted({t for t, _ in feats if t.startswith("exp08_cond")})
    if cond_tags:
        for mod in ("m1", "m2"):
            M = np.full((len(ck_lams), len(ck_lams)), np.nan)
            for i, j in itertools.product(range(len(ck_lams)), repeat=2):
                v = [cka(feats[(t, ck_lams[i])][mod][sub], feats[(t, ck_lams[j])][mod][sub]) for t in cond_tags
                     if (t, ck_lams[i]) in feats and (t, ck_lams[j]) in feats]
                M[i, j] = np.mean(v) if v else np.nan
            geo[f"cka_cond_{mod}"] = M.tolist()
    # fixed (+ off): cross-model CKA using DIFFERENT seeds only; diagonal = same lambda, other seed
    fx = sorted({(t, l) for t, l in feats if t.startswith(("exp08_fixed", "exp08_off"))})
    if fx:
        labs = [lam_key(PREFS[x]) for x in ORDER] + ["off"]
        def key_of(t, l):
            return "off" if t.startswith("exp08_off") else l
        seed_of = lambda t: t.rsplit("_s", 1)[1]                      # noqa: E731
        for mod in ("m1", "m2"):
            M = np.full((len(labs), len(labs)), np.nan)
            for i, j in itertools.product(range(len(labs)), repeat=2):
                v = [cka(feats[p][mod][sub], feats[q][mod][sub]) for p, q in itertools.product(fx, fx)
                     if key_of(*p) == labs[i] and key_of(*q) == labs[j] and seed_of(p[0]) != seed_of(q[0])]
                M[i, j] = np.mean(v) if v else np.nan
            geo[f"cka_fixed_crossseed_{mod}"] = M.tolist()
    # class-geometry ratio (within / between, lower = more separated) per model
    L.extend(["## Class geometry on h (within-class / between-centroid distance; lower = factor more separated)", "",
              "| model | preference | R in m1 | U1 in m1 | R in m2 | U2 in m2 |", "|---|---|---|---|---|---|"])
    cg = {}
    for (t, l), fz in feats.items():
        nm = ("cond" if "cond" in t else "off" if "off" in t else "fixed")
        lab = NAMES.get(l, l)
        if nm == "fixed" and NAMES.get(l) is None:
            continue
        key = (nm, lab)
        cg.setdefault(key, []).append([class_ratio(fz["m1"][sub], yh["R"][sub]), class_ratio(fz["m1"][sub], yh["U1"][sub]),
                                       class_ratio(fz["m2"][sub], yh["R"][sub]), class_ratio(fz["m2"][sub], yh["U2"][sub])])
    for (nm, lab), v in sorted(cg.items(), key=lambda kv: (kv[0][0], ORDER.index(kv[0][1]) if kv[0][1] in ORDER else 99)):
        v = np.array(v)
        L.append(f"| {nm} | {lab} | " + " | ".join(f"{m:.3f} ± {s:.3f}" for m, s in zip(v.mean(0), v.std(0))) + " |")
    L.append("")
    # transfer
    tr = []
    for f in glob.glob(os.path.join(a.probes, "exp08_cond_*_best", "transfer.json")):
        tr += json.load(open(f))
    T = pd.DataFrame(tr)
    if len(T):
        L.extend(["## Cross-preference probe transfer (cond): full probe fit at row preference, tested at column preference", ""])
        for (rep, f), q in T.groupby(["rep", "factor"]):
            P = q.groupby(["fit", "eval"]).heldout.mean().unstack() * 100
            P = P.loc[[x for x in ck_lams if x in P.index], [x for x in ck_lams if x in P.columns]]
            L.extend([f"**{f} from {rep.upper()}**", "", "| fit \\ eval | " + " | ".join(NAMES.get(c, c) for c in P.columns) + " |",
                      "|---|" + "---|" * len(P.columns)])
            for r_, row in P.iterrows():
                L.append(f"| {NAMES.get(r_, r_)} | " + " | ".join(f"{v:.1f}" for v in row.values) + " |")
            L.append("")
    if geo:
        L.extend(["## Linear CKA on h (held-out subsample of 1500)", ""])
        for k, M in geo.items():
            labs = [NAMES.get(x, x) for x in (ck_lams if "cond" in k else [lam_key(PREFS[x]) for x in ORDER] + ["off"])]
            L.extend([f"**{k}**", "", "| | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs)])
            for lb, row in zip(labs, M):
                L.append(f"| {lb} | " + " | ".join(fmt(x) if np.isnan(x) else f"{x:.3f}" for x in row) + " |")
            L.append("")

    # ------------------------------------------------------------- figures
    def fig1():
        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        for ax, fac in zip(axs, ("R", "U1", "U2")):
            col = FACTOR_COL[fac]; _, rep, f, k = next(c for c in PRIMARY if c[0] == col)
            idx = ("R", "U1", "U2").index(fac)
            for arm, mk, sel in (("fixed", "o", fixed_sel), ("cond", "s", cond_sel)):
                for lab in ORDER:
                    v = per_seed(sel(lab), rep, f, k) * 100
                    if len(v):
                        x = PREFS[lab][idx] + (0.01 if arm == "cond" else -0.01)
                        ax.scatter([x] * len(v), v, marker=mk, c="C0" if arm == "fixed" else "C1", alpha=.5,
                                   label=None)
                        ax.errorbar(x, v.mean(), yerr=v.std(), fmt=mk, c="C0" if arm == "fixed" else "C1", capsize=3)
            if len(off_sel):
                m_, s_ = ms(per_seed(off_sel, rep, f, k))
                ax.axhspan(m_ - s_, m_ + s_, color="grey", alpha=.25); ax.axhline(m_, c="grey", ls="--")
            ax.set_xlabel(f"λ_{fac}"); ax.set_ylabel(f"{col} (%)"); ax.set_title(col); ax.grid(alpha=.3)
        axs[0].scatter([], [], c="C0", label="fixed-λ models (8A)"); axs[0].scatter([], [], c="C1", marker="s", label="conditional model (8B)")
        axs[0].fill_between([], [], color="grey", alpha=.25, label="preference off ±sd"); axs[0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "fig1_accuracy_vs_preference.png", dpi=120); plt.close(fig)

    def fig2():
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, (ucol, pth) in zip(axs, (("U1 M1 full", "R-U1"), ("U2 M2 full", "R-U2"))):
            _, ur, uf, uk = next(c for c in PRIMARY if c[0] == ucol)
            for arm, sel, c in (("fixed", fixed_sel, "C0"), ("cond", cond_sel, "C1")):
                for lab in ORDER:
                    q = sel(lab)
                    x, y = per_seed(q, "m1", "R", 1) * 100, per_seed(q, ur, uf, uk) * 100
                    if len(x) and len(y):
                        ax.errorbar(x.mean(), y.mean(), xerr=x.std(), yerr=y.std(), fmt="o" if arm == "fixed" else "s", c=c, capsize=2)
                        ax.annotate(lab, (x.mean(), y.mean()), fontsize=7, color=c)
            xs, ys = [], []
            for p in PATHS[pth]:
                q = best[(best.arm == "cond") & (best.lam == lam_key(p))]
                x, y = per_seed(q, "m1", "R", 1), per_seed(q, ur, uf, uk)
                if len(x):
                    xs.append(x.mean() * 100); ys.append(y.mean() * 100)
            ax.plot(xs, ys, "-", c="C1", alpha=.6, label=f"cond path {pth}")
            if len(off_sel):
                ax.scatter(per_seed(off_sel, "m1", "R", 1).mean() * 100, per_seed(off_sel, ur, uf, uk).mean() * 100, c="k", marker="*", s=120, label="preference off")
            ax.set_xlabel("R M1 1-shot (%)"); ax.set_ylabel(ucol + " (%)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "fig2_tradeoffs.png", dpi=120); plt.close(fig)

    def fig3():
        names = list(conds)
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
        for ax, fac in zip(axs, ("R", "U1", "U2")):
            col = FACTOR_COL[fac]
            vals = [resp.get((n, fac, col)) for n in names]
            ax.bar(range(len(names)), [v["delta"] if v else 0 for v in vals], yerr=[v["delta_sd"] if v else 0 for v in vals],
                   color=["C2", "C1", "C1", "C3", "C4"], capsize=3)
            for i, v in enumerate(vals):
                if v:
                    ax.plot([i - .4, i + .4], [v["seed_sd"]] * 2, "k:", lw=1); ax.plot([i - .4, i + .4], [-v["seed_sd"]] * 2, "k:", lw=1)
            ax.axhline(0, c="k", lw=.8); ax.set_xticks(range(len(names)))
            ax.set_xticklabels([n.split(",")[0].replace(" (", "\n(") for n in names], fontsize=7, rotation=20)
            ax.set_title(f"Δ_{fac} on {col} (dotted: ± seed sd)"); ax.set_ylabel("points")
        fig.tight_layout(); fig.savefig(out / "fig3_encoder_vs_readout.png", dpi=120); plt.close(fig)

    def fig4():
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for i, (col, rep, f, k) in enumerate(PRIMARY):
            for lab in ORDER:
                x, y = per_seed(fixed_sel(lab), rep, f, k), per_seed(cond_sel(lab), rep, f, k)
                if len(x) and len(y):
                    ax.errorbar(x.mean() * 100, y.mean() * 100, xerr=x.std() * 100, yerr=y.std() * 100, fmt="o", c=f"C{i}",
                                label=col if lab == "R" else None, capsize=2)
        lim = ax.get_xlim(); ax.plot([0, 100], [0, 100], "k--", lw=.8); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.set_xlabel("fixed-λ model trained at λ (%)"); ax.set_ylabel("conditional model evaluated at λ (%)")
        ax.legend(fontsize=7); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / "fig4_fixed_vs_conditional.png", dpi=120); plt.close(fig)

    def fig5():
        groups = {"cond": [], "off": []}
        for n in logs:
            groups.setdefault("fixed " + n.split("_")[2] if "fixed" in n else n.split("_")[1], []).append(n)
        groups = {k: v for k, v in groups.items() if v}
        nc = 4; nr = int(np.ceil(len(groups) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(4 * nc, 3 * nr), squeeze=False)
        for ax, (g, ns) in zip(axs.flat, sorted(groups.items())):
            for n in ns:
                lg = logs[n]; ep = [r["epoch"] for r in lg]
                ax.plot(ep, [r["train_running"] for r in lg], c="C0", alpha=.6)
                ax.plot(ep, [r["train_eval"]["total"] for r in lg], c="C1", alpha=.6)
                ax.plot(ep, [r["val"]["total"] for r in lg], c="C2", alpha=.6)
            ax.set_title(g, fontsize=9); ax.grid(alpha=.3)
        axs.flat[0].plot([], [], c="C0", label="train (running)"); axs.flat[0].plot([], [], c="C1", label="train (eval)")
        axs.flat[0].plot([], [], c="C2", label="val"); axs.flat[0].legend(fontsize=7)
        for ax in list(axs.flat)[len(groups):]:
            ax.axis("off")
        fig.tight_layout(); fig.savefig(out / "fig5_training_curves.png", dpi=110); plt.close(fig)

    def fig6():
        ks = [k for k in geo]
        fig, axs = plt.subplots(1, len(ks) + (3 if len(T) else 0), figsize=(4.2 * (len(ks) + 3), 4), squeeze=False)
        axs = axs[0]
        for ax, k in zip(axs, ks):
            M = np.array(geo[k]); labs = [NAMES.get(x, x) for x in (ck_lams if "cond" in k else [lam_key(PREFS[x]) for x in ORDER] + ["off"])]
            im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis"); ax.set_xticks(range(len(labs))); ax.set_yticks(range(len(labs)))
            ax.set_xticklabels(labs, fontsize=7, rotation=90); ax.set_yticklabels(labs, fontsize=7); ax.set_title(k, fontsize=8)
            for i, j in itertools.product(range(len(labs)), repeat=2):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5, color="w")
        if len(T):
            for ax, ((rep, f), q) in zip(axs[len(ks):], T.groupby(["rep", "factor"])):
                P = q.groupby(["fit", "eval"]).heldout.mean().unstack() * 100
                P = P.loc[[x for x in ck_lams if x in P.index], [x for x in ck_lams if x in P.columns]]
                ax.imshow(P.values, cmap="magma"); labs = [NAMES.get(x, x) for x in P.index]
                ax.set_xticks(range(len(labs))); ax.set_yticks(range(len(labs)))
                ax.set_xticklabels(labs, fontsize=7, rotation=90); ax.set_yticklabels(labs, fontsize=7)
                ax.set_title(f"transfer {f}←{rep.upper()} (fit row, eval col)", fontsize=8)
                for i, j in itertools.product(range(len(labs)), repeat=2):
                    ax.text(j, i, f"{P.values[i, j]:.0f}", ha="center", va="center", fontsize=6, color="c")
        fig.tight_layout(); fig.savefig(out / "fig6_similarity_transfer.png", dpi=120); plt.close(fig)

    def fig7():
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        xs = [k if k else 240 for k in BUDGETS]
        for i, (n, v) in enumerate(bud.items()):
            if n.split()[-1] in ("RU1", "RU2", "U1U2"):
                continue
            m_ = [x[0] for x in v]; s_ = [x[1] for x in v]
            ax.errorbar(xs, m_, yerr=s_, marker="o" if n.startswith("fixed") else "s", ls="-" if n.startswith("fixed") else "--",
                        capsize=2, label=n)
        ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([str(k or "all") for k in BUDGETS])
        ax.set_xlabel("labelled examples per class"); ax.set_ylabel("U1 from M1, held-out (%)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "fig7_u1_label_budget.png", dpi=120); plt.close(fig)

    for fn in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        try:
            fn()
        except Exception as e:                       # a missing arm must not block the tables
            print(f"[warn] {fn.__name__}: {e}")
    (out / "tables.md").write_text("\n".join(L))
    json.dump({"response": {" | ".join(k): v for k, v in resp.items()}, "geometry": geo}, open(out / "summary.json", "w"), indent=1)
    print("\n".join(L)); print("->", out)


if __name__ == "__main__":
    main()
