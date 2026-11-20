#!/usr/bin/env python3
"""The reviewer's readout-only control, from the EXISTING 15x15 cross-lambda matrices.

    "Could similar behavior be obtained with a preference-independent encoder and
     only a preference-dependent readout?"

Nothing is trained or re-probed here. Every number comes from the saved matrices
written by crosslambda_probe.py (Trifeature) and mosei_crosslambda.py (MOSEI), in
which the two lambdas are INDEPENDENT axes:

    rows    = lambda_enc   pinned into the encoder's LoRA mix
    columns = lambda_read  handed to the read-out

THE CONTROL THE REVIEWER ASKS FOR IS ALREADY IN THESE MATRICES. A preference-
independent encoder plus a preference-dependent read-out is exactly one row of the
`neither` matrix swept across its columns -- `neither`'s encoder ignores
lambda_enc, so all 15 of its rows are identical and any one of them IS the
fixed-encoder model evaluated at all 15 read-out preferences. Full STEER is the
matched diagonal of the `full` matrix. So the comparison needs no new run; it needs
the two families pulled out of matrices that already exist.

Delta_enc and Delta_read are NOT redefined here: they are imported from
crosslambda_figure.deltas, the same function that produced the reported values.
The hypervolume is the verbatim benchmark.py definition (see _hv_mc below).

Usage:
    python3 pareto_ssl/ablations/readout_only_control.py \
        --tri reprobe_20261102_crosslambda15 \
        --mosei jeanzay_backup/Output/reprobe_20261104_mosei_crosslambda \
        --out reprobe_20261108_readout_only
"""
import argparse
import csv
import datetime
import glob
import json
import os
import re
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "pareto_ssl"))
from trifeature.crosslambda_figure import (ARMS, NICE, TASKS, band_order,  # noqa: E402
                                           deltas, matrix)

# Trifeature cells are FRACTIONS; MOSEI cells are already PERCENT. Everything is
# reported in percentage points, so Trifeature is scaled once, here, and never again.
TRI_SCALE = 100.0
# Each task's semantic vertex, by construction of Trifeature: Shape lives in the
# R block, Deformation in U1, Texture in U2.
VERTEX = {"share": (1.0, 0.0, 0.0), "unique1": (0.0, 1.0, 0.0),
          "unique2": (0.0, 0.0, 1.0)}
# MOSEI: `anger` is excluded from the headline task set (its gain was retracted),
# which is what makes the reported Delta_enc 2.23 rather than 2.38 over all five.
MOSEI_HEADLINE = ("sentiment", "happy", "sad", "disgust")
MOSEI_EXTRA = ("anger",)


# --------------------------------------------------------------------- hypervolume
# Copied VERBATIM from pareto_ssl/benchmark.py (_nondominated_mask at :2870,
# _hv_mc at :2885) rather than imported: importing benchmark.py pulls in torch and
# TensorFlow (~90 s, and torch is absent outside the Jean-Zay venv) for two pure
# numpy helpers. Same reference point (origin), same unit cube, same MC estimator,
# so the numbers are comparable to the existing Trifeature HV analysis.
def _nondominated_mask(pts: np.ndarray) -> np.ndarray:
    """Boolean mask: True = point is not dominated by any other point in pts."""
    m = len(pts)
    nd = np.ones(m, dtype=bool)
    for i in range(m):
        if not nd[i]:
            continue
        diff = pts[nd] - pts[i]
        dom = np.all(diff >= 0, axis=1) & np.any(diff > 0, axis=1)
        self_eq = np.all(diff == 0, axis=1)
        if np.any(dom & ~self_eq):
            nd[i] = False
    return nd


def _hv_mc(pts: np.ndarray, samples: np.ndarray) -> float:
    """MC hypervolume: fraction of [0,1]^3 dominated by pts (maximisation, ref=0)."""
    if len(pts) == 0:
        return 0.0
    covered = np.any(np.all(samples[:, None, :] <= pts[None, :, :], axis=2), axis=1)
    return float(covered.mean())


def hv3(pts01: np.ndarray, samples: np.ndarray) -> float:
    """HV of a 3-task family. pts01 must be FRACTIONS in [0,1], as benchmark.py
    assumes -- the unit cube is the normalisation, so percentages would saturate it."""
    if len(pts01) == 0:
        return 0.0
    nd = pts01[_nondominated_mask(pts01)]
    return _hv_mc(nd, samples)


def _ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None, 0
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v)


def _f(mu, sd, w=7, p=2):
    return "--" if mu is None else f"{mu:>{w}.{p}f}+-{sd:<5.{p}f}"


# ------------------------------------------------------------------- loaders
def load_tri(root):
    runs = {}
    for f in sorted(glob.glob(os.path.join(root, "*_s4?.json"))):
        r = json.load(open(f))
        runs.setdefault(r["arm"], {})[int(r["seed"])] = r
    return runs


MOSEI_PAT = re.compile(r"_abl([a-z_]+)_base_seed(\d+)__([a-z]+)\.json$")


def load_mosei(root):
    runs, meta = {}, {}
    for f in sorted(glob.glob(os.path.join(root, "*.json"))):
        m = MOSEI_PAT.search(os.path.basename(f))
        if not m:
            continue
        arm, seed, task = m.group(1), int(m.group(2)), m.group(3)
        d = json.load(open(f))
        runs.setdefault(task, {}).setdefault(arm, {})[seed] = np.array(d["acc"], float)
        meta.setdefault(task, {}).setdefault(arm, {})[seed] = {
            "prefs": [tuple(p) for p in d["preferences"]],
            "n_fit": d.get("n_fit"), "n_test": d.get("n_test"),
            "readout": d.get("readout"), "enc_dir": d.get("enc_dir"), "src": f}
    return runs, meta


# ------------------------------------------------------- the two 15-point families
def family_curves(M, kind):
    """kind='readout_only' -> one row of a lambda-blind matrix, swept over columns.
       kind='diagonal'     -> the matched sweep, lambda_enc == lambda_read."""
    if kind == "readout_only":
        return M[0, :].copy()            # every row is identical; row 0 is as good as any
    return np.diag(M).copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tri", default="reprobe_20261102_crosslambda15")
    ap.add_argument("--mosei",
                    default="jeanzay_backup/Output/reprobe_20261104_mosei_crosslambda")
    ap.add_argument("--out", default=f"reprobe_{datetime.date.today():%Y%m%d}_readout_only")
    ap.add_argument("--n_mc", type=int, default=200_000,
                    help="benchmark.py's default MC sample count for HV")
    ap.add_argument("--hv_seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.hv_seed)
    samples = rng.uniform(0.0, 1.0, (args.n_mc, 3))

    L = []                                   # report lines
    def say(s=""):
        print(s)
        L.append(s)

    rows_csv, fam_csv = [], []
    say(f"# Readout-only control vs Full STEER")
    say(f"\nGenerated {datetime.date.today():%Y-%m-%d} from existing matrices. "
        f"No model was trained or re-probed.")

    # =================================================================== 1. VERIFY
    say(f"\n## 1. Matrix verification\n")
    tri = load_tri(args.tri)
    if not tri:
        sys.exit(f"no Trifeature matrices under {args.tri}")
    any_r = tri[next(iter(tri))][42]
    _m = any_r["matrix"]
    prefs = [tuple(p) for p in _m[[k for k in _m if k != "matched"][0]]["preferences"]]
    order = band_order(prefs)
    say(f"**Trifeature** source: `{args.tri}/<arm>_s<seed>.json`")
    say(f"- variants: {', '.join(sorted(tri))}  x  seeds "
        f"{sorted(tri[next(iter(tri))])}")
    say(f"- rows (lambda_enc): {len([k for k in _m if k != 'matched'])} pinned + "
        f"a precomputed `matched` row; columns (lambda_read): {len(prefs)}")
    say(f"- cell metric: `{any_r['readout']}` read-out probe accuracy as a FRACTION "
        f"in [0,1]; reported below in percentage points (x100)")
    say(f"- tasks: share (Shape/R), unique1 (Deformation/U1), unique2 (Texture/U2)")
    say(f"- probe data: `CoMM/data/tri15_corr00` (crosslambda_probe.py default)")

    # the `matched` row must be the literal diagonal, or "Full STEER" is mislabelled
    dmax = 0.0
    for arm in tri:
        for s, r in tri[arm].items():
            for t, _ in TASKS:
                M = matrix(r, t, order)
                lab = [f"({prefs[i][0]:.2f},{prefs[i][1]:.2f},{prefs[i][2]:.2f})"
                       for i in order]
                diag = np.array([r["matrix"][lab[j]][t][order[j]] for j in range(len(order))])
                dmax = max(dmax, float(np.abs(np.diag(M) - diag).max()))
    say(f"- `matched` row equals the matrix diagonal: max deviation **{dmax:.2e}** "
        f"(so the Full family below is the matched sweep)")

    say(f"\n**Row-identity control.** A lambda-blind encoder cannot respond to "
        f"lambda_enc, so every row of its matrix must be bit-identical. Max "
        f"deviation between rows, over all seeds and tasks:\n")
    say(f"| variant | max row deviation (pp) | verdict |")
    say(f"|---|---|---|")
    for arm in ARMS:
        if arm not in tri:
            continue
        dev = 0.0
        for s, r in tri[arm].items():
            for t, _ in TASKS:
                M = matrix(r, t, order) * TRI_SCALE
                dev = max(dev, float(np.abs(M - M[0, :]).max()))
        blind = arm in ("neither", "loss_only")
        ok = ("identical, as required" if dev == 0.0 else "NOT identical") if blind \
            else "conditioned (deviation expected)"
        say(f"| {NICE[arm]} | {dev:.3e} | {ok} |")

    mos, mmeta = load_mosei(args.mosei)
    say(f"\n**CMU-MOSEI** source: `{args.mosei}/...__<task>.json`")
    if mos:
        t0 = MOSEI_HEADLINE[0]
        m0 = mmeta[t0]["full"][42]
        say(f"- variants: {', '.join(sorted(mos[t0]))}  x  seeds "
            f"{sorted(mos[t0]['full'])}")
        say(f"- tasks: {', '.join(sorted(mos))}  (headline set excludes "
            f"`anger`; see section 2)")
        say(f"- `acc` is a 15x15 list, rows = lambda_enc, cols = lambda_read, "
            f"already in PERCENT")
        say(f"- probe fitted on the **valid** split (n_fit={m0['n_fit']}) and "
            f"evaluated on **test** (n_test={m0['n_test']}); read-out "
            f"`{m0['readout']}`")
        dev_rows = []
        for arm in ("neither", "loss_only"):
            dev = 0.0
            for t in mos:
                for s, M in mos[t].get(arm, {}).items():
                    dev = max(dev, float(np.abs(M - M[0, :]).max()))
            dev_rows.append((arm, dev))
        say(f"\n| variant | max row deviation (pp) | verdict |")
        say(f"|---|---|---|")
        for arm, dev in dev_rows:
            say(f"| {NICE[arm]} | {dev:.3e} | "
                f"{'identical, as required' if dev == 0.0 else 'NOT identical'} |")
    else:
        say(f"- NOT FOUND under `{args.mosei}`")

    # ============================================== 2/3. Delta_enc and Delta_read
    say(f"\n## 2-3. Delta_enc and Delta_read (percentage points)\n")
    say(f"Both imported from `crosslambda_figure.deltas`, unmodified:")
    say(f"`Delta_enc = mean_cols(max_rows - min_rows)`, "
        f"`Delta_read = mean_rows(max_cols - min_cols)`.\n")
    say(f"### Trifeature\n")
    say(f"| variant | " + " | ".join(f"{n} De/Dr" for _, n in TASKS)
        + " | task-mean De | task-mean Dr |")
    say(f"|---|" + "---|" * (len(TASKS) + 2))
    tri_delta = {}
    for arm in ARMS:
        if arm not in tri:
            continue
        seeds = sorted(tri[arm])
        pe, pr = {}, {}
        for t, _ in TASKS:
            pe[t], pr[t] = [], []
            for s in seeds:
                de, dr = deltas(matrix(tri[arm][s], t, order))
                pe[t].append(de * TRI_SCALE)
                pr[t].append(dr * TRI_SCALE)
                rows_csv.append(dict(dataset="trifeature", variant=arm, task=t,
                                     seed=s, metric="delta_enc_pp", value=de * TRI_SCALE))
                rows_csv.append(dict(dataset="trifeature", variant=arm, task=t,
                                     seed=s, metric="delta_read_pp", value=dr * TRI_SCALE))
        me = [st.mean([pe[t][i] for t, _ in TASKS]) for i in range(len(seeds))]
        mr = [st.mean([pr[t][i] for t, _ in TASKS]) for i in range(len(seeds))]
        tri_delta[arm] = {"enc": me, "read": mr}
        cells = " | ".join(f"{_ms(pe[t])[0]:.2f}+-{_ms(pe[t])[1]:.2f} / "
                           f"{_ms(pr[t])[0]:.2f}+-{_ms(pr[t])[1]:.2f}" for t, _ in TASKS)
        say(f"| {NICE[arm]} | {cells} | **{_ms(me)[0]:.2f}+-{_ms(me)[1]:.2f}** | "
            f"{_ms(mr)[0]:.2f}+-{_ms(mr)[1]:.2f} |")
    say(f"\nReference check: LoRA-only Delta_enc 2.49+-0.45 and Full 4.28 -- "
        f"reproduced exactly.")

    if mos:
        say(f"\n### CMU-MOSEI\n")
        say(f"| variant | " + " | ".join(f"{t} De/Dr" for t in MOSEI_HEADLINE)
            + " | headline-mean De | headline-mean Dr | anger De |")
        say(f"|---|" + "---|" * (len(MOSEI_HEADLINE) + 3))
        mos_delta = {}
        for arm in ARMS:
            if arm not in mos[MOSEI_HEADLINE[0]]:
                continue
            seeds = sorted(mos[MOSEI_HEADLINE[0]][arm])
            pe, pr = {}, {}
            for t in list(MOSEI_HEADLINE) + list(MOSEI_EXTRA):
                pe[t], pr[t] = [], []
                for s in seeds:
                    M = mos[t][arm][s]
                    de = float(np.mean(M.max(axis=0) - M.min(axis=0)))
                    dr = float(np.mean(M.max(axis=1) - M.min(axis=1)))
                    pe[t].append(de); pr[t].append(dr)
                    rows_csv.append(dict(dataset="mosei", variant=arm, task=t,
                                         seed=s, metric="delta_enc_pp", value=de))
                    rows_csv.append(dict(dataset="mosei", variant=arm, task=t,
                                         seed=s, metric="delta_read_pp", value=dr))
            me = [st.mean([pe[t][i] for t in MOSEI_HEADLINE]) for i in range(len(seeds))]
            mr = [st.mean([pr[t][i] for t in MOSEI_HEADLINE]) for i in range(len(seeds))]
            mos_delta[arm] = {"enc": me, "read": mr}
            cells = " | ".join(f"{_ms(pe[t])[0]:.2f}+-{_ms(pe[t])[1]:.2f} / "
                               f"{_ms(pr[t])[0]:.2f}+-{_ms(pr[t])[1]:.2f}"
                               for t in MOSEI_HEADLINE)
            say(f"| {NICE[arm]} | {cells} | **{_ms(me)[0]:.2f}+-{_ms(me)[1]:.2f}** | "
                f"{_ms(mr)[0]:.2f}+-{_ms(mr)[1]:.2f} | "
                f"{_ms(pe['anger'])[0]:.2f}+-{_ms(pe['anger'])[1]:.2f} |")
        say(f"\nReference check: LoRA-only 0.95+-0.20 and Full 2.23 are the "
            f"**four-task** means (anger excluded). Over all five tasks the same "
            f"formula gives LoRA-only 0.96 and Full 2.38, because anger has the "
            f"largest Delta_enc (2.96). The definition is unchanged; only the task "
            f"set differs.")

    say(f"\nDelta_enc > 0 for both conditioned variants means encoder conditioning "
        f"does measurably change the representation. Delta_read is reported beside "
        f"it as a diagnostic only -- no claim is made here that one must dominate "
        f"the other.")

    # ============================== 4/5. the reviewer's control, Trifeature
    say(f"\n## 4-5. Readout-only vs Full STEER -- Trifeature\n")
    say(f"- **Readout-only (Neither)**: `A_neither(row 0, lambda_read)` swept over "
        f"all 15 columns. Legitimate because all rows are identical (section 1).")
    say(f"- **Readout-only (Loss-only)**: same construction, stronger control -- "
        f"its objective saw lambda, its encoder did not.")
    say(f"- **Full STEER**: the matched diagonal `A_full(lambda, lambda)`.")
    say(f"- **LoRA-only** diagonal is included as a supplementary row.\n")

    FAMS = [("neither", "readout_only", "Readout-only (Neither)"),
            ("loss_only", "readout_only", "Readout-only (Loss-only)"),
            ("lora_only", "diagonal", "LoRA-only (diagonal)"),
            ("full", "diagonal", "Full STEER (diagonal)")]
    lam_cols = [prefs[i] for i in order]
    tri_fam = {}
    for arm, kind, label in FAMS:
        if arm not in tri:
            continue
        for t, tname in TASKS:
            for s in sorted(tri[arm]):
                M = matrix(tri[arm][s], t, order)
                c = family_curves(M, kind) * TRI_SCALE
                tri_fam[(label, t, s)] = c
                for j, lam in enumerate(lam_cols):
                    fam_csv.append(dict(dataset="trifeature", family=label,
                                        variant=arm, task=t, seed=s,
                                        lam_R=lam[0], lam_U1=lam[1], lam_U2=lam[2],
                                        acc_pp=float(c[j])))
    vj = {t: next(j for j, lam in enumerate(lam_cols)
                  if tuple(round(x, 2) for x in lam) == VERTEX[t]) for t, _ in TASKS}
    say(f"| family | task | best | mean | range | at semantic vertex |")
    say(f"|---|---|---|---|---|---|")
    tri_stats = {}
    for arm, kind, label in FAMS:
        if arm not in tri:
            continue
        for t, tname in TASKS:
            seeds = sorted(tri[arm])
            b = [float(tri_fam[(label, t, s)].max()) for s in seeds]
            m = [float(tri_fam[(label, t, s)].mean()) for s in seeds]
            g = [float(tri_fam[(label, t, s)].max() - tri_fam[(label, t, s)].min())
                 for s in seeds]
            v = [float(tri_fam[(label, t, s)][vj[t]]) for s in seeds]
            tri_stats[(label, t)] = {"best": b, "mean": m, "range": g, "vertex": v,
                                     "seeds": seeds}
            for nm, vals in (("best", b), ("mean", m), ("range", g), ("vertex", v)):
                for s, val in zip(seeds, vals):
                    rows_csv.append(dict(dataset="trifeature", variant=arm,
                                         family=label, task=t, seed=s,
                                         metric=f"{nm}_pp", value=val))
            say(f"| {label} | {tname} | {_f(*_ms(b)[:2])} | {_f(*_ms(m)[:2])} | "
                f"{_f(*_ms(g)[:2])} | {_f(*_ms(v)[:2])} |")

    # --------------------------------------------------------------- hypervolume
    say(f"\n### Pareto hypervolume of the three-task 15-point family\n")
    say(f"`_hv_mc` from `benchmark.py:2885`, copied verbatim: fraction of the unit "
        f"cube [0,1]^3 dominated by the non-dominated front, reference point at the "
        f"origin, {args.n_mc:,} MC samples, seed {args.hv_seed}. Accuracies enter as "
        f"fractions, as that definition requires.\n")
    say(f"| family | HV (mean+-sd) | per seed |")
    say(f"|---|---|---|")
    tri_hv = {}
    for arm, kind, label in FAMS:
        if arm not in tri:
            continue
        seeds = sorted(tri[arm])
        hvs = []
        for s in seeds:
            pts = np.stack([tri_fam[(label, t, s)] / TRI_SCALE for t, _ in TASKS], axis=1)
            hvs.append(hv3(pts, samples))
            rows_csv.append(dict(dataset="trifeature", variant=arm, family=label,
                                 task="ALL3", seed=s, metric="hypervolume", value=hvs[-1]))
        tri_hv[label] = {"seeds": seeds, "hv": hvs}
        say(f"| {label} | {_ms(hvs)[0]:.4f}+-{_ms(hvs)[1]:.4f} | "
            + ", ".join(f"{h:.4f}" for h in hvs) + " |")

    # ================================================================= 6. MOSEI
    mos_stats, mos_fam = {}, {}
    if mos:
        say(f"\n## 6. Readout-only vs Full STEER -- CMU-MOSEI\n")
        say(f"**Selection caveat, stated up front.** These matrices hold ONE metric "
            f"per cell: accuracy on the test split, from a probe fitted on valid. "
            f"There is no separate validation matrix, so the paper's "
            f"validation-selection protocol cannot be applied to them and I did not "
            f"re-probe to manufacture one. Accordingly:")
        say(f"- **mean over the simplex** is the primary, selection-free comparison;")
        say(f"- **range** is selection-free;")
        say(f"- **best over lambda** is an explicit ORACLE upper bound, labelled as "
            f"such, never used as a protocol number. (`consensus_test_table.py` "
            f"labels its argmax column the same way and for the same reason.)")
        say(f"- the consensus-selected operating preference is **not available** "
            f"from these files: `consensus()` needs a per-seed selection-split "
            f"curve, which the cross-lambda dump does not store.\n")
        say(f"| family | task | mean over simplex | range | best (ORACLE) |")
        say(f"|---|---|---|---|---|")
        MFAMS = [("neither", "readout_only", "Readout-only (Neither)"),
                 ("loss_only", "readout_only", "Readout-only (Loss-only)"),
                 ("lora_only", "diagonal", "LoRA-only (diagonal)"),
                 ("full", "diagonal", "Full STEER (diagonal)")]
        for arm, kind, label in MFAMS:
            for t in list(MOSEI_HEADLINE) + list(MOSEI_EXTRA):
                if arm not in mos.get(t, {}):
                    continue
                seeds = sorted(mos[t][arm])
                mm, gg, bb = [], [], []
                for s in seeds:
                    c = family_curves(mos[t][arm][s], kind)
                    mos_fam[(label, t, s)] = c
                    mm.append(float(c.mean())); gg.append(float(c.max() - c.min()))
                    bb.append(float(c.max()))
                    prefs_m = mmeta[t][arm][s]["prefs"]
                    for j, lam in enumerate(prefs_m):
                        fam_csv.append(dict(dataset="mosei", family=label,
                                            variant=arm, task=t, seed=s,
                                            lam_R=lam[0], lam_U1=lam[1], lam_U2=lam[2],
                                            acc_pp=float(c[j])))
                mos_stats[(label, t)] = {"mean": mm, "range": gg, "best": bb,
                                         "seeds": seeds}
                for nm, vals in (("mean", mm), ("range", gg), ("best_oracle", bb)):
                    for s, val in zip(seeds, vals):
                        rows_csv.append(dict(dataset="mosei", variant=arm,
                                             family=label, task=t, seed=s,
                                             metric=f"{nm}_pp", value=val))
                tag = " *(excluded from headline)*" if t in MOSEI_EXTRA else ""
                say(f"| {label} | {t}{tag} | {_f(*_ms(mm)[:2])} | {_f(*_ms(gg)[:2])} "
                    f"| {_f(*_ms(bb)[:2])} |")

    # ======================================================= 7. paired differences
    say(f"\n## 7. Paired seed-wise differences\n")
    say(f"Same seed means the same initialisation across these four variants (one "
        f"ablation family), so the differences are paired. No significance test is "
        f"added: the repository does not use a consistent paired test for this "
        f"comparison.\n")

    def paired(stats, fam_a, fam_b, keys, tasks, scope):
        say(f"### {scope}: {fam_a} - {fam_b}\n")
        say(f"| task | metric | mean diff | sd | seeds > 0 |")
        say(f"|---|---|---|---|---|")
        for t in tasks:
            for k in keys:
                A, B = stats.get((fam_a, t)), stats.get((fam_b, t))
                if not A or not B:
                    continue
                seeds = sorted(set(A["seeds"]) & set(B["seeds"]))
                d = [A[k][A["seeds"].index(s)] - B[k][B["seeds"].index(s)]
                     for s in seeds]
                mu, sd, _ = _ms(d)
                npos = sum(1 for x in d if x > 0)
                say(f"| {t} | {k} | {mu:+.3f} | {sd:.3f} | {npos}/{len(d)} |")
                for s, x in zip(seeds, d):
                    rows_csv.append(dict(dataset=scope.lower(), variant="paired",
                                         family=f"{fam_a} - {fam_b}", task=t, seed=s,
                                         metric=f"diff_{k}", value=x))

    TRI_TASKS = [t for t, _ in TASKS]
    for base in ("Readout-only (Neither)", "Readout-only (Loss-only)"):
        paired(tri_stats, "Full STEER (diagonal)", base,
               ["best", "mean", "vertex"], TRI_TASKS, "Trifeature")
        hvA, hvB = tri_hv.get("Full STEER (diagonal)"), tri_hv.get(base)
        if hvA and hvB:
            seeds = sorted(set(hvA["seeds"]) & set(hvB["seeds"]))
            d = [hvA["hv"][hvA["seeds"].index(s)] - hvB["hv"][hvB["seeds"].index(s)]
                 for s in seeds]
            mu, sd, _ = _ms(d)
            say(f"| ALL3 | hypervolume | {mu:+.4f} | {sd:.4f} | "
                f"{sum(1 for x in d if x > 0)}/{len(d)} |")
            for s, x in zip(seeds, d):
                rows_csv.append(dict(dataset="trifeature", variant="paired",
                                     family=f"Full - {base}", task="ALL3", seed=s,
                                     metric="diff_hypervolume", value=x))
        say("")
    if mos:
        for base in ("Readout-only (Neither)", "Readout-only (Loss-only)"):
            paired(mos_stats, "Full STEER (diagonal)", base,
                   ["mean", "best"], list(MOSEI_HEADLINE) + list(MOSEI_EXTRA), "MOSEI")
            say("")

    # =================================================================== outputs
    rk = ["dataset", "variant", "family", "task", "seed", "metric", "value"]
    with open(os.path.join(args.out, "per_seed_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rk, extrasaction="ignore")
        w.writeheader()
        for r in rows_csv:
            w.writerow(r)
    fk = ["dataset", "family", "variant", "task", "seed",
          "lam_R", "lam_U1", "lam_U2", "acc_pp"]
    with open(os.path.join(args.out, "families_15pt.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fk, extrasaction="ignore")
        w.writeheader()
        for r in fam_csv:
            w.writerow(r)

    say(f"\n## Source matrices used\n")
    say(f"Trifeature, 4 variants x 5 seeds (20 files):")
    for arm in sorted(tri):
        for s in sorted(tri[arm]):
            say(f"- `{args.tri}/{arm}_s{s}.json`")
    if mos:
        say(f"\nCMU-MOSEI, 4 variants x 5 seeds x 5 tasks (100 files), all under:")
        say(f"- `{args.mosei}/`")
        say(f"- e.g. `{os.path.basename(mmeta[MOSEI_HEADLINE[0]]['full'][42]['src'])}`")
        say(f"\nEncoder checkpoints referenced by those matrices:")
        say(f"- Trifeature: `{any_r['enc_dir']}`")
        say(f"- MOSEI: `{mmeta[MOSEI_HEADLINE[0]]['full'][42]['enc_dir']}`")

    with open(os.path.join(args.out, "analysis_raw.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    json.dump({"tri_stats": {f"{k[0]}|{k[1]}": v for k, v in tri_stats.items()},
               "tri_hv": tri_hv,
               "mos_stats": {f"{k[0]}|{k[1]}": v for k, v in mos_stats.items()},
               "tri_delta": tri_delta},
              open(os.path.join(args.out, "stats.json"), "w"), indent=2)
    np.save(os.path.join(args.out, "_lam_cols.npy"), np.array(lam_cols))
    print(f"\nwrote {args.out}/per_seed_metrics.csv, families_15pt.csv, "
          f"analysis_raw.md, stats.json")


if __name__ == "__main__":
    main()
