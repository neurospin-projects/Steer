"""Exp20 analysis: does the U1 uniqueness penalty (CLUB, weight X) suppress deformation?

Arms (seeds 42-44), U1 CLUB weight X in {0, 0.5, 1, 1.5}; X = 0.5 is the existing reference (Exp08 fixed models,
Exp14 9,600-pair B_all), re-probed with the same Exp20 protocol so every arm has the u1-head read-out:
    fixed U1   exp20_fixed_club<X>_U1_s* | X = 0.5: exp08_fixed_U1_s*   (best checkpoint; NOTE: at lambda = U1 the R head
               is untrained, so here CLUB decorrelates u1 from a RANDOM projection of h -- Exp17b audit)
    fixed C    exp20_fixed_club<X>_C_s*  | exp08_fixed_C_s*             (best; R head trained -> CLUB removes shape)
    cond       exp20_cond_d9600club<X>_s* | exp14_cond_d9600_s*          (cwes; B_all, PaLoRA, 9,600 pairs, 200 epochs)
Measures (held-out 3000 and test 200): U1 at encoder h (k = 1 / 25 / full) and at the u1 head alone (full, k = 1),
head - encoder gap, R (k = 1, full), U2; conditional arm: U1 and U2 preference responses (vertex - C, full) and R k = 1
at lambda = R; training logs: the raw CLUB_U1 estimate (validation, last epoch) and L_U1.

DECISION RULE (fixed 2026-12-13, before any Exp20 run; held-out; X = 0 vs X = 0.5):
  SUPPRESSES  iff in the fixed C OR the conditional arm, U1 at encoder or u1 head (full) rises by >= +3.0 with CI > 0
              at X = 0, OR the u1-head - encoder gap shrinks by >= 3.0 points (CI > 0);
              -> next: replace independence with a shape-conditional uniqueness term (not the generator).
  NO EFFECT   iff all those differences are < +2.0 -> next controlled target: the deformation generator.
  otherwise   PARTIAL (report; dose-response over 0 / 0.5 / 1 / 1.5 decides the reading).
Also reported: the dose-response slope of U1 over X (Spearman over seed-level means) and the R / U2 cost of X = 0.

    python3 steer_v2/exp20_club_strength/analyze_club.py --probes <exp20 probes> --ckpts <checkpoints> --out <dir>
"""
import argparse
import glob
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference")]
from analyze_budget import stats, fmt_abs, paired, fmt_eff   # noqa: E402
from common import PREFS, lam_key                             # noqa: E402

XS = [0.0, 0.5, 1.0, 1.5]
REF = {"fixed_U1": "exp08_fixed_U1_s", "fixed_C": "exp08_fixed_C_s", "cond": "exp14_cond_d9600_s"}
NEW = {"fixed_U1": "exp20_fixed_club{}_U1_s", "fixed_C": "exp20_fixed_club{}_C_s", "cond": "exp20_cond_d9600club{}_s"}
WHICH = {"fixed_U1": "best", "fixed_C": "best", "cond": "cwes"}
OWN = {"fixed_U1": "U1", "fixed_C": "C", "cond": "U1"}
B = 4000


def prefix(arm, x):
    return REF[arm] if x == 0.5 else NEW[arm].format(f"{x:g}")


def unpaired(A, Bm, rng):
    if A is None or Bm is None:
        return None
    dr = A.columns.intersection(Bm.columns)
    a, b = A[dr].values, Bm[dr].values
    ia = rng.integers(0, a.shape[0], (B, a.shape[0])); ib = rng.integers(0, b.shape[0], (B, b.shape[0]))
    di = rng.integers(0, len(dr), (B, len(dr)))
    v = np.array([a[ia[i]][:, di[i]].mean() - b[ib[i]][:, di[i]].mean() for i in range(B)])
    lo, hi = np.percentile(v, [2.5, 97.5])
    return dict(mean=float(a.mean() - b.mean()), lo=float(lo), hi=float(hi))


def efmt(e):
    return "–" if e is None else f"{e['mean']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in a.probes:
        for f in glob.glob(os.path.join(p, "*", "probes.json")):
            rows += json.load(open(f))
    D = pd.DataFrame(rows)
    D["readout"] = D["readout"].fillna("enc"); D["draw"] = D["draw"].fillna(-1).astype(int)
    D["probe_train"] = D.get("probe_train", pd.Series(["orig"] * len(D))).fillna("orig")
    D = D[D.probe_train == "orig"]
    rng = np.random.default_rng(0)

    def M(arm, x, ro, fac, k, split, lam=None):
        pre = prefix(arm, x)
        q = D[D.tag.map(lambda t: t.startswith(pre) and t[len(pre):].isdigit()) & (D.which == WHICH[arm]) & (D.readout == ro) & (D.factor == fac) & (D.k == k)]
        if ro == "enc":
            q = q[q.rep == {"U1": "m1", "R": "m1", "U2": "m2"}[fac]]
        q = q[q.lam == lam_key(PREFS[lam or OWN[arm]])]
        return None if len(q) == 0 else q.pivot_table(index="seed", columns="draw", values=split, aggfunc="mean") * 100

    cols = [("enc", "U1", 1), ("enc", "U1", 25), ("enc", "U1", 0), ("u1", "U1", 1), ("u1", "U1", 0), ("enc", "R", 1), ("enc", "R", 0), ("enc", "U2", 0)]
    L = ["# EXP20 tables — strength of the U1 CLUB (uniqueness) penalty: X = 0 / 0.5 (reference) / 1 / 1.5", "",
         "Encoder h at each model's own preference (fixed: U1 or C; conditional: the U1 vertex for U1, R vertex for R, U2 vertex for U2) "
         "and the u1 head alone (256-d). Cells: mean (s = seed sd, d = draw sd). Held-out 3000 decides; small test 200 reported.", ""]
    J = {}
    for split, title in (("heldout", "held-out 3000"), ("test", "small test 200")):
        L += [f"## Accuracy ({title})", "", "| arm | X | " + " | ".join(f"{'u1 head' if ro == 'u1' else 'h'} {f} {'all' if k == 0 else f'k={k}'}" for ro, f, k in cols) + " | u1 head − h (U1 all) |",
              "|---|---|" + "---|" * (len(cols) + 1)]
        for arm in ("fixed_U1", "fixed_C", "cond"):
            for x in XS:
                cells = []
                for ro, f, k in cols:
                    lam = None if arm != "cond" else {"U1": "U1", "R": "R", "U2": "U2"}[f]
                    cells.append(fmt_abs(stats(M(arm, x, ro, f, k, split, lam))))
                h, e = M(arm, x, "u1", "U1", 0, split), M(arm, x, "enc", "U1", 0, split)
                g = None if h is None or e is None else (h.mean(1) - e.mean(1))
                cells.append("–" if g is None else f"{g.mean():+.1f} (s {g.std(ddof=1) if len(g) > 1 else 0:.1f})")
                if any(c != "–" for c in cells):
                    L.append(f"| {arm} | {x:g} | " + " | ".join(cells) + " |")
        L += ["", f"## X = 0 − X = 0.5 ({title})", "", "| arm | h U1 all | u1 head U1 all | u1 head U1 k=1 | gap change (u1 head − h) | h R k=1 | h R all | h U2 all |", "|---|---|---|---|---|---|---|---|"]
        for arm in ("fixed_U1", "fixed_C", "cond"):
            lamU = None if arm != "cond" else "U1"
            e1 = unpaired(M(arm, 0.0, "enc", "U1", 0, split, lamU), M(arm, 0.5, "enc", "U1", 0, split, lamU), rng)
            e2 = unpaired(M(arm, 0.0, "u1", "U1", 0, split, lamU), M(arm, 0.5, "u1", "U1", 0, split, lamU), rng)
            e3 = unpaired(M(arm, 0.0, "u1", "U1", 1, split, lamU), M(arm, 0.5, "u1", "U1", 1, split, lamU), rng)
            g0 = [M(arm, x, "u1", "U1", 0, split, lamU) for x in (0.0, 0.5)]; h0 = [M(arm, x, "enc", "U1", 0, split, lamU) for x in (0.0, 0.5)]
            eg = None
            if all(v is not None for v in g0 + h0):
                d0, d5 = (g0[0].mean(1) - h0[0].mean(1)), (g0[1].mean(1) - h0[1].mean(1))
                bs = [rng.choice(d0.values, len(d0)).mean() - rng.choice(d5.values, len(d5)).mean() for _ in range(B)]
                eg = dict(mean=float(d0.mean() - d5.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
            lamR, lamU2 = (None, None) if arm != "cond" else ("R", "U2")
            e4 = unpaired(M(arm, 0.0, "enc", "R", 1, split, lamR), M(arm, 0.5, "enc", "R", 1, split, lamR), rng)
            e5 = unpaired(M(arm, 0.0, "enc", "R", 0, split, lamR), M(arm, 0.5, "enc", "R", 0, split, lamR), rng)
            e6 = unpaired(M(arm, 0.0, "enc", "U2", 0, split, lamU2), M(arm, 0.5, "enc", "U2", 0, split, lamU2), rng)
            J[f"{split}|{arm}"] = dict(h=e1, u1=e2, u1k1=e3, gap=eg, Rk1=e4, R=e5, U2=e6)
            L.append(f"| {arm} | {efmt(e1)} | {efmt(e2)} | {efmt(e3)} | {efmt(eg)} | {efmt(e4)} | {efmt(e5)} | {efmt(e6)} |")
        L += ["", f"## Dose-response over X = 0 / 0.5 / 1 / 1.5 ({title}; Spearman of seed-level U1 vs X)", "", "| arm | h U1 all | u1 head U1 all |", "|---|---|---|"]
        for arm in ("fixed_U1", "fixed_C", "cond"):
            cells = []
            for ro in ("enc", "u1"):
                xs, ys = [], []
                for x in XS:
                    v = M(arm, x, ro, "U1", 0, split, None if arm != "cond" else "U1")
                    if v is not None:
                        xs += [x] * len(v); ys += list(v.mean(1))
                cells.append("–" if len(set(xs)) < 3 else "rho {:+.2f} (p {:.3f}, n {})".format(*spearmanr(xs, ys), len(xs)))
            L.append(f"| {arm} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Conditional arm: preference responses at cwes (held-out; vertex − C, full, paired over seeds)", "", "| X | U1 response | U2 response | R k=1 at λ = R |", "|---|---|---|---|"]
    for x in XS:
        r1 = paired(M("cond", x, "enc", "U1", 0, "heldout", "U1"), M("cond", x, "enc", "U1", 0, "heldout", "C"), rng)
        r2 = paired(M("cond", x, "enc", "U2", 0, "heldout", "U2"), M("cond", x, "enc", "U2", 0, "heldout", "C"), rng)
        L.append(f"| {x:g} | {fmt_eff(r1) if r1 else '–'} | {fmt_eff(r2) if r2 else '–'} | {fmt_abs(stats(M('cond', x, 'enc', 'R', 1, 'heldout', 'R')))} |")
    L += ["", "## Raw CLUB_U1 estimate and L_U1 at the last epoch (validation; the critic is trained at every X)", "", "| arm | X | CLUB_U1 (by seed) | L_U1 (by seed) |", "|---|---|---|---|"]
    for arm in ("fixed_U1", "fixed_C", "cond"):
        for x in XS:
            cl, lu = [], []
            for s in (42, 43, 44):
                p = os.path.join(a.ckpts, prefix(arm, x) + str(s), "train_log.json")
                if os.path.exists(p):
                    lg = json.load(open(p))[-1]["val"]
                    cl.append(lg.get("CLUB_U1")); lu.append(lg.get("L_U1"))
            if lu:
                L.append(f"| {arm} | {x:g} | {', '.join('n/a' if c is None else f'{c:+.3f}' for c in cl)} | {', '.join(f'{v:.3f}' for v in lu)} |")
    # decision
    L += ["", "# Decision (prespecified)", ""]
    hits, small = [], True
    for arm in ("fixed_C", "cond"):
        r = J.get(f"heldout|{arm}", {})
        for k in ("h", "u1", "gap"):
            e = r.get(k)
            if e is None:
                continue
            if e["mean"] >= 3 and e["lo"] > 0:
                hits.append(f"{arm} {k} {efmt(e)}")
            if e["mean"] >= 2:
                small = False
    if not any(v is not None for arm in ("fixed_C", "cond") for v in J.get(f"heldout|{arm}", {}).values()):
        L.append("incomplete — no decision")
    else:
        v = ("SUPPRESSES: the U1 uniqueness penalty suppresses deformation -> next: shape-conditional uniqueness, not the generator"
             if hits else "NO EFFECT -> next controlled target: the deformation generator" if small else "PARTIAL (read the dose-response)")
        L += [f"- qualifying effects: {hits if hits else 'none'}", f"- **{v}**"]
    open(out / "EXP20_tables_U1_CLUB_strength_heldout_and_test.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L[-4:])); print("->", out)


if __name__ == "__main__":
    main()
