"""Exp11c: training-matched references for the 200-epoch conv-adapter models.

All 200-epoch families are probed at the component-wise early-stopping checkpoint (cwes; validation only; each arm
tracks the losses it trains), seeds 42-44, 512/256, Exp10a path protocol:
    B_all_e200   exp11_cond_B_all_e200_s*    conditional, conv1-5 adapters (PaLoRA schedule)       -> at lambda = U2
    B_late_e200  exp11_cond_B_late_e200_s*   conditional, conv4-5 adapters                         -> at lambda = U2
    U2spec_e200  exp11_fixed_e200_U2_s*      fixed-preference U2 specialist, 200 epochs
    off_e200     exp11_off_e200_s*           preference-independent STEER, 200 epochs
    U2spec_100 / off_100   exp08 fixed U2 / off (100 epochs, best), for the size of the 100 -> 200 gain
Both test sets; encoder h (primary) and fused heads; full supervision, k = 25, k = 1.

PRESPECIFIED (2026-12-12, before any reference run): a conditional model is "above the specialist" on U2 iff
U2 accuracy at lambda = U2 (encoder h, full supervision, held-out) minus U2spec_e200 has a 95 % CI above 0 AND is
positive on the small test; "above preference-off" likewise against off_e200. Differences are unpaired over training
seeds and matched over label draws.

    python3 steer_v2/exp11_adapter_placement/analyze_matched.py --probes <exp09 20261127> <exp11 e200 probes> <exp11c probes> --out <dir>
"""
import argparse
import glob
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp08_steer_preference"))
from analyze_budget import stats, fmt_abs                      # noqa: E402
from common import PREFS, lam_key                              # noqa: E402

FAMS = {"B_all_e200": ("exp11_cond_B_all_e200_s", "cwes", "cond"), "B_late_e200": ("exp11_cond_B_late_e200_s", "cwes", "cond"),
        "U2spec_e200": ("exp11_fixed_e200_U2_s", "cwes", "fixed"), "off_e200": ("exp11_off_e200_s", "cwes", "off"),
        "U2spec_100": ("exp08_fixed_U2_s", "best", "fixed"), "off_100": ("exp08_off_s", "best", "off")}
ENC = {"R": ("m1", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}
MET = [("U2", 0), ("U2", 25), ("U2", 1), ("R", 0), ("U1", 0)]
SPLITS = [("heldout", "Held-out test set (3000) — decision set"), ("test", "Small test set (200) — confirmation")]
B = 4000


def kl(k):
    return "all" if k == 0 else f"k={k}"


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
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for p in a.probes:
        for f in glob.glob(os.path.join(p, "*", "probes.json")):
            rows += json.load(open(f))
    d = pd.DataFrame(rows)
    d["readout"] = d["readout"].fillna("enc")
    d["draw"] = d["draw"].fillna(-1).astype(int)

    def fam(t, w):
        for f, (pre, which, _) in FAMS.items():
            if t.startswith(pre) and t[len(pre):].isdigit() and w == which:
                return f
        return None
    d["fam"] = [fam(t, w) for t, w in zip(d.tag, d.which)]
    d = d[d.fam.notna() & (d.latent_dim.astype(int) == 512)]
    rng = np.random.default_rng(0)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def M(f_, level, lam, factor, k, split):
        kind = FAMS[f_][2]
        q = d[(d.fam == f_) & (d.readout == level)]
        if kind == "cond":
            q = q[q.lam == lam_key(PREFS[lam])]
        elif kind == "off":
            q = q[q.lam == ("none" if level == "enc" else lam_key(PREFS["C"]))]
        rep, ff = ENC[factor] if level == "enc" else ("z", factor)
        q = q[(q.rep == rep) & (q.factor == ff) & (q.k == k)]
        return None if len(q) == 0 else q.pivot_table(index="seed", columns="draw", values=split, aggfunc="mean") * 100

    L = ["# EXP11c tables — training-matched references for the 200-epoch conv-adapter models", "",
         "Conditional models at λ = U2 (U2 rows) / λ = C (R, U1 rows); fixed U2 at its own preference; preference-off has no λ. "
         "e200 = 200 epochs, component-wise early-stopping checkpoint; _100 = Exp08 100-epoch models. Unpaired over seeds, matched draws.", ""]
    J = {}
    for split, title in SPLITS:
        L += [f"# {title}", ""]
        for level, lname in (("enc", "encoder output h"), ("none", "fused heads (768-d)")):
            L += [f"## Absolute accuracy — {lname}", "", "| model | " + " | ".join(f"{f} {kl(k)}" for f, k in MET) + " |", "|---|" + "---|" * len(MET)]
            for f_ in FAMS:
                cells = [fmt_abs(stats(M(f_, level, "U2" if f == "U2" else "C", f, k, split))) for f, k in MET]
                L.append(f"| {f_} | " + " | ".join(cells) + " |")
            L += ["", f"## Differences — {lname}", "", "| comparison | " + " | ".join(f"{f} {kl(k)}" for f, k in MET) + " |", "|---|" + "---|" * len(MET)]
            for x, y in (("B_all_e200", "U2spec_e200"), ("B_late_e200", "U2spec_e200"), ("B_all_e200", "off_e200"), ("B_late_e200", "off_e200"),
                         ("U2spec_e200", "U2spec_100"), ("off_e200", "off_100"), ("U2spec_e200", "off_e200")):
                cells = []
                for f, k in MET:
                    lam = "U2" if f == "U2" else "C"
                    e = unpaired(M(x, level, lam, f, k, split), M(y, level, lam, f, k, split), rng)
                    J[f"{split}|{level}|{x}-{y}|{f}|{kl(k)}"] = e
                    cells.append(efmt(e))
                L.append(f"| {x} − {y} | " + " | ".join(cells) + " |")
            L.append("")
    L += ["# Decision (prespecified; U2 at λ = U2, encoder h, full supervision)", ""]
    for x in ("B_all_e200", "B_late_e200"):
        for y, nm in (("U2spec_e200", "the training-matched U2 specialist"), ("off_e200", "training-matched preference-off STEER")):
            h, t = J.get(f"heldout|enc|{x}-{y}|U2|all"), J.get(f"test|enc|{x}-{y}|U2|all")
            if h is None or t is None:
                L.append(f"- {x} vs {nm}: incomplete"); continue
            ok = h["lo"] > 0 and t["mean"] > 0
            L.append(f"- {x} vs {nm}: {efmt(h)} (small test {efmt(t)}) → **{'ABOVE' if ok else 'not above'}**")
    open(out / "EXP11c_tables_training_matched_references_heldout_and_test.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L[-6:])); print("->", out)


if __name__ == "__main__":
    main()
