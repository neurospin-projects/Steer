"""Exp11 follow-up (no training, no new probes): does the strong shape (R) information already in B_all's trained
adapter-free backbone limit measurable R steering?

Reads the Exp11 B_all best-checkpoint probes (probe.py --exp exp11; identical label draws 42-51 for k = 1 and 25,
C chosen on validation, held-out 3000 and small test 200). Preferences: adapters disabled (`adapter_off`, all adapter
coefficients 0), the R / U1 / U2 vertices, the centroid and the R-U1 / R-U2 / U1-U2 path points.
Note: M1's coefficients are (lam_R, lam_U1), so for M1 the U2 vertex IS the adapter-off network (both (0, 0)); likewise
M2 at the U1 vertex. Encoder output h and the fixed fused heads are reported separately; the fused heads were not
probed with adapters off (probe.py probes `none` at the named and path preferences only). A (final-layer LoRA, Exp10a
PaLoRA runs) is shown as context. The adapter-free network is a TRAINED shared representation (its base weights are
trained under every preference), not a random baseline.

    python3 steer_v2/exp11_adapter_placement/analyze_r_backbone.py --probes <exp11 probes> <exp10a probes> --out <dir>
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
from analyze_budget import stats, paired, fmt_abs, fmt_eff     # noqa: E402
from common import PREFS, PATHS, TS, lam_key                   # noqa: E402

ENC = {"R": ("m1", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}
PTS = ["adapter_off", "R", "U1", "U2", "C"]
KS = [(1, "k=1"), (25, "k=25"), (0, "all")]
FAMS = {"B_all": "exp11_cond_B_all_s", "A": "exp10a_cond_palora_s"}
SPLITS = [("heldout", "Held-out test set (3000 records)"), ("test", "Small test set (200 records) — confirmation")]


def key(p):
    return p if p == "adapter_off" else lam_key(PREFS[p] if isinstance(p, str) else p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for p in a.probes:
        for f in glob.glob(os.path.join(p, "*_best", "probes.json")):
            rows += json.load(open(f))
    d = pd.DataFrame(rows)
    d["readout"] = d["readout"].fillna("enc")
    d["draw"] = d["draw"].fillna(-1).astype(int)
    d["fam"] = d.tag.map(lambda t: next((f for f, pre in FAMS.items() if t.startswith(pre) and t[len(pre):].isdigit()), None))
    d = d[d.fam.notna() & (d.which == "best")]
    rng = np.random.default_rng(0)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def M(fam, level, p, f, k, split):
        rep, ff = ENC[f] if level == "enc" else ("z", f)
        q = d[(d.fam == fam) & (d.readout == level) & (d.lam == key(p)) & (d.rep == rep) & (d.factor == ff) & (d.k == k)]
        return None if len(q) == 0 else q.pivot_table(index="seed", columns="draw", values=split, aggfunc="mean") * 100

    L = ["# EXP11 follow-up — R accessibility in B_all: trained adapter-free backbone vs preference conditioning", "",
         "No retraining, no new probes: Exp11 B_all best-checkpoint probes (identical label draws 42-51, validation-selected C). "
         "Cells: mean (s = seed sd, d = draw sd); effects paired on (seed, draw), Δ [95% CI] seeds>0. For M1 the U2 vertex is "
         "identical to adapters disabled (coefficients (0, 0)). A = final-layer LoRA (context).", ""]
    J = {}
    for split, title in SPLITS:
        L += [f"# {title}", ""]
        for level, lname in (("enc", "encoder output h"), ("none", "fused heads (768-d; no adapter-off probe)")):
            for fam in ("B_all", "A"):
                pts = PTS if level == "enc" else PTS[1:]
                L += [f"## {fam} — absolute accuracy, {lname}", "",
                      "| preference | " + " | ".join(f"{f} {kn}" for f in ("R", "U1", "U2") for _, kn in KS) + " |", "|---|" + "---|" * 9]
                for p in pts:
                    L.append(f"| {p} | " + " | ".join(fmt_abs(stats(M(fam, level, p, f, k, split))) for f in ("R", "U1", "U2") for k, _ in KS) + " |")
                L.append("")
                for ref in (["C", "adapter_off"] if level == "enc" else ["C"]):
                    L += [f"## {fam} — vertex − {ref}, {lname}", "",
                          "| vertex | " + " | ".join(f"Δ{f} {kn}" for f in ("R", "U1", "U2") for _, kn in KS) + " |", "|---|" + "---|" * 9]
                    for v in ("R", "U1", "U2") + (("C",) if ref == "adapter_off" else ()):
                        cells = []
                        for f in ("R", "U1", "U2"):
                            for k, kn in KS:
                                e = paired(M(fam, level, v, f, k, split), M(fam, level, ref, f, k, split), rng)
                                J[f"{split}|{level}|{fam}|{v}-{ref}|{f}|{kn}"] = e
                                cells.append(f"**{fmt_eff(e)}**" if f == v else fmt_eff(e))
                        L.append(f"| {v} | " + " | ".join(cells) + " |")
                    L.append("")
                # paths
                L += [f"## {fam} — preference paths, {lname} (mean over seeds; per-seed Spearman ρ in brackets)", "",
                      "| path | factor | budget | t = 0 → 1 | ρ per seed |", "|---|---|---|---|---|"]
                from scipy.stats import spearmanr
                for path in PATHS:
                    for f in ("R", "U1", "U2"):
                        for k, kn in KS:
                            cols = [M(fam, level, tuple(lam), f, k, split) for lam in PATHS[path]]
                            if any(c is None for c in cols):
                                continue
                            C = pd.concat([c.mean(axis=1).rename(t) for c, t in zip(cols, TS)], axis=1)
                            rho = [spearmanr(TS, C.loc[s].values)[0] for s in C.index]
                            L.append(f"| {path} | {f} | {kn} | " + " → ".join(f"{x:.1f}" for x in C.mean().values) + " | "
                                     + ", ".join("nan" if np.isnan(r) else f"{r:+.2f}" for r in rho) + " |")
                L.append("")
    # summary block for the questions
    H = lambda k_: J.get(k_)                                                  # noqa: E731
    L += ["# Summary for the questions (held-out, encoder h, B_all)", ""]
    for kn in ("k=1", "k=25", "all"):
        e1, e2 = H(f"heldout|enc|B_all|R-C|R|{kn}"), H(f"heldout|enc|B_all|R-adapter_off|R|{kn}")
        L.append(f"- R {kn}: R vertex − centroid {fmt_eff(e1)}; R vertex − adapters off {fmt_eff(e2)}")
    open(out / "EXP11_r_accessibility_trained_backbone_vs_conditioning_heldout_and_test.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L[-5:])); print("->", out)


if __name__ == "__main__":
    main()
