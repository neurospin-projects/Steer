"""Exp13 analysis: does shape-weighted negative sampling make the U1 objective specialise deformation in fixed models?

Families (512/256, fixed-preference arm, best checkpoint, seeds 42-44, M1 encoder at the model's own preference):
    U1_orig  exp08_fixed_U1_s*                 original U1 loss (instance-discrimination NT-Xent), lambda = U1
    C_orig   exp08_fixed_C_s*                  original loss, centroid
    U1_shape exp13_fixed_shapeneg_U1_s*        shape-weighted NT-Xent (negatives weighted by label-free CLIP shape similarity)
    C_shape  exp13_fixed_shapeneg_C_s*         shape-weighted NT-Xent, centroid
The original-loss models are the Exp08 runs (identical code path, data order and budget; train.py --u1-loss ntxent is the
default), probed with the same Exp09 protocol (20261127 re-probe). Encoder h (primary) and fused heads; both test sets.
Diagnostics from diagnose_u1.py (same held-out images): U1 / R clustering margins, nearest-neighbour U1 share,
nuisance R^2, augmentation robustness, U1 confusion matrices; training logs: where the negative weight fell.

DECISION RULE (fixed before any Exp13 result; held-out, encoder h, full supervision; small test confirms):
  (a) U1 ACCESSIBILITY improves iff U1_shape - U1_orig on U1 >= +2.0 points, CI > 0, and positive on the small test;
  (b) U1 SPECIALISATION appears iff U1_shape - C_shape on U1 >= +2.0 points with CI > 0 (under the original loss this
      gap is about -2), i.e. fixed U1 training finally beats centroid training;
  (c) the gain is DEFORMATION-SPECIFIC iff the U1 clustering margin rises while no nuisance R^2 (rotation, scale,
      position, deformation position c) rises by more than 0.05;
  (d) R cost = R(U1_shape) - R(U1_orig) and R(C_shape) - R(C_orig), full and k = 25, reported (flag if < -5).
  If (b) holds -> recommend a conditional B_all experiment with this loss; otherwise identify the next loss change.

    python3 steer_v2/exp13_u1_hard_negatives/analyze_hardneg.py --probes <exp09 20261127_probes> <exp13 probes> --diag <exp13 diagnosis dir> --ckpts <ckpts> --out <dir>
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

FAMS = {"U1_orig": "exp08_fixed_U1_s", "C_orig": "exp08_fixed_C_s", "U1_shape": "exp13_fixed_shapeneg_U1_s", "C_shape": "exp13_fixed_shapeneg_C_s"}
CKPT = {"U1_orig": "exp08_fixed_U1_s{}", "C_orig": "exp08_fixed_C_s{}", "U1_shape": "exp13_fixed_shapeneg_U1_s{}", "C_shape": "exp13_fixed_shapeneg_C_s{}"}
DIAG = {"U1_orig": "fixed_U1", "C_orig": "fixed_C", "U1_shape": "U1_shape", "C_shape": "C_shape"}
ENC = {"R": ("m1", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}
MET = [("U1", 0), ("U1", 25), ("U1", 1), ("R", 0), ("R", 25), ("R", 1), ("U2", 0)]
SPLITS = [("heldout", "Held-out test set (3000) — decision set"), ("test", "Small test set (200) — confirmation")]
B = 4000
NAMES = ["narrow bulge", "narrow dent", "two bulges", "two dents", "bulge + dent", "local ripple", "skewed bulge", "flat truncation", "3-4 lobes", "fine ripple"]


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
    ap.add_argument("--diag", default=None)
    ap.add_argument("--ckpts", default=None)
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
    d = d[d.fam.notna() & (d.which == "best") & (d.latent_dim.astype(int) == 512)]
    rng = np.random.default_rng(0)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def M(fam, level, f, k, split):
        rep, ff = ENC[f] if level == "enc" else ("z", f)
        q = d[(d.fam == fam) & (d.readout == level) & (d.rep == rep) & (d.factor == ff) & (d.k == k)]
        if level == "none":
            q = q[q.readout == "none"]
        return None if len(q) == 0 else q.pivot_table(index="seed", columns="draw", values=split, aggfunc="mean") * 100

    L = ["# EXP13 tables — shape-weighted negatives for the U1 objective, fixed-preference models", "",
         "orig = Exp08 fixed models (original U1 NT-Xent); shape = shape-weighted NT-Xent (Exp13). Cells: mean (s = seed sd, d = draw sd). "
         "Differences unpaired over seeds, matched label draws, 95 % bootstrap CI.", ""]
    J = {}
    for split, title in SPLITS:
        L += [f"# {title}", ""]
        for level, lname in (("enc", "M1 / M2 encoder output h"), ("none", "fused heads (768-d)")):
            L += [f"## Absolute accuracy — {lname}", "", "| model | " + " | ".join(f"{f} {kl(k)}" for f, k in MET) + " |", "|---|" + "---|" * len(MET)]
            for fam in FAMS:
                L.append(f"| {fam} | " + " | ".join(fmt_abs(stats(M(fam, level, f, k, split))) for f, k in MET) + " |")
            L += ["", f"## Comparisons — {lname}", "", "| comparison | " + " | ".join(f"{f} {kl(k)}" for f, k in MET) + " |", "|---|" + "---|" * len(MET)]
            for x, y, nm in (("U1_shape", "U1_orig", "U1: shape − orig"), ("C_shape", "C_orig", "C: shape − orig"),
                             ("U1_shape", "C_shape", "shape: U1 − C (specialisation)"), ("U1_orig", "C_orig", "orig: U1 − C (specialisation)")):
                cells = []
                for f, k in MET:
                    e = unpaired(M(x, level, f, k, split), M(y, level, f, k, split), rng)
                    J[f"{split}|{level}|{x}-{y}|{f}|{kl(k)}"] = e
                    cells.append(efmt(e))
                L.append(f"| {nm} | " + " | ".join(cells) + " |")
            L.append("")
    # diagnostics from diagnose_u1
    if a.diag and os.path.exists(os.path.join(a.diag, "diagnosis.json")):
        Dg = json.load(open(os.path.join(a.diag, "diagnosis.json")))["models"]
        get = lambda fam, *p: [v for v in (_g(Dg[f"{DIAG[fam]}_s{s}"], p) for s in (42, 43, 44) if f"{DIAG[fam]}_s{s}" in Dg) if v is not None]   # noqa: E731
        mean = lambda v: "–" if not v else f"{np.mean(v):.3f}"                                                     # noqa: E731
        L += ["# Representation diagnostics (held-out, M1 encoder h; diagnose_u1.py)", "",
              "| model | U1 margin | R margin | NN shares U1 | NT-Xent on h | U1 on augmented views | rotation R² | scale R² | x / y R² | deformation c R² (sin) | amplitude R² |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for fam in FAMS:
            L.append(f"| {fam} | {mean(get(fam, 'structure', 'U1_margin'))} | {mean(get(fam, 'structure', 'R_margin'))} | {mean(get(fam, 'instance', 'nn_U1_purity'))} | "
                     f"{mean(get(fam, 'instance', 'ntxent'))} | {mean([x * 100 for x in get(fam, 'probe_U1', 'heldout_aug')])} | {mean(get(fam, 'nuisance_r2', 'nu_rot'))} | "
                     f"{mean(get(fam, 'nuisance_r2', 'nu_s'))} | {mean(get(fam, 'nuisance_r2', 'nu_tx'))} / {mean(get(fam, 'nuisance_r2', 'nu_ty'))} | "
                     f"{mean(get(fam, 'nuisance_r2', 'c_sin'))} | {mean(get(fam, 'nuisance_r2', 'a'))} |")
            J.setdefault("diag", {})[fam] = {k: (np.mean(get(fam, *p)) if get(fam, *p) else None) for k, p in
                                             (("U1_margin", ("structure", "U1_margin")), ("R_margin", ("structure", "R_margin")),
                                              ("rot", ("nuisance_r2", "nu_rot")), ("s", ("nuisance_r2", "nu_s")), ("tx", ("nuisance_r2", "nu_tx")),
                                              ("ty", ("nuisance_r2", "nu_ty")), ("c", ("nuisance_r2", "c_sin")))}
        L += ["", "## U1 per-class accuracy from the full-probe confusion matrices (held-out, encoder h, mean over seeds)", "",
              "| model | " + " | ".join(NAMES) + " |", "|---|" + "---|" * 10]
        for fam in FAMS:
            cms = [np.array(c) for c in get(fam, "probe_U1", "confusion")]
            if cms:
                pc = np.mean([np.diag(c) / c.sum(1) for c in cms], 0) * 100
                L.append(f"| {fam} | " + " | ".join(f"{x:.0f}" for x in pc) + " |")
        L.append("")
    # training logs
    if a.ckpts:
        L += ["# Training (validation uses the ORIGINAL U1 loss for every model)", "",
              "| model | seed | best epoch | val objective at best | negative weight on same-R (uniform) | on same-U1 | effective negatives (share) |",
              "|---|---|---|---|---|---|---|"]
        for fam in FAMS:
            for s in (42, 43, 44):
                ck = os.path.join(a.ckpts, CKPT[fam].format(s))
                if not os.path.exists(os.path.join(ck, "config.json")):
                    continue
                c = json.load(open(os.path.join(ck, "config.json"))); lg = json.load(open(os.path.join(ck, "train_log.json")))
                ng = lg[-1].get("u1_negatives")
                L.append(f"| {fam} | {s} | {c['best_epoch']} | {c['best_val']:.3f} | " + ("– | – | –" if not ng else
                         f"{ng['w_same_R']:.3f} ({ng['uniform_same_R']:.3f}) | {ng['w_same_U1']:.3f} | {ng['eff_neg_frac']:.3f}") + " |")
        L.append("")
    # decision
    H = lambda k_: J.get(k_)                                                                          # noqa: E731
    acc = H("heldout|enc|U1_shape-U1_orig|U1|all"); acc_t = H("test|enc|U1_shape-U1_orig|U1|all")
    spec = H("heldout|enc|U1_shape-C_shape|U1|all")
    L += ["# Decision (prespecified rule)", ""]
    if acc and spec and acc_t:
        ca = acc["mean"] >= 2 and acc["lo"] > 0 and acc_t["mean"] > 0
        cb = spec["mean"] >= 2 and spec["lo"] > 0
        dg = J.get("diag", {})
        cc = None
        if dg.get("U1_shape") and dg.get("U1_orig") and None not in list(dg["U1_shape"].values()) + list(dg["U1_orig"].values()):
            du = dg["U1_shape"]["U1_margin"] - dg["U1_orig"]["U1_margin"]
            dn = max(dg["U1_shape"][k] - dg["U1_orig"][k] for k in ("rot", "s", "tx", "ty", "c"))
            cc = du > 0 and dn <= 0.05
        rc = [H(f"heldout|enc|{x}|R|{k}") for x in ("U1_shape-U1_orig", "C_shape-C_orig") for k in ("all", "k=25")]
        L += [f"- (a) U1 accessibility, fixed U1 shape − orig: {efmt(acc)} (test {efmt(acc_t)}) → {'YES' if ca else 'NO'}",
              f"- (b) specialisation, shape: U1 − C: {efmt(spec)} (orig: {efmt(H('heldout|enc|U1_orig-C_orig|U1|all'))}) → {'YES' if cb else 'NO'}",
              f"- (c) deformation-specific: {'–' if cc is None else ('YES' if cc else 'NO')}",
              f"- (d) R cost (U1 arm full / k25, C arm full / k25): {', '.join(efmt(x) for x in rc)}",
              f"- **{'Recommend a conditional B_all experiment with the shape-weighted U1 loss' if cb else 'No U1 specialisation: do not move to conditional STEER with this loss'}**"]
    else:
        L.append("- incomplete — no decision")
    open(out / "EXP13_tables_shape_weighted_negatives_fixed_models_heldout_and_test.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L[-7:])); print("->", out)


def _g(r, p):
    for k in p:
        if not isinstance(r, dict) or k not in r:
            return None
        r = r[k]
    return r


if __name__ == "__main__":
    main()
