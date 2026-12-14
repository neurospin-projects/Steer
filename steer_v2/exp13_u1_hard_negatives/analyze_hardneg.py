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

Exp22 (--exp22; variants bat / full / mut / sub = label-free residual-profile partners within batch / full set / mutual-NN /
coverage-matched random subset, orm = label oracle at the batch miner's precision, or1 = Exp19 perfect oracle). Rules fixed
2026-12-13 before any Exp22 run (fixed U1 arm, held-out, encoder h, full labels unless stated):
  recovery       (U1_v - U1_orig) / (U1_or1 - U1_orig) per label-free variant (fraction of the oracle gain recovered)
  precision      bat - orm within +-2.0 -> partner precision explains the gain; bat < orm - 2 (CI < 0) -> the miner's
                 errors cost more than random errors
  coverage       mut - sub: precision at matched coverage; full - sub: coverage at matched precision (CI reported)
  specialisation rule (b) per variant (U1 - C >= +2, CI > 0)
  PROMOTE a label-free variant to a conditional B_all experiment iff (a) and (b) hold and the C-arm R cost at k = 25 >= -5.

Exp26 (--exp26; variants A = exp22_fixed_full (current two-term), mo = mineonly, uni = unified, unc = unifiedconf,
or1 = Exp19 perfect oracle). Rules fixed 2026-12-14 before any Exp26 run (fixed U1 arm, held-out, encoder h, full labels):
  Q1 instance loss necessary?   mo vs A: mo >= A - 2.0 -> the instance positive is not needed for U1 (also report R / U2)
  Q3 unified keeps learning      uni (and unc) >= A - 2.0 and >= orig + 15
  Q4 better specialisation       (U1 - C) of the form >= +2.0 with CI > 0 AND >= A's (U1 - C) - 1.0
  RECOMMEND the simplest form meeting Q3 + Q4 (order: mo, uni, unc); if none, keep the current two-term form.
  (Q2, contradictory signals, from audit_u1_terms.py: cos(g_inst, g_mined) per parameter group, A vs uni / unc.)

Exp18 reuses this analysis with --variants LABEL=STEM ... (families U1_LABEL = STEM_U1_s*, C_LABEL = STEM_C_s*; the
diagnosis labels must be U1_LABEL / C_LABEL) and --exp18: the SAME rules (a)-(d) per variant, plus the promotion rule
fixed before any Exp18 run: PROMOTE to a conditional B_all experiment iff (a) AND (b) hold AND the C-arm R cost at
k = 25 is >= -5.0 points.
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
    global FAMS, CKPT, DIAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["shape=exp13_fixed_shapeneg"], help="LABEL=checkpoint stem (before _U1_s / _C_s)")
    ap.add_argument("--exp18", action="store_true", help="Exp18 title, file name and promotion rule")
    ap.add_argument("--exp19", action="store_true", help="Exp19 oracle title, file name and decision rule")
    ap.add_argument("--exp22", action="store_true", help="Exp22 mined-positive title, file name and decision rules")
    ap.add_argument("--exp26", action="store_true", help="Exp26 single-U1-objective title, file name and decision rules")
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--diag", default=None)
    ap.add_argument("--ckpts", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = [v.split("=", 1) for v in a.variants]
    FAMS = {"U1_orig": "exp08_fixed_U1_s", "C_orig": "exp08_fixed_C_s"}
    CKPT = {"U1_orig": "exp08_fixed_U1_s{}", "C_orig": "exp08_fixed_C_s{}"}
    DIAG = {"U1_orig": "fixed_U1", "C_orig": "fixed_C"}
    for lab, stem in V:
        for arm in ("U1", "C"):
            FAMS[f"{arm}_{lab}"] = f"{stem}_{arm}_s"; CKPT[f"{arm}_{lab}"] = f"{stem}_{arm}_s{{}}"; DIAG[f"{arm}_{lab}"] = f"{arm}_{lab}"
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

    L = ["# EXP26 tables — one U1 contrastive objective (mined only / unified multi-positive / confidence-weighted) vs the current two-term form, fixed-preference models" if a.exp26 else
         "# EXP22 tables — label-free mined U1 positives (residual profile) vs matched and perfect oracles, fixed-preference models" if a.exp22 else
         "# EXP19 tables — ORACLE cross-shape positives (labels; upper bound) vs label-free variants, fixed-preference models" if a.exp19 else
         "# EXP18 tables — U1 objective variants (softer shape weighting, cross-shape positives), fixed-preference models" if a.exp18 else
         "# EXP13 tables — shape-weighted negatives for the U1 objective, fixed-preference models", "",
         "Variants: " + ", ".join(f"{lab} = {stem}" for lab, stem in V), "",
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
            comps = [c_ for lab, _ in V for c_ in ((f"U1_{lab}", "U1_orig", f"U1: {lab} − orig"), (f"C_{lab}", "C_orig", f"C: {lab} − orig"),
                                                     (f"U1_{lab}", f"C_{lab}", f"{lab}: U1 − C (specialisation)"))] + [("U1_orig", "C_orig", "orig: U1 − C (specialisation)")]
            for x, y, nm in comps:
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
              "| model | seed | best epoch | val objective at best | negative weight on same-R (uniform) | on same-U1 | effective negatives (share) | cross-shape positive shares U1 / R (candidates) |",
              "|---|---|---|---|---|---|---|---|"]
        for fam in FAMS:
            for s in (42, 43, 44):
                ck = os.path.join(a.ckpts, CKPT[fam].format(s))
                if not os.path.exists(os.path.join(ck, "config.json")):
                    continue
                c = json.load(open(os.path.join(ck, "config.json"))); lg = json.load(open(os.path.join(ck, "train_log.json")))
                ng = lg[-1].get("u1_negatives"); nn = lg[-1].get("u1_nn_positives")
                L.append(f"| {fam} | {s} | {c['best_epoch']} | {c['best_val']:.3f} | " + ("– | – | –" if not ng else
                         f"{ng['w_same_R']:.3f} ({ng['uniform_same_R']:.3f}) | {ng['w_same_U1']:.3f} | {ng['eff_neg_frac']:.3f}") + " | "
                         + ("–" if not nn else f"{nn['same_U1']:.3f} / {nn['same_R']:.3f} ({nn['n_candidates']:.0f})"
                            + (f"; coverage {nn['coverage']:.2f}, extra-positive mass {nn['effective_mass']:.2f}" if "coverage" in nn else "")) + " |")
        L.append("")
    # decision
    H = lambda k_: J.get(k_)                                                                          # noqa: E731
    L += ["# Decision (prespecified rule)", ""]
    for lab, _ in V:
        U, C_ = f"U1_{lab}", f"C_{lab}"
        acc = H(f"heldout|enc|{U}-U1_orig|U1|all"); acc_t = H(f"test|enc|{U}-U1_orig|U1|all")
        spec = H(f"heldout|enc|{U}-{C_}|U1|all")
        if not (acc and spec and acc_t):
            L.append(f"- {lab}: incomplete — no decision"); continue
        ca = acc["mean"] >= 2 and acc["lo"] > 0 and acc_t["mean"] > 0
        cb = spec["mean"] >= 2 and spec["lo"] > 0
        dg = J.get("diag", {})
        cc = None
        if dg.get(U) and dg.get("U1_orig") and None not in list(dg[U].values()) + list(dg["U1_orig"].values()):
            du = dg[U]["U1_margin"] - dg["U1_orig"]["U1_margin"]
            dn = max(dg[U][k] - dg["U1_orig"][k] for k in ("rot", "s", "tx", "ty", "c"))
            cc = du > 0 and dn <= 0.05
        rc = [H(f"heldout|enc|{x}|R|{k}") for x in (f"{U}-U1_orig", f"{C_}-C_orig") for k in ("all", "k=25")]
        L += [f"## {lab}", f"- (a) U1 accessibility, fixed U1 {lab} − orig: {efmt(acc)} (test {efmt(acc_t)}) → {'YES' if ca else 'NO'}",
              f"- (b) specialisation, {lab}: U1 − C: {efmt(spec)} (orig: {efmt(H('heldout|enc|U1_orig-C_orig|U1|all'))}) → {'YES' if cb else 'NO'}",
              f"- (c) deformation-specific: {'–' if cc is None else ('YES' if cc else 'NO')}",
              f"- (d) R cost (U1 arm full / k25, C arm full / k25): {', '.join(efmt(x) for x in rc)}"]
        if a.exp22 or a.exp26:
            pass
        elif a.exp19 and lab.startswith("or"):
            g = acc["mean"]
            v = ("POSITIVE QUALITY IS THE BOTTLENECK (correct cross-shape positives lift U1)" if g >= 5 and acc["lo"] > 0 else
                 "OBJECTIVE FORM CANNOT SPECIALISE DEFORMATION (even correct positives do not lift U1)" if g < 2 else "PARTIAL")
            L.append(f"- **Exp19 oracle rule (U1 − orig >= +5, CI > 0 / < +2): {v}**")
        elif a.exp18:
            ok = ca and cb and rc[3] is not None and rc[3]["mean"] >= -5
            L.append(f"- **{'PROMOTE: run a conditional B_all experiment with this U1 loss' if ok else 'do not promote'}**")
        else:
            L.append(f"- **{'Recommend a conditional B_all experiment with the shape-weighted U1 loss' if cb else 'No U1 specialisation: do not move to conditional STEER with this loss'}**")
        L.append("")
    if a.exp26:
        L += ["## Exp26 rules", ""]
        seen = False
        def u1(lab):
            v = M(f"U1_{lab}", "enc", "U1", 0, "heldout"); return None if v is None else float(v.values.mean())
        uo = M("U1_orig", "enc", "U1", 0, "heldout"); uo = None if uo is None else float(uo.values.mean())
        specA = H("heldout|enc|U1_A-C_A|U1|all")
        rec = None
        for lab, nm in (("mo", "mineonly"), ("uni", "unified"), ("unc", "unifiedconf")):
            v, vA = u1(lab), u1("A")
            if v is None or vA is None:
                L.append(f"- {nm}: incomplete"); continue
            sp = H(f"heldout|enc|U1_{lab}-C_{lab}|U1|all")
            seen = True
            q3 = v >= vA - 2 and (uo is None or v >= uo + 15)
            q4 = bool(sp) and sp["mean"] >= 2 and sp["lo"] > 0 and (specA is None or sp["mean"] >= specA["mean"] - 1)
            extra = f"; Q1 instance positive not needed: {'YES' if v >= vA - 2 else 'NO'}" if lab == "mo" else ""
            L.append(f"- {nm}: U1 {v:.1f} vs current {vA:.1f}; specialisation U1 − C {efmt(sp)} (current {efmt(specA)}) → Q3 {'YES' if q3 else 'NO'}, Q4 {'YES' if q4 else 'NO'}{extra}")
            if q3 and q4 and rec is None:
                rec = nm
        L.append("- incomplete — no decision" if not seen else f"- **RECOMMENDED U1 objective: {rec if rec else 'keep the current two-term form'}**")
    if a.exp22:
        L += ["## Exp22 rules", ""]
        o = H("heldout|enc|U1_or1-U1_orig|U1|all")
        for lab in ("bat", "full", "mut", "sub"):
            e = H(f"heldout|enc|U1_{lab}-U1_orig|U1|all")
            if e and o:
                L.append(f"- recovery {lab}: {efmt(e)} of the oracle's {efmt(o)} → **{e['mean'] / o['mean'] * 100:.0f} %**")
        pairs = [("bat", "orm", "precision: label-free batch miner vs matched-precision oracle"),
                 ("mut", "sub", "precision at matched coverage (mutual vs random subset)"),
                 ("full", "sub", "coverage at matched precision (full vs random subset)")]
        for x, y, nm in pairs:
            for arm in ("U1", "C"):
                A_, B_ = M(f"{arm}_{x}", "enc", "U1", 0, "heldout"), M(f"{arm}_{y}", "enc", "U1", 0, "heldout")
                e = unpaired(A_, B_, rng)
                if e:
                    tag = ""
                    if (x, y) == ("bat", "orm") and arm == "U1":
                        tag = " → **precision explains the gain**" if abs(e["mean"]) < 2 else (" → **miner errors cost more than random errors**" if e["hi"] < 0 else " → **label-free miner better than matched oracle**" if e["lo"] > 0 else " → inconclusive")
                    L.append(f"- {nm}, fixed {arm}: {x} − {y} {efmt(e)}{tag}")
        prom, seen = [], False
        for lab in ("bat", "full", "mut", "sub"):
            acc = H(f"heldout|enc|U1_{lab}-U1_orig|U1|all"); acc_t = H(f"test|enc|U1_{lab}-U1_orig|U1|all")
            spec = H(f"heldout|enc|U1_{lab}-C_{lab}|U1|all"); rc = H(f"heldout|enc|C_{lab}-C_orig|R|k=25")
            if acc and spec and acc_t and rc:
                seen = True
                ok = acc["mean"] >= 2 and acc["lo"] > 0 and acc_t["mean"] > 0 and spec["mean"] >= 2 and spec["lo"] > 0 and rc["mean"] >= -5
                if ok:
                    prom.append(lab)
        L.append("- incomplete — no decision" if not seen else
                 f"- **{'PROMOTE to conditional B_all: ' + ', '.join(prom) if prom else 'no label-free variant meets (a) + (b) + R cost: do not launch conditional STEER'}**")
    open(out / ("EXP26_tables_single_U1_objective_fixed_models_heldout_and_test.md" if a.exp26 else
                "EXP22_tables_mined_U1_positives_fixed_models_heldout_and_test.md" if a.exp22 else
                "EXP19_tables_oracle_cross_shape_positives_fixed_models_heldout_and_test.md" if a.exp19 else
                "EXP18_tables_U1_objective_variants_fixed_models_heldout_and_test.md" if a.exp18 else
                "EXP13_tables_shape_weighted_negatives_fixed_models_heldout_and_test.md"), "w").write("\n".join(L) + "\n")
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
