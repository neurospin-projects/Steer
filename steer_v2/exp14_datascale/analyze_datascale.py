"""Exp14 analysis: do 4x more independent training renderings stop R from overfitting, without hurting U learning or
intrinsic U2 steering?

Families (B_all conditional STEER, PaLoRA schedule, 200 epochs, cwes checkpoint, seeds 42-44, --diag):
    A  exp14_cond_d2400_s*   original 2,400 training pairs (re-run of Exp11b B_all_e200 with milestone checkpoints)
    B  exp14_cond_d9600_s*   2,400 + 7,200 independent renderings, 2,400 pairs drawn per epoch -> SAME optimiser updates,
                             epochs, validation cadence, LR and preference schedules (primary, data-diversity comparison)
Probes fit on the original 2,400 training labels (matched probe budget) unless marked `probeX` (all 9,600 labels; a
separate table so encoder training data and probe-label budget are not mixed). Held-out 3000 decides, small test 200
reported separately. Sealed final-evaluation set: never read.

PRESPECIFIED (2026-12-12, before any Exp14 run; validation-only checkpoint rule = cwes, as in Exp11b):
  Q1 R overfitting reduced  iff B's L_R generalisation gap (val - train at its own vertex, final epoch) is smaller than
                            A's in every seed AND B's L_R best-validation epoch is >= 20 epochs later on average.
  Q2 R one-shot preserved   iff R k=1 at lambda = R, cwes checkpoint: B - A >= +3.0, CI > 0, positive on the small test.
  Q3 common checkpoint      iff in B the aggregate-mean rule and cwes select epochs within 20 epochs of each other in
                            every seed, or B's R normalised regret at the cwes epoch is <= 0.15.
  Q4 U2 steering            preserved iff B's U2 response (U2 vertex - C, encoder, full, held-out) >= A's - 1.0 and B
                            satisfies the Exp11 criterion (1) (>= +2.0, CI > 0, 3/3 seeds); improved iff B - A CI > 0.
  Q5 U1 response            iff B's U1 response >= +2.0, CI > 0, 3/3 seeds.
  Q7 pair memorisation      reported from pair_identity.py: top-1 partner identification on seen vs unseen pairs.

    python3 steer_v2/exp14_datascale/analyze_datascale.py --root <icml_outputs root> --probes <exp14 probes> --pairs <pair_identity.json> --out <dir>

Exp14b (optimisation follow-up; --decisions exp14b): the 9,600-pair arm at more optimiser updates, same 200-epoch schedule
(cosine LR stepped per epoch over 200 epochs, PaLoRA preference schedule over the run's own total steps, per-epoch
validation, cwes rule), only the pairs drawn per epoch change:
    B   exp14_cond_d9600_s*     2,400 pairs / epoch   3,600 updates   48 exposures per pair   (Exp14 B, reference)
    B2  exp14_cond_d9600u2_s*   4,800 pairs / epoch   7,200 updates   96 exposures per pair
    B4  exp14_cond_d9600u4_s*   9,600 pairs / epoch  14,400 updates  192 exposures per pair  (= A's exposures)
    A   exp14_cond_d2400_s*     reference row only (2,400 pairs, 3,600 updates, 192 exposures)
PRESPECIFIED (2026-12-13, before any Exp14b run; primary contrast B4 - B, cwes checkpoint, held-out 3000, encoder h at the
factor's own vertex, probes on the original 2,400 labels; small test reported alongside):
  P1 U2 restored        RESTORED iff U2@U2 full B4 - B >= +3.0 with CI > 0 AND B4 >= A - 1.0;
                        IMPROVED iff B4 - B CI > 0 but B4 < A - 1.0; otherwise NOT RESTORED.
  P2 R not re-overfit   iff in every B4 seed the final L_R gap (val - train) <= +0.5, training-pair identification at cwes
                        (original + extra pairs) <= 10 % (A: 66.5 %), and R k=1 B4 - B > -3.0.
  P3 convergence        per arm and component: relative improvement of the 5-epoch-mean validation loss from epoch 175 to
                        200 <= 1 % in every seed = converged.
  P4 U2 steering        U2 vertex - C (full) in B4 >= +2.0, CI > 0, 3/3 seeds (Exp11 criterion), and B4 - B reported.
  P5 U1                 U1@U1 full B4 - B and U1 vertex - C in B4 (Exp14 Q5 criterion) reported; no U1 change expected.

Exp24 (--decisions exp24): conditional B_all with full-set mined U1 positives (M = exp24_cond_d9600full_s*) vs the identical
recipe without them (B = exp14_cond_d9600_s*, the Exp14 9,600-pair reference). PRESPECIFIED (2026-12-13, before any Exp24
run; cwes checkpoint, held-out 3000, encoder h at the factor's own vertex, probes on the original 2,400 labels):
  Q1 U1 accessibility   M - B on U1@U1 full >= +5.0 with CI > 0 and positive on the small test
  Q2 U1 STEERING        U1 preference response in M (U1 vertex - C, full) >= +2.0, CI > 0, 3/3 seeds (Exp11 criterion;
                        B: -0.9) -- the question the whole U1 line has been asking
  Q3 U2 steering kept   U2 response in M >= +2.0, CI > 0, 3/3 seeds and >= B's response - 1.0
  Q4 R not hurt         M - B on R@R k=1 >= -3.0 and on R@R full >= -1.0

Exp25 (--decisions exp25): gradient routing of the mined term. Families (all re-probed with the Exp25 protocol: encoder,
fused heads, every individual head, adapters off): B0 = exp14_cond_d9600 (no mining), A = exp24_cond_d9600full (mined term
everywhere), Rh = exp25 route u1ad_head (U1 adapters + u1 head), Ra = exp25 route u1ad (U1 adapters only).
PRESPECIFIED (2026-12-14, before any Exp25 run; cwes, held-out 3000, full labels unless stated), per routed arm X:
  Q1 U1 STEERING        encoder U1 response (U1 vertex - C) >= +2.0, CI > 0, 3/3 seeds  (u1-head response reported too)
  Q2 learning kept      U1@U1 (encoder) >= A - 5.0 AND X - B0 >= +15.0
  Q3 R one-shot         R@R k=1 >= B0 - 3.0
  Q4 U2 steering        U2 response >= +2.0, CI > 0, 3/3 seeds
  Q5 adapter-borne      U1@U1 - U1@adapters-off >= +5.0, CI > 0 (deformation depends on the preference-controlled parts)
  Q6 not manufactured   U1 at the centroid and at the R vertex >= B0 - 2.0 (no steering by degrading other preferences)
  verdict: STEERING ACHIEVED iff Q1 and Q2 and Q6; if Q1 fails in both arms -> routing is not sufficient.

Exp27 (--decisions exp27): 2 x 2 factorial, exclusive objective-specific adapter routing x U1 mining, conditional B_all, 9,600
pairs, 15 preferences per step, cwes. A = exp14_cond_d9600 (no mining, unrestricted), B = exp27_cond_d9600excl (no mining,
exclusive), C = exp27_cond_d9600unifull (UNIFIED one-softmax mined U1, unrestricted, per-preference accumulation), D =
exp27_cond_d9600unifullexcl (unified mined U1, exclusive); references: C2t = exp24_cond_d9600full (two-term mined U1,
unrestricted) and Rh = Exp25 route u1ad_head. (Updated 2026-12-14 before any run: the user adopted the unified U1 objective.) PRESPECIFIED (2026-12-14, before any Exp27 run; held-out; encoder h; response = own vertex -
centroid, seed-level; differences between models = bootstrap over seeds):
  per factor f in {R (one-shot and full), U1 (full), U2 (full)}, for routing contrast X vs ref in {B vs A, D vs C}:
    GENUINE steering gain  iff  delta-response >= +2.0 with CI > 0  AND  delta(accuracy at the centroid) >= -2.0
                                AND delta(accuracy at the own vertex) >= -2.0   (no gain by degrading non-preferred states)
    QUALITY kept           iff  accuracy at the own vertex (full labels) >= ref - 2.0
  VERDICT for X: exclusive routing IMPROVES SPECIALISATION iff >= 2 of the 4 factor measures are GENUINE and QUALITY is kept
  for R, U1 and U2. Also reported: adapter dependence (own vertex - adapters off) per factor, D - B (mining under exclusive
  routing) and D vs Rh, R memorisation, R geometry, U1 cross-shape transfer, information lower bounds.
"""
import argparse
import glob
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp11_adapter_placement")]
from analyze_budget import stats, paired, fmt_abs, fmt_eff     # noqa: E402
from analyze_dynamics import curves, ma, rules, K              # noqa: E402
from common import PREFS, lam_key                              # noqa: E402

FAM = {"A": "exp14_cond_d2400_s{}", "B": "exp14_cond_d9600_s{}"}
FAM_25 = {"B0": "exp14_cond_d9600_s{}", "A": "exp24_cond_d9600full_s{}", "Rh": "exp25_cond_d9600route_u1ad_head_s{}",
          "Ra": "exp25_cond_d9600route_u1ad_s{}"}
FAM_27H = {"D": "exp27_cond_d9600unifullexcl_s{}", "H": "exp27_cond_d9600unifullexcl_h64_s{}",
           "Hp5": "exp27_cond_d9600unifullexcl_h64_p5_s{}", "Dp5": "exp27_cond_d9600unifullexcl_p5_s{}"}
FAM_27 = {"A": "exp14_cond_d9600_s{}", "B": "exp27_cond_d9600excl_s{}", "C": "exp27_cond_d9600unifull_s{}", "D": "exp27_cond_d9600unifullexcl_s{}",
          "C2t": "exp24_cond_d9600full_s{}", "Rh": "exp25_cond_d9600route_u1ad_head_s{}"}   # C / D: unified one-softmax U1 (adopted 2026-12-14)
FAM_25P5 = {"B0": "exp14_cond_d9600p5_s{}", "A": "exp24_cond_d9600fullp5_s{}", "Rh": "exp25_cond_d9600route_u1ad_head_p5_s{}",
            "Ra": "exp25_cond_d9600route_u1ad_p5_s{}"}
FAM_24 = {"B": "exp14_cond_d9600_s{}", "M": "exp24_cond_d9600full_s{}"}
FAM_14B = {"A": "exp14_cond_d2400_s{}", "B": "exp14_cond_d9600_s{}", "B2": "exp14_cond_d9600u2_s{}", "B4": "exp14_cond_d9600u4_s{}"}
SEEDS = (42, 43, 44)
ENC = {"R": ("m1", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}
CKS = ["ep025", "ep050", "best", "ep100", "ep150", "cwes", "final"]
B_ = 4000


def unpaired(A, Bm, rng):
    if A is None or Bm is None:
        return None
    dr = A.columns.intersection(Bm.columns)
    a, b = A[dr].values, Bm[dr].values
    ia = rng.integers(0, a.shape[0], (B_, a.shape[0])); ib = rng.integers(0, b.shape[0], (B_, b.shape[0]))
    di = rng.integers(0, len(dr), (B_, len(dr)))
    v = np.array([a[ia[i]][:, di[i]].mean() - b[ib[i]][:, di[i]].mean() for i in range(B_)])
    lo, hi = np.percentile(v, [2.5, 97.5])
    return dict(mean=float(a.mean() - b.mean()), lo=float(lo), hi=float(hi))


def efmt(e):
    return "–" if e is None else f"{e['mean']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--decisions", choices=["exp14", "exp14b", "exp24", "exp25", "exp25p5", "exp27", "exp27h"], default="exp14")
    a = ap.parse_args()
    global FAM
    if a.decisions == "exp14b":
        FAM = FAM_14B
    if a.decisions == "exp24":
        FAM = FAM_24
    if a.decisions == "exp25":
        FAM = FAM_25
    if a.decisions == "exp25p5":                 # the same four arms with 5 preferences per step; same rules
        FAM = FAM_25P5
    if a.decisions == "exp27":
        FAM = FAM_27
    if a.decisions == "exp27h":
        FAM = FAM_27H
    contrasts = [("B", "A")] if a.decisions == "exp14" else [("M", "B")] if a.decisions == "exp24" else [("Rh", "A"), ("Ra", "A"), ("Rh", "B0"), ("Ra", "B0")] if a.decisions in ("exp25", "exp25p5") else [("B", "A"), ("D", "C"), ("D", "B"), ("C", "A"), ("C", "C2t"), ("D", "Rh")] if a.decisions == "exp27" else [("H", "D"), ("Dp5", "D"), ("Hp5", "D"), ("Hp5", "H"), ("Hp5", "Dp5")] if a.decisions == "exp27h" else [("B4", "B"), ("B2", "B"), ("B4", "A")]
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cfg = {f: {s: json.load(open(os.path.join(a.root, "checkpoints", p.format(s), "config.json"))) for s in SEEDS
               if os.path.exists(os.path.join(a.root, "checkpoints", p.format(s), "config.json"))} for f, p in FAM.items()}
    logs = {f: {s: json.load(open(os.path.join(a.root, "checkpoints", FAM[f].format(s), "train_log.json"))) for s in cfg[f]} for f in FAM}
    L = (["# EXP14 tables — training-set size (2,400 vs 9,600 independent pairs) at equal optimiser updates", "",
          "B_all conditional STEER, PaLoRA schedule, 200 epochs × 18 updates of 128 pairs for both; B draws its 2,400 pairs per epoch from 9,600. "
          "Held-out 3000 | small test 200. Probes fit on the original 2,400 labels unless marked probeX.", ""] if a.decisions == "exp14" else
         ["# EXP27h tables — the Exp27 D recipe with 64-d heads (512 -> 128 -> 64) and / or 5 preferences per step (D: reference)", "",
          "Conditional B_all, unified mined U1, exclusive routing, 9,600 pairs, cwes. Held-out 3000 | small test 200.", ""] if a.decisions == "exp27h" else
         ["# EXP27 tables — 2 x 2: exclusive objective-specific adapter routing x unified-U1 mining (A: none, B: routing, C: mining, D: both; C2t two-term and Rh references)", "",
          "Conditional B_all, 9,600 pairs, 15 preferences per step, cwes. Held-out 3000 | small test 200. Probes on the original 2,400 labels unless marked 9,600.", ""] if a.decisions == "exp27" else
         ["# EXP25 (5 preferences per step) tables — gradient routing of the mined U1 term: B0 / A / Rh / Ra, each sampling 5 of the 15 scheduled preferences per step", "",
          "Same arms and rules as the 15-preference Exp25; only --prefs-per-step 5 differs. Held-out 3000 | small test 200.", ""] if a.decisions == "exp25p5" else
         ["# EXP25 tables — gradient routing of the mined U1 term: B0 (no mining) / A (Exp24, everywhere) / Rh (U1 adapters + u1 head) / Ra (U1 adapters)", "",
          "Exp24 recipe and forward pass for A / Rh / Ra; only the parameters the mined term may update differ. Held-out 3000 | small test 200. "
          "Probes on the original 2,400 labels unless marked 9,600.", ""] if a.decisions == "exp25" else
         ["# EXP24 tables — conditional B_all on 9,600 pairs with full-set mined U1 positives (M) vs without (B)", "",
          "Identical Exp14 B recipe (PaLoRA, 200 epochs, 2,400 of 9,600 pairs per epoch, cwes); M adds the Exp22 full-set partner term inside L_U1 "
          "(weighted by lambda_U1). Held-out 3000 | small test 200. Probes fit on the original 2,400 labels unless marked 9,600.", ""] if a.decisions == "exp24" else
         ["# EXP14b tables — 9,600 training pairs at 1× / 2× / 4× optimiser updates (same 200-epoch schedule)", "",
          "B_all conditional STEER, PaLoRA schedule, 200 epochs; B / B2 / B4 draw 2,400 / 4,800 / 9,600 of the 9,600 pairs per epoch "
          "(18 / 37 / 75 updates of 128). A (2,400 pairs) = reference row. Held-out 3000 | small test 200. Probes fit on the original "
          "2,400 labels unless marked 9,600.", ""])
    # exposure / compute
    L += ["## Sample exposure and compute", "", "| family | unique training pairs | optimiser updates | pairs processed | exposures per pair | minutes |", "|---|---|---|---|---|---|"]
    for f in FAM:
        n = 9600 if any(c.get("extra_train") for c in cfg[f].values()) else 2400
        if cfg[f]:
            st = np.mean([c.get("steps", 3600) for c in cfg[f].values()]); mi = np.mean([c["minutes"] for c in cfg[f].values()])
            L.append(f"| {f} | {n} | {st:.0f} | {st * 128:,.0f} | {st * 128 / n:.0f} | {mi:.0f} |")
    L.append("")
    # dynamics
    L += ["## Loss dynamics (each component at its own vertex; mean over seeds)", "",
          "| family | component | best val epoch (5-ep mean) | val at min | val at end | train at end | gap at min → end |", "|---|---|---|---|---|---|---|"]
    J = {"gap_end": {}, "best_ep": {}, "conv": {}}
    colour = {f: f"C{i}" for i, f in enumerate(FAM)}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for f in FAM:
        for j, comp in enumerate(K):
            rows = []
            for s, lg in logs[f].items():
                v, t = curves(lg, "val")[comp], curves(lg, "train_eval")[comp]
                e = int(np.argmin(ma(v)))
                rows.append((e + 1, ma(v)[e], v[-1], t[-1], v[e] - t[e], v[-1] - t[-1]))
                sm = ma(v)
                if len(sm) >= 200:
                    J["conv"].setdefault(f"{f}|{comp}", []).append(float((sm[174] - sm[199]) / abs(sm[199])))
                ax[j].plot(np.arange(1, len(v) + 1), v, color=colour[f], lw=0.8, ls="-", alpha=0.8, label=f"{f} val" if s == 42 else None)
                ax[j].plot(np.arange(1, len(t) + 1), t, color=colour[f], lw=0.8, ls=":", alpha=0.8, label=f"{f} train" if s == 42 else None)
                J["gap_end"].setdefault(f"{f}|{comp}", []).append(v[-1] - t[-1]); J["best_ep"].setdefault(f"{f}|{comp}", []).append(e + 1)
            if rows:
                m = np.array(rows).mean(0)
                L.append(f"| {f} | L_{comp} | {m[0]:.0f} | {m[1]:.3f} | {m[2]:.3f} | {m[3]:.3f} | {m[4]:+.3f} → {m[5]:+.3f} |")
            ax[j].set_title(f"L_{comp} at its own vertex (solid val, dotted train)"); ax[j].set_xlabel("epoch")
    ax[0].legend(fontsize=7); fig.tight_layout()
    fig.savefig(out / {"exp14": "loss_dynamics_A_vs_B.png", "exp14b": "loss_dynamics_B_B2_B4.png", "exp24": "loss_dynamics_B_vs_M.png", "exp25": "loss_dynamics_routing.png", "exp25p5": "loss_dynamics_routing_p5.png", "exp27": "loss_dynamics_exp27.png", "exp27h": "loss_dynamics_exp27h.png"}[a.decisions], dpi=130); plt.close(fig)
    L.append("")
    L += ["## Convergence: relative validation-loss improvement, epoch 175 → 200 (5-epoch mean; ≤ 1 % = converged)", "",
          "| family | " + " | ".join(f"L_{c}" for c in K) + " |", "|---|" + "---|" * len(K)]
    for f in FAM:
        if any(f"{f}|{c}" in J["conv"] for c in K):
            L.append(f"| {f} | " + " | ".join(("–" if f"{f}|{c}" not in J["conv"] else
                     f"{np.mean(J['conv'][f'{f}|{c}']) * 100:.2f} % (max {np.max(J['conv'][f'{f}|{c}']) * 100:.2f})") for c in K) + " |")
    L.append("")
    # checkpoint rules
    L += ["## Checkpoint rules (validation only): selected epoch per seed and normalised regret at it", "",
          "| family | rule | epochs | regret R | regret U1 | regret U2 |", "|---|---|---|---|---|---|"]
    J["rules"] = {}
    for f in FAM:
        sel = {}
        for s, lg in logs[f].items():
            ru, reg, _ = rules(lg)
            for nm, e in ru.items():
                sel.setdefault(nm, []).append((e, {c: reg[c][e] for c in reg}))
        for nm, lst in sel.items():
            J["rules"][f"{f}|{nm}"] = [(e + 1, r_) for e, r_ in lst]
            L.append(f"| {f} | {nm} | {', '.join(str(e + 1) for e, _ in lst)} | " + " | ".join(f"{np.mean([r[c] for _, r in lst]):.2f}" for c in K) + " |")
    L.append("")
    # probes
    rows = []
    for p in a.probes:
        for fp in glob.glob(os.path.join(p, "*", "probes.json")):
            rows += json.load(open(fp))
    D = pd.DataFrame(rows)
    if len(D) == 0:
        sys.exit("no Exp14 probe rows found -- did training and probing run?")
    D["readout"] = D["readout"].fillna("enc"); D["draw"] = D["draw"].fillna(-1).astype(int)
    D["probe_train"] = D.get("probe_train", pd.Series(["orig"] * len(D))).fillna("orig")
    D["fam"] = D.tag.map(lambda t: next((f for f, p in FAM.items() if t.startswith(p.replace("{}", "")) and t[len(p) - 2:].isdigit()), None))
    D = D[D.fam.notna()]

    for c_ in ("fam", "which", "readout", "probe_train", "rep", "factor", "lam"):
        D[c_] = D[c_].astype(object)
    IDX = {key: sub for key, sub in D.groupby(["fam", "which", "readout", "probe_train", "rep", "factor", "k", "lam"], sort=False)}

    def M(f, w, lam, fac, k, split, level="enc", pt="orig"):
        rep, ff = ENC[fac] if level == "enc" else ("z", fac)
        q = IDX.get((f, w, level, pt, rep, ff, k, lam if lam == "adapter_off" else lam_key(PREFS[lam] if isinstance(lam, str) else lam)))
        return None if q is None or len(q) == 0 else q.pivot_table(index="seed", columns="draw", values=split, aggfunc="mean") * 100
    cols = [("R", "R", 1), ("R", "R", 25), ("R", "R", 0), ("U1", "U1", 25), ("U1", "U1", 0), ("U2", "U2", 25), ("U2", "U2", 0), ("C", "U2", 0), ("C", "U1", 0)]
    for split, title in (("heldout", "held-out 3000"), ("test", "small test 200")):
        L += [f"## Factor accessibility over training ({title}; encoder h at the factor's own vertex unless C)", "",
              "| family | checkpoint | " + " | ".join(f"{fac}@{lam} {'all' if k == 0 else f'k={k}'}" for lam, fac, k in cols) + " |", "|---|---|" + "---|" * len(cols)]
        for f in FAM:
            for w in CKS:
                cells = [fmt_abs(stats(M(f, w, lam, fac, k, split))) for lam, fac, k in cols]
                if any(c != "–" for c in cells):
                    L.append(f"| {f} | {w} | " + " | ".join(cells) + " |")
        for hi_, lo_ in contrasts:
            L += ["", f"## {hi_} − {lo_} at matched checkpoints ({title})", "", "| checkpoint | " + " | ".join(f"{fac}@{lam} {'all' if k == 0 else f'k={k}'}" for lam, fac, k in cols) + " |",
                  "|---|" + "---|" * len(cols)]
            for w in CKS:
                cells = []
                for lam, fac, k in cols:
                    e = unpaired(M(hi_, w, lam, fac, k, split), M(lo_, w, lam, fac, k, split), rng)
                    J[f"{split}|{w}|{fac}@{lam}|{k}" if (hi_, lo_) == ("B", "A") else f"{split}|{hi_}-{lo_}|{w}|{fac}@{lam}|{k}"] = e
                    cells.append(efmt(e))
                if any(c != "–" for c in cells):
                    L.append(f"| {w} | " + " | ".join(cells) + " |")
        L.append("")
        # steering at cwes: responses, vs adapter-off, paths
        L += [f"## Preference response at the cwes checkpoint ({title}; vertex − C and vertex − adapters off, paired)", "",
              "| family | factor | k | vertex − C | vertex − off |", "|---|---|---|---|---|"]
        for f in FAM:
            for fac in ("R", "U1", "U2"):
                for k in ((1, 25, 0) if fac == "R" else (25, 0)):
                    e1 = paired(M(f, "cwes", fac, fac, k, split), M(f, "cwes", "C", fac, k, split), rng)
                    e2 = paired(M(f, "cwes", fac, fac, k, split), M(f, "cwes", "adapter_off", fac, k, split), rng)
                    J[f"{split}|resp|{f}|{fac}|{k}"] = e1
                    L.append(f"| {f} | {fac} | {'all' if k == 0 else k} | {fmt_eff(e1)} | {fmt_eff(e2)} |")
        L += ["", "| family | path | factor | U at t = 0 → 1 (full, mean over seeds) |", "|---|---|---|---|"]
        from common import PATHS, TS
        for f in FAM:
            for path, fac in (("R-U2", "U2"), ("R-U2", "R"), ("R-U1", "U1"), ("R-U1", "R")):
                cv = [M(f, "cwes", tuple(l_), fac, 0, split) for l_ in PATHS[path]]
                if all(c is not None for c in cv):
                    L.append(f"| {f} | {path} | {fac} | " + " → ".join(f"{c.values.mean():.1f}" for c in cv) + " |")
        L.append("")
    # expanded probe labels
    L += ["## Probe-label budget (cwes, held-out): probes fit on 2,400 vs 9,600 training labels (encoder data and probe budget kept apart)", "",
          "| family | probe labels | R@R k=1 | R@R all | U1@U1 all | U2@U2 all |", "|---|---|---|---|---|---|"]
    for f in FAM:
        for pt in ("orig", "expanded"):
            cells = [fmt_abs(stats(M(f, "cwes", lam, fac, k, "heldout", pt=pt))) for lam, fac, k in (("R", "R", 1), ("R", "R", 0), ("U1", "U1", 0), ("U2", "U2", 0))]
            if any(c != "–" for c in cells):
                L.append(f"| {f} | {'2,400' if pt == 'orig' else '9,600'} | " + " | ".join(cells) + " |")
    L.append("")
    # geometry from milestone features
    from common import DATA
    held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    Rl = np.array([r["R"] for r in held])
    L += ["## R class geometry at λ = R over training (held-out encoder features; mean over seeds)", "", "| family | checkpoint | R margin | between-class variance share |", "|---|---|---|---|"]
    for f in FAM:
        for w in CKS:
            vals = []
            for s in SEEDS:
                hit = [p for p in a.probes if os.path.exists(os.path.join(p, f"{FAM[f].format(s)}_{w}", "feats", f"{lam_key(PREFS['R'])}.npz"))]
                if not hit:
                    continue
                X = np.load(os.path.join(hit[0], f"{FAM[f].format(s)}_{w}", "feats", f"{lam_key(PREFS['R'])}.npz"))["m1"].astype(np.float32)
                X = X / np.linalg.norm(X, axis=1, keepdims=True)
                i = np.random.default_rng(0).choice(len(X), 1500, replace=False); Z, r = X[i], Rl[i]
                S = Z @ Z.T; iu = np.triu_indices(len(Z), 1); same = (r[:, None] == r[None])[iu]
                mu = np.stack([X[Rl == c].mean(0) for c in np.unique(Rl)]); g = X.mean(0)
                sb = sum((Rl == c).sum() * ((mu[j] - g) ** 2).sum() for j, c in enumerate(np.unique(Rl)))
                vals.append((S[iu][same].mean() - S[iu][~same].mean(), sb / ((X - g) ** 2).sum()))
            if vals:
                m = np.mean(vals, 0); L.append(f"| {f} | {w} | {m[0]:+.3f} | {m[1]:.3f} |")
    L.append("")
    # pair identity
    P = {}
    for pp in a.pairs:
        if os.path.exists(pp):
            P.update(json.load(open(pp)))
    if P:
        L += ["## Pair-identity memorisation of the R objective (top-1 true-partner identification among same-shape M2; chance in brackets)", "",
              "| family | checkpoint | original 2,400 training pairs | extra 7,200 pairs (trained on by the 9,600-pair arms only) | held-out pairs (unseen) |", "|---|---|---|---|---|"]
        for f in FAM:
            for w in ("ep050", "best", "cwes", "final"):
                vs = [P[k] for k in P if k.split("|")[1] == w and k.split("|")[0].startswith(FAM[f].replace("{}", "")) and k.split("|")[0][len(FAM[f]) - 2:].isdigit()]
                if vs:
                    c = lambda nm: f"{np.mean([v[nm]['top1'] for v in vs]) * 100:.1f} % ({np.mean([v[nm]['chance'] for v in vs]) * 100:.1f}) rank {np.mean([v[nm]['mean_pct_rank'] for v in vs]):.2f}"   # noqa: E731
                    L.append(f"| {f} | {w} | {c('orig_train')} | {c('extra_train')} | {c('heldout')} |")
                    J[f"pairs|{f}|{w}"] = [max(v["orig_train"]["top1"], v["extra_train"]["top1"]) for v in vs]
        L.append("")
    # decisions
    L += ["# Decision (prespecified)", ""]
    if a.decisions == "exp27h":
        decide_27h(L, J, M, rng)
        open(out / "EXP27h_tables_D_with_64d_heads_and_5_preferences_heldout_and_test.md", "w").write("\n".join(L) + "\n")
        json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
        print("\n".join(L[-40:])); print("->", out)
        return
    if a.decisions == "exp27":
        decide_27(L, J, M, rng)
        open(out / "EXP27_tables_exclusive_routing_2x2_heldout_and_test.md", "w").write("\n".join(L) + "\n")
        json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
        print("\n".join(L[-40:])); print("->", out)
        return
    if a.decisions in ("exp25", "exp25p5"):
        decide_25(L, J, M, rng)
        open(out / ("EXP25_tables_gradient_routing_heldout_and_test.md" if a.decisions == "exp25" else
                    "EXP25p5_tables_gradient_routing_5_prefs_per_step_heldout_and_test.md"), "w").write("\n".join(L) + "\n")
        json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
        print("\n".join(L[-30:])); print("->", out)
        return
    if a.decisions == "exp24":
        decide_24(L, J)
        open(out / "EXP24_tables_conditional_mined_U1_positives_heldout_and_test.md", "w").write("\n".join(L) + "\n")
        json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
        print("\n".join(L[-8:])); print("->", out)
        return
    if a.decisions == "exp14b":
        decide_14b(L, J, contrasts)
        open(out / "EXP14b_tables_more_updates_on_9600_pairs_heldout_and_test.md", "w").write("\n".join(L) + "\n")
        json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
        print("\n".join(L[-12:])); print("->", out)
        return
    gA, gB = J["gap_end"].get("A|R"), J["gap_end"].get("B|R")
    eA, eB = J["best_ep"].get("A|R"), J["best_ep"].get("B|R")
    if gA and gB and len(gA) == len(gB):
        q1 = all(b < a_ for a_, b in zip(gA, gB)) and np.mean(eB) - np.mean(eA) >= 20
        L.append(f"- Q1 R overfitting reduced: gap at end A {np.mean(gA):+.2f} vs B {np.mean(gB):+.2f}; best R epoch A {np.mean(eA):.0f} vs B {np.mean(eB):.0f} → **{'YES' if q1 else 'NO'}**")
    e = J.get("heldout|cwes|R@R|1"); t = J.get("test|cwes|R@R|1")
    if e and t:
        L.append(f"- Q2 R one-shot at cwes, B − A: {efmt(e)} (test {efmt(t)}) → **{'YES' if e['mean'] >= 3 and e['lo'] > 0 and t['mean'] > 0 else 'NO'}**")
    agg, cw = J["rules"].get("B|aggregate mean (current best_)"), J["rules"].get("B|cwes (latest component minimum)")
    if agg and cw:
        close = all(abs(x[0] - y[0]) <= 20 for x, y in zip(agg, cw)); rr = np.mean([y[1]["R"] for y in cw])
        L.append(f"- Q3 common checkpoint in B: aggregate {[x[0] for x in agg]} vs cwes {[y[0] for y in cw]}, R regret at cwes {rr:.2f} → **{'YES' if close or rr <= 0.15 else 'NO'}**")
    rA, rB = J.get("heldout|resp|A|U2|0"), J.get("heldout|resp|B|U2|0")
    if rA and rB:
        ok = rB["mean"] >= rA["mean"] - 1 and rB["mean"] >= 2 and rB["lo"] > 0 and rB["pos_seeds"] == rB["n_seeds"]
        L.append(f"- Q4 U2 steering: A {fmt_eff(rA)}, B {fmt_eff(rB)} → **{'preserved' if ok else 'not preserved'}**")
    u = J.get("heldout|resp|B|U1|0")
    if u:
        L.append(f"- Q5 U1 response in B: {fmt_eff(u)} → **{'YES' if u['mean'] >= 2 and u['lo'] > 0 and u['pos_seeds'] == u['n_seeds'] else 'NO'}**")
    open(out / "EXP14_tables_training_set_size_heldout_and_test.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L[-8:])); print("->", out)


def decide_27h(L, J, M, rng):
    """PRESPECIFIED 2026-12-15 (before any run). Each variant X in {H, Dp5, Hp5} REPRODUCES D iff, held-out, encoder h,
    cwes, mean over seeds:
      own-vertex accuracy  R one-shot >= D - 3;  R full, U1 full, U2 full >= D - 2
      response (own - centroid)  R one-shot >= D - 3;  U1, U2 >= D - 2
      fused representation at the own vertex  U1, U2 >= D - 2   (the Exp09 64-d head caveat: fused U1 lost 6.1)
    TARGET = Hp5 (64-d heads, 5 preferences). If Hp5 fails, H and Dp5 say which change is responsible."""
    VTX = [("R", "R vertex"), ("U1", "U1 vertex"), ("U2", "U2 vertex"), ("C", "centroid"), ("adapter_off", "adapters off")]
    MEAS = [("R", 1, "R one-shot", 3), ("R", 0, "R full", 2), ("U1", 0, "U1 full", 2), ("U2", 0, "U2 full", 2)]
    sv = lambda f, lam, fac, k, lvl="enc": (lambda v: None if v is None else v.mean(1))(M(f, "cwes", lam, fac, k, "heldout", level=lvl))  # noqa: E731
    L += ["## Preference-response matrix (encoder h, held-out, mean over seeds)", "",
          "| model | measure | " + " | ".join(n for _, n in VTX) + " | own − centroid |", "|---|---|" + "---|" * (len(VTX) + 1)]
    for f in FAM_27H:
        for fac, k, nm, _ in MEAS:
            cells = [(lambda v: "–" if v is None else f"{v.mean():.1f}")(sv(f, lam, fac, k)) for lam, _ in VTX]
            o, c = sv(f, fac, fac, k), sv(f, "C", fac, k)
            cells.append("–" if o is None or c is None else f"{(o - c).mean():+.1f}")
            L.append(f"| {f} | {nm} | " + " | ".join(cells) + " |")
    L += ["", "## Reproduction of D (rules fixed before results)", "",
          "| variant | measure | own X / D | response X / D | fused own X / D | pass |", "|---|---|---|---|---|---|"]
    for X in ("H", "Dp5", "Hp5"):
        if sv(X, "U1", "U1", 0) is None or sv("D", "U1", "U1", 0) is None:
            L.append(f"| {X} | incomplete | | | | – |"); continue
        ok = True
        for fac, k, nm, tol in MEAS:
            ox, od = sv(X, fac, fac, k).mean(), sv("D", fac, fac, k).mean()
            rx, rd = (sv(X, fac, fac, k) - sv(X, "C", fac, k)).mean(), (sv("D", fac, fac, k) - sv("D", "C", fac, k)).mean()
            p = ox >= od - tol and (nm == "R full" or rx >= rd - tol)
            fu = ""
            if fac in ("U1", "U2"):
                fx, fd = sv(X, fac, fac, k, "none"), sv("D", fac, fac, k, "none")
                if fx is not None and fd is not None:
                    fu = f"{fx.mean():.1f} / {fd.mean():.1f}"; p = p and fx.mean() >= fd.mean() - 2
            ok = ok and p
            L.append(f"| {X} | {nm} | {ox:.1f} / {od:.1f} | {rx:+.1f} / {rd:+.1f} | {fu} | {'YES' if p else 'NO'} |")
        J[f"exp27h|{X}"] = dict(reproduces=ok)
        L.append(f"| **{X}** | **verdict** | | | | **{'REPRODUCES D' if ok else 'does not reproduce D'}** |")
    L.append("")


def decide_27(L, J, M, rng):
    VTX = [("R", "R vertex"), ("U1", "U1 vertex"), ("U2", "U2 vertex"), ("C", "centroid"), ("adapter_off", "adapters off")]
    MEAS = [("R", 1, "R one-shot"), ("R", 0, "R full"), ("U1", 0, "U1 full"), ("U2", 0, "U2 full")]
    seedv = lambda f, lam, fac, k, lvl="enc": (lambda v: None if v is None else v.mean(1))(M(f, "cwes", lam, fac, k, "heldout", level=lvl))  # noqa: E731
    L += ["## Preference-response matrix (encoder h, held-out, mean over seeds): factor accuracy at every vertex, the centroid and adapters off", "",
          "| model | measure | " + " | ".join(n for _, n in VTX) + " | own − centroid |", "|---|---|" + "---|" * (len(VTX) + 1)]
    for f in FAM:
        for fac, k, nm in MEAS:
            cells = []
            for lam, _ in VTX:
                v = seedv(f, lam, fac, k); cells.append("–" if v is None else f"{v.mean():.1f}")
            o, c = seedv(f, fac, fac, k), seedv(f, "C", fac, k)
            r_ = None if o is None or c is None else (o - c.reindex(o.index))
            cells.append("–" if r_ is None else f"{r_.mean():+.1f} (s {r_.std(ddof=1) if len(r_) > 1 else 0:.1f})")
            L.append(f"| {f} | {nm} | " + " | ".join(cells) + " |")
    L += ["", "## Individual heads and fused representation at the own vertex / centroid (held-out, full labels; R one-shot)", "",
          "| model | r1 head R k=1 own / C | u1 head U1 own / C | u2 head U2 own / C | fused U1 own / C | fused U2 own / C |", "|---|---|---|---|---|---|"]
    mv = lambda f, lam, fac, k, lvl: (lambda v: "–" if v is None else f"{v.mean():.1f}")(seedv(f, lam, fac, k, lvl))   # noqa: E731
    for f in FAM:
        L.append(f"| {f} | {mv(f, 'R', 'R', 1, 'r1')} / {mv(f, 'C', 'R', 1, 'r1')} | {mv(f, 'U1', 'U1', 0, 'u1')} / {mv(f, 'C', 'U1', 0, 'u1')} | "
                 f"{mv(f, 'U2', 'U2', 0, 'u2')} / {mv(f, 'C', 'U2', 0, 'u2')} | {mv(f, 'U1', 'U1', 0, 'none')} / {mv(f, 'C', 'U1', 0, 'none')} | "
                 f"{mv(f, 'U2', 'U2', 0, 'none')} / {mv(f, 'C', 'U2', 0, 'none')} |")

    def boot(a_, b_):
        a_, b_ = np.asarray(a_, float), np.asarray(b_, float)
        bs = [rng.choice(a_, len(a_)).mean() - rng.choice(b_, len(b_)).mean() for _ in range(4000)]
        return dict(mean=float(a_.mean() - b_.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    L += ["", "## Exp27 decisions (rules fixed before results)", ""]
    for X, ref in (("B", "A"), ("D", "C")):
        if seedv(X, "U1", "U1", 0) is None or seedv(ref, "U1", "U1", 0) is None:
            L.append(f"- {X} vs {ref}: incomplete — no decision"); continue
        L += [f"### {X} vs {ref} (exclusive routing {'without' if X == 'B' else 'with'} mining)", "",
              "| measure | response X / ref | Δ response (CI) | Δ centroid | Δ own vertex | genuine gain | quality kept |", "|---|---|---|---|---|---|---|"]
        gen, qual = 0, True
        for fac, k, nm in MEAS:
            ox, cx, orf, crf = seedv(X, fac, fac, k), seedv(X, "C", fac, k), seedv(ref, fac, fac, k), seedv(ref, "C", fac, k)
            rx, rr = (ox - cx).values, (orf - crf).values
            d = boot(rx, rr); dc = float(cx.mean() - crf.mean()); do = float(ox.mean() - orf.mean())
            g = d["mean"] >= 2 and d["lo"] > 0 and dc >= -2 and do >= -2
            q = True if k == 1 else do >= -2
            gen += g; qual = qual and q
            L.append(f"| {nm} | {rx.mean():+.1f} / {rr.mean():+.1f} | {d['mean']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}] | {dc:+.1f} | {do:+.1f} | {'YES' if g else 'no'} | {'–' if k == 1 else ('YES' if q else 'NO')} |")
        v = gen >= 2 and qual
        L += ["", f"- **{X} vs {ref}: {gen}/4 genuine steering gains; quality {'kept' if qual else 'NOT kept'} → {'EXCLUSIVE ROUTING IMPROVES SPECIALISATION' if v else 'no improvement by the rule'}**", ""]
        J[f"exp27|{X}-{ref}"] = dict(genuine=gen, quality=qual, verdict=v)
    for X, ref, nm in (("D", "B", "mining under exclusive routing"), ("D", "Rh", "exclusive routing vs mined-term-only routing (Rh)")):
        if seedv(X, "U1", "U1", 0) is None or seedv(ref, "U1", "U1", 0) is None:
            continue
        cells = []
        for fac, k, mn in MEAS:
            ox, orf = seedv(X, fac, fac, k), seedv(ref, fac, fac, k)
            rx = (ox - seedv(X, "C", fac, k)).values; rr = (orf - seedv(ref, "C", fac, k)).values
            cells.append(f"{mn}: own {ox.mean() - orf.mean():+.1f}, response {rx.mean() - rr.mean():+.1f}")
        L.append(f"- {X} − {ref} ({nm}): " + "; ".join(cells))


def decide_25(L, J, M, rng):
    L.insert(len(L) - 2, "")
    hdr = ["## Head-level and adapter-off accessibility (cwes, held-out, full labels; mean over seeds)", "",
           "| family | U1@U1 enc | U1@C enc | U1@R-vertex enc | U1@adapters-off | u1 head @U1 / @C / @R | fused @U1 / @C | r1 head R@R k=1 | R@R k=1 enc | U2@U2 / U2@C |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    mv = lambda *a_, **k: (lambda v: "–" if v is None else f"{v.values.mean():.1f}")(M(*a_, **k))           # noqa: E731
    for f in FAM:
        hdr.append(f"| {f} | {mv(f, 'cwes', 'U1', 'U1', 0, 'heldout')} | {mv(f, 'cwes', 'C', 'U1', 0, 'heldout')} | {mv(f, 'cwes', 'R', 'U1', 0, 'heldout')} | "
                   f"{mv(f, 'cwes', 'adapter_off', 'U1', 0, 'heldout')} | {mv(f, 'cwes', 'U1', 'U1', 0, 'heldout', level='u1')} / {mv(f, 'cwes', 'C', 'U1', 0, 'heldout', level='u1')} / "
                   f"{mv(f, 'cwes', 'R', 'U1', 0, 'heldout', level='u1')} | {mv(f, 'cwes', 'U1', 'U1', 0, 'heldout', level='none')} / {mv(f, 'cwes', 'C', 'U1', 0, 'heldout', level='none')} | "
                   f"{mv(f, 'cwes', 'R', 'R', 1, 'heldout', level='r1')} | {mv(f, 'cwes', 'R', 'R', 1, 'heldout')} | {mv(f, 'cwes', 'U2', 'U2', 0, 'heldout')} / {mv(f, 'cwes', 'C', 'U2', 0, 'heldout')} |")
    L.extend(hdr + [""])
    L.append("## Exp25 decisions")
    B0 = lambda lam, fac, k=0: (lambda v: None if v is None else float(v.values.mean()))(M("B0", "cwes", lam, fac, k, "heldout"))   # noqa: E731
    Av = lambda lam, fac, k=0: (lambda v: None if v is None else float(v.values.mean()))(M("A", "cwes", lam, fac, k, "heldout"))    # noqa: E731
    for X in ("Rh", "Ra"):
        Xv = lambda lam, fac, k=0, lvl="enc": (lambda v: None if v is None else float(v.values.mean()))(M(X, "cwes", lam, fac, k, "heldout", level=lvl))  # noqa: E731
        if Xv("U1", "U1") is None:
            L.append(f"- {X}: incomplete — no decision"); continue
        r1 = paired(M(X, "cwes", "U1", "U1", 0, "heldout"), M(X, "cwes", "C", "U1", 0, "heldout"), rng)
        rh = paired(M(X, "cwes", "U1", "U1", 0, "heldout", level="u1"), M(X, "cwes", "C", "U1", 0, "heldout", level="u1"), rng)
        q1 = bool(r1) and r1["mean"] >= 2 and r1["lo"] > 0 and r1["pos_seeds"] == r1["n_seeds"]
        q2 = Xv("U1", "U1") >= Av("U1", "U1") - 5 and Xv("U1", "U1") - B0("U1", "U1") >= 15
        q3 = Xv("R", "R", 1) >= B0("R", "R", 1) - 3
        r2 = paired(M(X, "cwes", "U2", "U2", 0, "heldout"), M(X, "cwes", "C", "U2", 0, "heldout"), rng)
        q4 = bool(r2) and r2["mean"] >= 2 and r2["lo"] > 0 and r2["pos_seeds"] == r2["n_seeds"]
        r5 = paired(M(X, "cwes", "U1", "U1", 0, "heldout"), M(X, "cwes", "adapter_off", "U1", 0, "heldout"), rng)
        q5 = bool(r5) and r5["mean"] >= 5 and r5["lo"] > 0
        q6 = Xv("C", "U1") >= B0("C", "U1") - 2 and Xv("R", "U1") >= B0("R", "U1") - 2
        L += [f"### {X}",
              f"- Q1 U1 steering (encoder): {fmt_eff(r1) if r1 else '–'} → **{'YES' if q1 else 'NO'}**  (u1 head: {fmt_eff(rh) if rh else '–'})",
              f"- Q2 learning kept: U1@U1 {Xv('U1', 'U1'):.1f} vs A {Av('U1', 'U1'):.1f}, B0 {B0('U1', 'U1'):.1f} → **{'YES' if q2 else 'NO'}**",
              f"- Q3 R one-shot: {Xv('R', 'R', 1):.1f} vs B0 {B0('R', 'R', 1):.1f} (A {Av('R', 'R', 1):.1f}) → **{'YES' if q3 else 'NO'}**",
              f"- Q4 U2 steering: {fmt_eff(r2) if r2 else '–'} → **{'YES' if q4 else 'NO'}**",
              f"- Q5 adapter-borne U1 (U1 vertex − adapters off): {fmt_eff(r5) if r5 else '–'} → **{'YES' if q5 else 'NO'}**",
              f"- Q6 not manufactured: U1@C {Xv('C', 'U1'):.1f}, U1@R-vertex {Xv('R', 'U1'):.1f} vs B0 {B0('C', 'U1'):.1f} / {B0('R', 'U1'):.1f} → **{'YES' if q6 else 'NO'}**",
              f"- **{'STEERING ACHIEVED' if (q1 and q2 and q6) else 'no steering'}**"]
        J[f"exp25|{X}"] = dict(q1=q1, q2=q2, q3=q3, q4=q4, q5=q5, q6=q6)
    if all(not J.get(f"exp25|{X}", {}).get("q1", True) for X in ("Rh", "Ra")) and all(f"exp25|{X}" in J for X in ("Rh", "Ra")):
        L.append("- **Routing is not sufficient in either arm: the preference formulation itself must be reconsidered.**")


def decide_24(L, J):
    e, t = J.get("heldout|M-B|cwes|U1@U1|0"), J.get("test|M-B|cwes|U1@U1|0")
    if e and t:
        L.append(f"- Q1 U1 accessibility M − B: {efmt(e)} (test {efmt(t)}) → **{'YES' if e['mean'] >= 5 and e['lo'] > 0 and t['mean'] > 0 else 'NO'}**")
    u, ub = J.get("heldout|resp|M|U1|0"), J.get("heldout|resp|B|U1|0")
    if u:
        ok = u["mean"] >= 2 and u["lo"] > 0 and u["pos_seeds"] == u["n_seeds"]
        L.append(f"- Q2 U1 STEERING (U1 vertex − C) in M: {fmt_eff(u)} (B {fmt_eff(ub) if ub else '–'}) → **{'YES' if ok else 'NO'}**")
    r, rb = J.get("heldout|resp|M|U2|0"), J.get("heldout|resp|B|U2|0")
    if r and rb:
        ok = r["mean"] >= 2 and r["lo"] > 0 and r["pos_seeds"] == r["n_seeds"] and r["mean"] >= rb["mean"] - 1
        L.append(f"- Q3 U2 steering kept: M {fmt_eff(r)} vs B {fmt_eff(rb)} → **{'YES' if ok else 'NO'}**")
    r1, ra = J.get("heldout|M-B|cwes|R@R|1"), J.get("heldout|M-B|cwes|R@R|0")
    if r1 and ra:
        L.append(f"- Q4 R not hurt: R k=1 M − B {efmt(r1)}, R full {efmt(ra)} → **{'YES' if r1['mean'] >= -3 and ra['mean'] >= -1 else 'NO'}**")
    if not (e and u):
        L.append("- incomplete — no decision")


def decide_14b(L, J, contrasts):
    e = J.get("heldout|B4-B|cwes|U2@U2|0"); t = J.get("test|B4-B|cwes|U2@U2|0"); ea = J.get("heldout|B4-A|cwes|U2@U2|0")
    if e and ea:
        v = "RESTORED" if e["mean"] >= 3 and e["lo"] > 0 and ea["mean"] >= -1 else ("IMPROVED" if e["lo"] > 0 else "NOT RESTORED")
        L.append(f"- P1 U2@U2 full at cwes: B4 − B {efmt(e)} (test {efmt(t)}); B4 − A {efmt(ea)} → **{v}**")
    g = J["gap_end"].get("B4|R"); pr = J.get("pairs|B4|cwes"); r1 = J.get("heldout|B4-B|cwes|R@R|1")
    if g and r1:
        ok = all(x <= 0.5 for x in g) and (pr is None or all(x <= 0.10 for x in pr)) and r1["mean"] > -3
        L.append(f"- P2 R not re-overfit: B4 final L_R gaps {[round(x, 2) for x in g]}, training-pair identification at cwes "
                 f"{'–' if pr is None else [f'{x * 100:.1f} %' for x in pr]}, R k=1 B4 − B {efmt(r1)} → **{'YES' if ok else 'NO'}**")
    for f in ("B", "B2", "B4"):
        cv = {c: J["conv"].get(f"{f}|{c}") for c in K}
        if all(cv.values()):
            L.append(f"- P3 convergence {f}: " + ", ".join(f"L_{c} {np.mean(v) * 100:.2f} % (max {np.max(v) * 100:.2f})" for c, v in cv.items())
                     + f" → **{'converged' if all(np.max(v) <= 0.01 for v in cv.values()) else 'not converged'}**")
    r = J.get("heldout|resp|B4|U2|0"); rb = J.get("heldout|resp|B|U2|0")
    if r:
        L.append(f"- P4 U2 steering B4: {fmt_eff(r)} (B {fmt_eff(rb) if rb else '–'}) → **{'YES' if r['mean'] >= 2 and r['lo'] > 0 and r['pos_seeds'] == r['n_seeds'] else 'NO'}**")
    u = J.get("heldout|B4-B|cwes|U1@U1|0"); ur = J.get("heldout|resp|B4|U1|0")
    if u and ur:
        L.append(f"- P5 U1: U1@U1 full B4 − B {efmt(u)}; U1 response in B4 {fmt_eff(ur)} → "
                 f"**{'YES' if ur['mean'] >= 2 and ur['lo'] > 0 and ur['pos_seeds'] == ur['n_seeds'] else 'NO'}**")


if __name__ == "__main__":
    main()
