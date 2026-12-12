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
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cfg = {f: {s: json.load(open(os.path.join(a.root, "checkpoints", p.format(s), "config.json"))) for s in SEEDS
               if os.path.exists(os.path.join(a.root, "checkpoints", p.format(s), "config.json"))} for f, p in FAM.items()}
    logs = {f: {s: json.load(open(os.path.join(a.root, "checkpoints", FAM[f].format(s), "train_log.json"))) for s in cfg[f]} for f in FAM}
    L = ["# EXP14 tables — training-set size (2,400 vs 9,600 independent pairs) at equal optimiser updates", "",
         "B_all conditional STEER, PaLoRA schedule, 200 epochs × 18 updates of 128 pairs for both; B draws its 2,400 pairs per epoch from 9,600. "
         "Held-out 3000 | small test 200. Probes fit on the original 2,400 labels unless marked probeX.", ""]
    # exposure / compute
    L += ["## Sample exposure and compute", "", "| family | unique training pairs | optimiser updates | pairs processed | exposures per pair | minutes |", "|---|---|---|---|---|---|"]
    for f, n in (("A", 2400), ("B", 9600)):
        if cfg[f]:
            st = np.mean([c.get("steps", 3600) for c in cfg[f].values()]); mi = np.mean([c["minutes"] for c in cfg[f].values()])
            L.append(f"| {f} | {n} | {st:.0f} | {st * 128:,.0f} | {st * 128 / n:.0f} | {mi:.0f} |")
    L.append("")
    # dynamics
    L += ["## Loss dynamics (each component at its own vertex; mean over seeds)", "",
          "| family | component | best val epoch (5-ep mean) | val at min | val at end | train at end | gap at min → end |", "|---|---|---|---|---|---|---|"]
    J = {"gap_end": {}, "best_ep": {}}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for f in FAM:
        for j, comp in enumerate(K):
            rows = []
            for s, lg in logs[f].items():
                v, t = curves(lg, "val")[comp], curves(lg, "train_eval")[comp]
                e = int(np.argmin(ma(v)))
                rows.append((e + 1, ma(v)[e], v[-1], t[-1], v[e] - t[e], v[-1] - t[-1]))
                ax[j].plot(np.arange(1, len(v) + 1), v, color="C3" if f == "B" else "C0", lw=0.8, ls="-", alpha=0.8, label=f"{f} val" if s == 42 else None)
                ax[j].plot(np.arange(1, len(t) + 1), t, color="C3" if f == "B" else "C0", lw=0.8, ls=":", alpha=0.8, label=f"{f} train" if s == 42 else None)
                J["gap_end"].setdefault(f"{f}|{comp}", []).append(v[-1] - t[-1]); J["best_ep"].setdefault(f"{f}|{comp}", []).append(e + 1)
            if rows:
                m = np.array(rows).mean(0)
                L.append(f"| {f} | L_{comp} | {m[0]:.0f} | {m[1]:.3f} | {m[2]:.3f} | {m[3]:.3f} | {m[4]:+.3f} → {m[5]:+.3f} |")
            ax[j].set_title(f"L_{comp} at its own vertex (A blue, B red; solid val, dotted train)"); ax[j].set_xlabel("epoch")
    ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "loss_dynamics_A_vs_B.png", dpi=130); plt.close(fig)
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

    def M(f, w, lam, fac, k, split, level="enc", pt="orig"):
        rep, ff = ENC[fac] if level == "enc" else ("z", fac)
        q = D[(D.fam == f) & (D.which == w) & (D.readout == level) & (D.probe_train == pt) & (D.rep == rep) & (D.factor == ff) & (D.k == k)]
        q = q[q.lam == (lam if lam == "adapter_off" else lam_key(PREFS[lam] if isinstance(lam, str) else lam))]
        return None if len(q) == 0 else q.pivot_table(index="seed", columns="draw", values=split, aggfunc="mean") * 100
    cols = [("R", "R", 1), ("R", "R", 25), ("R", "R", 0), ("U1", "U1", 25), ("U1", "U1", 0), ("U2", "U2", 25), ("U2", "U2", 0), ("C", "U2", 0), ("C", "U1", 0)]
    for split, title in (("heldout", "held-out 3000"), ("test", "small test 200")):
        L += [f"## Factor accessibility over training ({title}; encoder h at the factor's own vertex unless C)", "",
              "| family | checkpoint | " + " | ".join(f"{fac}@{lam} {'all' if k == 0 else f'k={k}'}" for lam, fac, k in cols) + " |", "|---|---|" + "---|" * len(cols)]
        for f in FAM:
            for w in CKS:
                cells = [fmt_abs(stats(M(f, w, lam, fac, k, split))) for lam, fac, k in cols]
                if any(c != "–" for c in cells):
                    L.append(f"| {f} | {w} | " + " | ".join(cells) + " |")
        L += ["", f"## B − A at matched checkpoints ({title})", "", "| checkpoint | " + " | ".join(f"{fac}@{lam} {'all' if k == 0 else f'k={k}'}" for lam, fac, k in cols) + " |",
              "|---|" + "---|" * len(cols)]
        for w in CKS:
            cells = []
            for lam, fac, k in cols:
                e = unpaired(M("B", w, lam, fac, k, split), M("A", w, lam, fac, k, split), rng)
                J[f"{split}|{w}|{fac}@{lam}|{k}"] = e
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
    if a.pairs and os.path.exists(a.pairs):
        P = json.load(open(a.pairs))
        L += ["## Pair-identity memorisation of the R objective (top-1 true-partner identification among same-shape M2; chance in brackets)", "",
              "| family | checkpoint | original training pairs (seen by A and B) | extra pairs (seen only by B) | held-out pairs (unseen) |", "|---|---|---|---|---|"]
        for f in FAM:
            for w in ("ep050", "best", "cwes", "final"):
                vs = [P[k] for k in P if k.split("|")[1] == w and k.split("|")[0].startswith(FAM[f].replace("{}", "")) and k.split("|")[0][len(FAM[f]) - 2:].isdigit()]
                if vs:
                    c = lambda nm: f"{np.mean([v[nm]['top1'] for v in vs]) * 100:.1f} % ({np.mean([v[nm]['chance'] for v in vs]) * 100:.1f}) rank {np.mean([v[nm]['mean_pct_rank'] for v in vs]):.2f}"   # noqa: E731
                    L.append(f"| {f} | {w} | {c('orig_train')} | {c('extra_train')} | {c('heldout')} |")
        L.append("")
    # decisions
    L += ["# Decision (prespecified)", ""]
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


if __name__ == "__main__":
    main()
