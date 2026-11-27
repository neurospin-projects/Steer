"""Exp09 follow-ups: prespecified capacity checks of the preference-independent STEER model.

Candidates (--candidate, size key <latent>x<proj>[h<head hidden>]): 128x64 (encoder 128, heads 128->128->64,
checked 2026-11-27: failed (a) on fused-head U1) and 512x64h128 (encoder 512, heads 512->128->64, fused 192-d;
same rule, fixed before its results). <cand> below = the candidate.

Question: does <cand> keep substantially more factor information than 64/32 while being smaller than 512/256?
Inputs: probe.py --exp exp09 rows of the `off` arm (best-validation checkpoints) at 512/256 (Exp08 checkpoints
re-probed), 64/32 (Exp09 pilot) and <cand> (this follow-up), from one or more probe directories.
Representations: encoder output h (latent-d per modality: R<-M1, U1<-M1, U2<-M2) and the fixed fused heads
`none` = [R^; u1; u2] (3 x d_head). Same train / val / probe protocol and matched label draws
as Exp08-09. Every table is given on the held-out 3000 and on the small test 200.

Differences between sizes compare DIFFERENT trained models, so they are unpaired over training seeds (the
seed numbers are not matched units) and matched only over label draws: delta = mean over seeds of A minus
mean over seeds of B, 95% CI from a bootstrap that resamples the seeds of each size independently and the
shared draws jointly.

DECISION RULE (fixed before the <cand> results exist; applied to the held-out 3000 only; the small test 200
is reported as a confirmation and plays no part in the decision; R 1-shot is supplementary and not in the rule):
  primary cells = {encoder h, fused heads} x {R, U1, U2} x {k=25, full}   (12 cells)
  (a) PRESERVES vs 512/256 : every primary cell has mean(<cand>) - mean(512/256) >= -2.0 points
  (b) BETTER than 64/32    : on every primary cell where 64/32 is > 2.0 points below 512/256, <cand> recovers at
                             least half of that gap, and on U1 full (encoder h) the <cand> - 64/32 CI excludes 0
  ACCEPT <cand> as the fixed architecture for Exp10 iff (a) and (b).
Neither evaluation set is untouched (both were read in Exp08-09); the completed method needs a fresh
evaluation set generated with new seeds, which this check does not use.

    python3 steer_v2/exp09_training_capacity/analyze_off_sizes.py --probes <dir_20261127_probes> <dir_off128_probes> --out <dir>
"""
import argparse
import glob
import json
import os
import pathlib

import numpy as np
import pandas as pd

SIZES = ["512x256", "64x32"]
CAND = "128x64"
ENC = {"R": ("m1", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}
PRIMARY = [("R", 25), ("R", 0), ("U1", 25), ("U1", 0), ("U2", 25), ("U2", 0)]
SUPP = [("R", 1)]
LEVELS = {"enc": "encoder output h", "none": "fused heads [R^;u1;u2] (3 x d_head)"}
SPLITS = [("heldout", "Held-out test set (3000 records) — decision set"),
          ("test", "Small test set (200 records, records[2600:2800]) — confirmation only")]
TOL = 2.0
B = 4000


def kl(k):
    return "all" if k == 0 else f"k={k}"


def load(dirs):
    rows = []
    for p in dirs:
        for f in sorted(glob.glob(os.path.join(p, "*", "probes.json"))):
            rows += json.load(open(f))
    d = pd.DataFrame(rows)
    d = d[(d.arm == "off") & (d.which == "best")].copy()
    d["readout"] = d["readout"].fillna("enc")
    d["draw"] = d["draw"].fillna(-1).astype(int)
    hh = d["head_hidden"] if "head_hidden" in d else d["latent_dim"]
    hh = hh.fillna(d["latent_dim"]).astype(int)
    d["size"] = (d["latent_dim"].astype(int).astype(str) + "x" + d["proj_dim"].astype(int).astype(str)
                 + np.where(hh != d["latent_dim"].astype(int), "h" + hh.astype(str), ""))
    return d


def M(d, size, level, f, k, split):
    """[seed, draw] accuracy (%)."""
    rep, fac = ENC[f] if level == "enc" else ("z", f)
    q = d[(d["size"] == size) & (d.readout == level) & (d.rep == rep) & (d.factor == fac) & (d.k == k)]
    if level == "none":
        q = q[q.lam == q.lam.iloc[0]] if len(q) else q        # off: one pass, lambda-free
    if len(q) == 0:
        return None
    return q.pivot_table(index="seed", columns="draw", values=split, aggfunc="mean") * 100


def absfmt(A):
    if A is None:
        return "–"
    sm = A.mean(axis=1)
    s = f"{A.values.mean():.1f} (s {sm.std(ddof=1):.1f}" if len(sm) > 1 else f"{A.values.mean():.1f} ("
    return s + (f", d {A.std(axis=1, ddof=1).mean():.1f})" if A.shape[1] > 1 else ")")


def delta(A, Bm, rng):
    """unpaired over seeds, matched over draws; returns mean, CI, seed sds."""
    if A is None or Bm is None:
        return None
    dr = A.columns.intersection(Bm.columns)
    a, b = A[dr].values, Bm[dr].values
    m = a.mean() - b.mean()
    K = len(dr)
    ia = rng.integers(0, a.shape[0], (B, a.shape[0])); ib = rng.integers(0, b.shape[0], (B, b.shape[0]))
    di = rng.integers(0, K, (B, K))
    va = np.stack([a[ia[i]][:, di[i]].mean() for i in range(B)])
    vb = np.stack([b[ib[i]][:, di[i]].mean() for i in range(B)])
    lo, hi = np.percentile(va - vb, [2.5, 97.5])
    return dict(mean=float(m), lo=float(lo), hi=float(hi))


def efmt(e):
    return "–" if e is None else f"{e['mean']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidate", default="128x64")
    a = ap.parse_args()
    global CAND
    CAND = a.candidate
    sizes = ["512x256", CAND, "64x32"]
    d = load(a.probes)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    present = [s for s in sizes if (d["size"] == s).any()]
    seeds = {s: sorted(d[d["size"] == s].seed.unique().tolist()) for s in present}
    L = [f"# EXP09 follow-up — {CAND} capacity check of the preference-independent STEER model", "",
         f"Prespecified check (rule in analyze_off_sizes.py, fixed before the {CAND} results). Arm `off` (no preference "
         "anywhere), best-validation checkpoints. Cells: mean (s = training-seed sd, d = label-draw sd). Δ = mean(A) − "
         "mean(B), unpaired over training seeds, matched label draws, 95% bootstrap CI. Decision on the held-out 3000; "
         "the small test 200 is confirmation only. R k=1 is supplementary.", "",
         "Seeds per size: " + ", ".join(f"{s}: {seeds[s]}" for s in present), "",
         "| size | encoder h dim | head layers | fused z dim |", "|---|---|---|---|"]
    for s in present:
        lat, rest = s.split("x"); prj, hid = (rest.split("h") + [lat])[:2]
        L.append(f"| {s} | {lat} | {lat} → {hid} → {prj} | {3 * int(prj)} |")
    L.append("")
    J = {}
    for split, title in SPLITS:
        L += [f"# {title}", ""]
        for level, lname in LEVELS.items():
            cols = PRIMARY + SUPP
            L += [f"## Absolute accuracy — {lname}", "",
                  "| size | " + " | ".join(f"{f} {kl(k)}" + (" (supp.)" if (f, k) in SUPP else "") for f, k in cols) + " |",
                  "|---|" + "---|" * len(cols)]
            for s in present:
                L.append(f"| {s} | " + " | ".join(absfmt(M(d, s, level, f, k, split)) for f, k in cols) + " |")
            L += ["", f"## Differences — {lname}", "",
                  "| comparison | " + " | ".join(f"{f} {kl(k)}" for f, k in cols) + " |", "|---|" + "---|" * len(cols)]
            for A_, B_ in ((CAND, "512x256"), (CAND, "64x32"), ("64x32", "512x256")):
                cells = []
                for f, k in cols:
                    e = delta(M(d, A_, level, f, k, split), M(d, B_, level, f, k, split), rng)
                    J.setdefault(split, {})[f"{level}|{f}|{kl(k)}|{A_}-{B_}"] = e
                    cells.append(efmt(e))
                L.append(f"| {A_} − {B_} | " + " | ".join(cells) + " |")
            L += ["", f"Share of the 64/32 → 512/256 gap recovered by {CAND} (only where 64/32 is > 2 points below 512/256):", ""]
            rec = []
            for f, k in cols:
                g = J[split].get(f"{level}|{f}|{kl(k)}|64x32-512x256"); r = J[split].get(f"{level}|{f}|{kl(k)}|{CAND}-64x32")
                if g and r and g["mean"] < -TOL:
                    rec.append(f"{f} {kl(k)}: {r['mean'] / -g['mean'] * 100:.0f}%")
            L += ["- " + ("; ".join(rec) if rec else "no cell where 64/32 lost more than 2 points"), ""]
    # decision (held-out only)
    H = J.get("heldout", {})
    if not all(H.get(f"{lv}|{f}|{kl(k)}|{CAND}-512x256") for lv in LEVELS for f, k in PRIMARY):
        L += ["# Decision", "", f"{CAND} results incomplete — no decision."]
    else:
        fa = [f"{lv} {f} {kl(k)} ({H[f'{lv}|{f}|{kl(k)}|{CAND}-512x256']['mean']:+.1f})" for lv in LEVELS for f, k in PRIMARY
              if H[f"{lv}|{f}|{kl(k)}|{CAND}-512x256"]["mean"] < -TOL]
        fb = []
        for lv in LEVELS:
            for f, k in PRIMARY:
                g, r = H[f"{lv}|{f}|{kl(k)}|64x32-512x256"], H[f"{lv}|{f}|{kl(k)}|{CAND}-64x32"]
                if g["mean"] < -TOL and r["mean"] < 0.5 * -g["mean"]:
                    fb.append(f"{lv} {f} {kl(k)} (recovers {r['mean']:+.1f} of {-g['mean']:.1f})")
        u = H[f"enc|U1|all|{CAND}-64x32"]
        if u["lo"] <= 0:
            fb.append(f"enc U1 all: {CAND} − 64/32 = {efmt(u)}, CI includes 0")
        ok = not fa and not fb
        L += ["# Decision (prespecified rule, held-out 3000)", "",
              f"- (a) preserves vs 512/256 (every primary cell ≥ −{TOL} points): " + ("PASS" if not fa else "FAIL — " + "; ".join(fa)),
              f"- (b) better than 64/32 (≥ half of every > {TOL}-point gap recovered; U1 full encoder CI > 0): " + ("PASS" if not fb else "FAIL — " + "; ".join(fb)),
              f"- **{'ACCEPT' if ok else 'DO NOT ACCEPT'} {CAND} as the fixed architecture for Exp10** (by the rule; see the report for context)"]
        J["decision"] = dict(a_fail=fa, b_fail=fb, accept=ok)
    open(out / f"EXP09_followup_tables_{CAND}_capacity_check_heldout_and_test.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(out / "summary.json", "w"), indent=1)
    print("\n".join(L[-5:])); print("->", out)


if __name__ == "__main__":
    main()
