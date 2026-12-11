"""Exp10 steps 3-4: does stochastic preference training (B) give the conditional STEER model intrinsic steering
that the original all-preference averaging (A) does not?

Families (512/256, best-validation checkpoints unless stated; tags from probe.py rows):
    A      exp08_cond_s*         original STEER: mean over the 15 annealed grid preferences every step
    B      exp10_cond_stoch_s*   one preference sampled per step from the same annealed grid, same batches/steps
    fixed  exp08_fixed_<v>_s*    separately trained models, the specialisation ceiling
    off    exp08_off_s*          preference-independent model
A, fixed and off come from the Exp09 re-probe (same protocol); B from probe.py --exp exp10. Fixed-dimension
representations only: encoder output h (R<-M1, U1<-M1, U2<-M2) and the fused heads `none` (768-d); the adaptive
`dim` read-out is never used. Every table on the held-out 3000 and the small test 200.

Effects: vertex - centroid within a family is paired on (seed, draw); B - A compares different models, so it is
unpaired over training seeds and matched over label draws (bootstrap 95% CI, seeds and draws resampled).

DECISION RULE (fixed before any B result exists; held-out 3000 decides, small test 200 confirms; full supervision
on the encoder output is primary, k=25 and fused heads secondary, R k=1 supplementary):
  B shows STRONGER INTRINSIC STEERING iff for U1 or U2 (each judged separately):
    (1) B's targeted response (acc at the vertex - acc at the centroid, own factor) >= +2.0 points,
        CI excludes 0, positive in 3/3 seeds;
    (2) B's response exceeds A's: B - A difference in targeted response has a CI above 0;
    (3) specificity: B's targeted response exceeds the mean of its off-target responses at that vertex;
    (4) not bought with quality: B's centroid accuracy is within 2.0 points of A's on every factor.
  Noisy optimisation is not steering: a larger seed sd or a lower centroid accuracy with no targeted,
  specific response counts as failure.
Objective-level companion (validation, no test data): specialisation-gap closure at each vertex v,
  (L_A(v) - L_B(v)) / (L_A(v) - L_fixed(v)), from the training logs (the arm's loss at preference v).
Representation collapse: mean per-image cosine and linear CKA between h(vertex) and h(centroid) on held-out
images (probe feats), and cross-preference probe transfer (fit at lambda_a, evaluate at lambda_b).

    python3 steer_v2/exp10_conditional_training/analyze_regimes.py --probes <exp09 20261127_probes> <exp10 probes> --ckpts <checkpoints> --out <dir>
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
from common import PREFS, lam_key                              # noqa: E402

VERT, NAMES = ["R", "U1", "U2"], ["R", "U1", "U2", "C"]
ENC = {"R": ("m1", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}
FLAB = {"R": "R←M1", "U1": "U1←M1", "U2": "U2←M2"}
METRICS = [("R", 0), ("U1", 0), ("U2", 0), ("R", 25), ("U1", 25), ("U2", 25), ("R", 1)]
SPLITS = [("heldout", "Held-out test set (3000 records) — decision set"),
          ("test", "Small test set (200 records) — confirmation only")]
TOL, MIN_RESP, B = 2.0, 2.0, 4000


def kl(k):
    return "all" if k == 0 else f"k={k}"


def family(tag):
    if tag.startswith("exp10_cond_stoch"):
        return "B"
    if tag.startswith("exp08_cond"):
        return "A"
    if tag.startswith("exp08_fixed"):
        return "fixed"
    if tag.startswith("exp08_off"):
        return "off"
    return None


class Data:
    def __init__(self, dirs):
        rows = []
        self.dirs = {}
        for p in dirs:
            for f in sorted(glob.glob(os.path.join(p, "*", "probes.json"))):
                rows += json.load(open(f))
                self.dirs[os.path.basename(os.path.dirname(f))] = os.path.dirname(f)
        d = pd.DataFrame(rows)
        d = d[(d.latent_dim.astype(int) == 512) & (d.proj_dim.astype(int) == 256)].copy()
        d["fam"] = d.tag.map(family)
        d = d[d.fam.notna()]
        d["readout"] = d["readout"].fillna("enc")
        d["draw"] = d["draw"].fillna(-1).astype(int)
        self.all = d
        self.split = "heldout"

    def M(self, fam, level, name, factor, k, which="best"):
        q = self.all[(self.all.fam == fam) & (self.all.readout == level) & (self.all.which == which)]
        if fam == "fixed":
            q = q[q.train_lam.apply(lambda v: v is not None and tuple(v) == tuple(PREFS[name]))]
        elif fam in ("A", "B"):
            q = q[q.lam == (name if name == "adapter_off" else lam_key(PREFS[name]))]
        elif level == "none":
            q = q[q.lam == lam_key(PREFS["C"])]
        rep, f = ENC[factor] if level == "enc" else ("z", factor)
        q = q[(q.rep == rep) & (q.factor == f) & (q.k == k)]
        if len(q) == 0:
            return None
        return q.pivot_table(index="seed", columns="draw", values=self.split, aggfunc="mean") * 100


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


def resp_matrix(D, fam, level, v, f, k):
    """per-seed, per-draw vertex - centroid matrix (paired), or None."""
    a, c = D.M(fam, level, v, f, k), D.M(fam, level, "C", f, k)
    if a is None or c is None:
        return None
    s, dr = a.index.intersection(c.index), a.columns.intersection(c.columns)
    return a.loc[s, dr] - c.loc[s, dr]


def efmt(e):
    return "–" if e is None else f"{e['mean']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}]"


def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--ckpts", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = Data(a.probes)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    fams = [f for f in ("A", "B", "fixed", "off") if (D.all.fam == f).any()]
    seeds = {f: sorted(D.all[D.all.fam == f].seed.unique().tolist()) for f in fams}
    L = ["# EXP10 tables — original (A) vs stochastic (B) preference training, fixed-dimension evaluation", "",
         "512/256, best-validation checkpoints. A = all 15 preferences averaged per step (Exp08 cond); B = one sampled "
         "preference per step; fixed = separately trained models; off = preference-independent. Cells: mean (s = seed sd, "
         "d = draw sd). Vertex − centroid paired on (seed, draw); B − A unpaired over seeds, matched draws. No adaptive read-out.", "",
         "Seeds: " + ", ".join(f"{f}: {seeds[f]}" for f in fams), ""]
    J = {}
    for split, title in SPLITS:
        D.split = split
        J[split] = {}
        L += [f"# {title}", ""]
        for level, lname in (("enc", "encoder output h"), ("none", "fused heads [R^;u1;u2] (768-d)")):
            L += [f"## Absolute accuracy — {lname}", "",
                  "| family | λ | " + " | ".join(f"{(FLAB[f] if level == 'enc' else f + '←z')} {kl(k)}" for f, k in METRICS) + " |",
                  "|---|---|" + "---|" * len(METRICS)]
            rows = [("fixed", n) for n in NAMES] + [(f, n) for f in ("A", "B") for n in NAMES + (["adapter_off"] if level == "enc" else [])] + [("off", "–")]
            for fam, n in rows:
                cells = [fmt_abs(stats(D.M(fam, level, n, f, k))) for f, k in METRICS]
                if any(c != "–" for c in cells):
                    L.append(f"| {fam} | {n} | " + " | ".join(cells) + " |")
            L.append("")
            for k in (0, 25, 1):
                L += [f"## Preference response (vertex − centroid), {lname}, {kl(k)}", "",
                      "Δ [95% CI] seeds>0. **Bold** = targeted factor.", "",
                      "| family | vertex | Δ R | Δ U1 | Δ U2 | specificity (targeted − mean off-target) |", "|---|---|---|---|---|---|"]
                for fam in ("A", "B", "fixed"):
                    for v in VERT:
                        cells, effs = [], {}
                        for f in VERT:
                            e = paired(D.M(fam, level, v, f, k), D.M(fam, level, "C", f, k), rng)
                            effs[f] = e
                            c = fmt_eff(e)
                            cells.append(f"**{c}**" if f == v and e is not None else c)
                        J[split][f"resp|{level}|{kl(k)}|{fam}|{v}"] = effs
                        spec = "–"
                        if effs[v] is not None and all(effs[f] is not None for f in VERT if f != v):
                            spec = f"{effs[v]['mean'] - np.mean([effs[f]['mean'] for f in VERT if f != v]):+.1f}"
                        J[split][f"spec|{level}|{kl(k)}|{fam}|{v}"] = None if spec == "–" else float(spec)
                        if any(c != "–" for c in cells):
                            L.append(f"| {fam} | {v} | " + " | ".join(cells) + f" | {spec} |")
                L.append("")
            # B - A on the targeted response and on absolute accuracy
            L += [f"## B − A, {lname}", "", "| quantity | " + " | ".join(f"{f} {kl(k)}" for f, k in METRICS) + " |",
                  "|---|" + "---|" * len(METRICS)]
            for v in VERT:
                cells = []
                for f, k in METRICS:
                    if f != v:
                        cells.append("·"); continue
                    e = unpaired(resp_matrix(D, "B", level, v, f, k), resp_matrix(D, "A", level, v, f, k), rng)
                    J[split][f"BminusA_resp|{level}|{kl(k)}|{v}"] = e
                    cells.append(efmt(e))
                L.append(f"| targeted response at λ={v} | " + " | ".join(cells) + " |")
            for n in NAMES:
                cells = []
                for f, k in METRICS:
                    e = unpaired(D.M("B", level, n, f, k), D.M("A", level, n, f, k), rng)
                    J[split][f"BminusA_abs|{level}|{kl(k)}|{n}|{f}"] = e
                    cells.append(efmt(e))
                L.append(f"| accuracy at λ={n} | " + " | ".join(cells) + " |")
            L.append("")
            # share of the fixed-model specialisation reproduced
            L += [f"## Share of fixed-model specialisation reproduced, {lname}, full supervision", "",
                  "targeted response of the conditional family ÷ (fixed at the vertex − fixed C)", "",
                  "| vertex | fixed response | A | B |", "|---|---|---|---|"]
            for v in VERT:
                fx = J[split].get(f"resp|{level}|all|fixed|{v}", {}).get(v)
                ra = J[split].get(f"resp|{level}|all|A|{v}", {}).get(v)
                rb = J[split].get(f"resp|{level}|all|B|{v}", {}).get(v)
                sh = lambda r: "–" if r is None or fx is None or abs(fx["mean"]) < 0.5 else f"{r['mean'] / fx['mean'] * 100:.0f}%"   # noqa: E731
                L.append(f"| {v} | {efmt(fx)} | {sh(ra)} | {sh(rb)} |")
            L.append("")
        # seed variability
        L += ["## Seed variability (seed sd of full-supervision accuracy, encoder h)", "", "| family | λ | R | U1 | U2 |", "|---|---|---|---|---|"]
        for fam in ("A", "B"):
            for n in NAMES:
                cells = []
                for f in VERT:
                    s = stats(D.M(fam, "enc", n, f, 0))
                    cells.append("–" if s is None else f"{s['seed_sd']:.1f}")
                L.append(f"| {fam} | {n} | " + " | ".join(cells) + " |")
        L.append("")
    D.split = "heldout"
    # cross-preference transfer and representation similarity (held-out images, best checkpoints)
    keys = [lam_key(PREFS[n]) for n in NAMES]
    L += ["# Collapse diagnostics (held-out images, best checkpoints)", "",
          "## Cross-preference probe transfer: full probe fitted at λ_a, evaluated at λ_b (mean over seeds)", ""]
    for fam, pre in (("A", "exp08_cond_s"), ("B", "exp10_cond_stoch_s")):
        T = []
        for d, p in D.dirs.items():
            if d.startswith(pre) and d.endswith("_best") and os.path.exists(os.path.join(p, "transfer.json")):
                T += json.load(open(os.path.join(p, "transfer.json")))
        if not T:
            continue
        t = pd.DataFrame(T)
        for (rep, f), g in t.groupby(["rep", "factor"]):
            piv = g.pivot_table(index="fit", columns="eval", values="heldout", aggfunc="mean") * 100
            piv = piv.loc[[x for x in keys if x in piv.index], [x for x in keys if x in piv.columns]]
            diag = np.mean([piv.loc[x, x] for x in piv.index if x in piv.columns])
            offd = np.mean([piv.loc[x, y] for x in piv.index for y in piv.columns if x != y])
            L += [f"**{fam}, {rep}→{f}** (diagonal {diag:.1f}, off-diagonal {offd:.1f}, transfer loss {diag - offd:+.1f})", "",
                  "| fit \\ eval | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
            for x, n in zip(piv.index, NAMES):
                L.append(f"| {n} | " + " | ".join(f"{piv.loc[x, y]:.1f}" for y in piv.columns) + " |")
            L.append("")
            J.setdefault("transfer", {})[f"{fam}|{rep}|{f}"] = dict(diag=float(diag), off=float(offd))
    L += ["## Representation similarity between h(vertex) and h(centroid) (per-image cosine / linear CKA)", "",
          "| family | seed | modality | R | U1 | U2 |", "|---|---|---|---|---|---|"]
    for fam, pre in (("A", "exp08_cond_s"), ("B", "exp10_cond_stoch_s")):
        for d, p in sorted(D.dirs.items()):
            if not (d.startswith(pre) and d.endswith("_best")):
                continue
            fz = {n: os.path.join(p, "feats", f"{lam_key(PREFS[n])}.npz") for n in NAMES}
            if not all(os.path.exists(x) for x in fz.values()):
                continue
            F = {n: np.load(x) for n, x in fz.items()}
            for mod in ("m1", "m2"):
                c = F["C"][mod].astype(np.float32)
                cells = []
                for v in VERT:
                    x = F[v][mod].astype(np.float32)
                    cs = float((x * c).sum(1).mean() / (np.linalg.norm(x, axis=1) * np.linalg.norm(c, axis=1)).mean())
                    cells.append(f"{cs:.3f} / {linear_cka(x, c):.3f}")
                L.append(f"| {fam} | {d.split('_s')[-1].split('_')[0]} | {mod} | " + " | ".join(cells) + " |")
    L.append("")
    # objective-level specialisation gap (validation, training logs)
    if a.ckpts:
        K = {n: lam_key(PREFS[n]) for n in NAMES}
        L += ["# Objective-level specialisation (validation loss at preference v; best epoch)", "",
              "gap closure = (L_A(v) − L_B(v)) / (L_A(v) − L_fixed(v)); 0 = no better than A, 100% = as good as the fixed model", "",
              "| seed | v | A | B | fixed | gap closure |", "|---|---|---|---|---|---|"]
        for s in (42, 43, 44):
            try:
                la = json.load(open(os.path.join(a.ckpts, f"exp08_cond_s{s}", "train_log.json")))
                ca = json.load(open(os.path.join(a.ckpts, f"exp08_cond_s{s}", "config.json")))
            except FileNotFoundError:
                continue
            pb = os.path.join(a.ckpts, f"exp10_cond_stoch_s{s}")
            lb = json.load(open(os.path.join(pb, "train_log.json"))) if os.path.exists(os.path.join(pb, "config.json")) else None
            cb = json.load(open(os.path.join(pb, "config.json"))) if lb else None
            for v in NAMES:
                LA = la[ca["best_epoch"] - 1]["val"][K[v]]
                LB = lb[cb["best_epoch"] - 1]["val"][K[v]] if lb else None
                LF = json.load(open(os.path.join(a.ckpts, f"exp08_fixed_{v}_s{s}", "config.json")))["best_val"]
                gc = "–" if LB is None or abs(LA - LF) < 1e-6 else f"{(LA - LB) / (LA - LF) * 100:.0f}%"
                L.append(f"| {s} | {v} | {LA:.3f} | {'–' if LB is None else f'{LB:.3f}'} | {LF:.3f} | {gc} |")
                J.setdefault("objective", {})[f"{s}|{v}"] = dict(A=LA, B=LB, fixed=LF)
            if cb:
                L.append(f"| {s} | compute | head evals A {ca.get('head_evals', 15 * 1800)} vs B {cb['head_evals']}; "
                         f"minutes A {ca['minutes']:.0f} vs B {cb['minutes']:.0f}; B picks {cb['picked_counts']} | | | |")
        L.append("")
    # decision
    H = J["heldout"]
    L += ["# Decision (prespecified rule, held-out, encoder h, full supervision)", ""]
    verdict = {}
    for v in ("U1", "U2"):
        rb = (H.get(f"resp|enc|all|B|{v}") or {}).get(v)
        diff = H.get(f"BminusA_resp|enc|all|{v}")
        spec = H.get(f"spec|enc|all|B|{v}")
        q = [H.get(f"BminusA_abs|enc|all|C|{f}") for f in VERT]
        qs = ", ".join(f"{x['mean']:+.1f}" for x in q if x is not None)
        if rb is None or diff is None or any(x is None for x in q):
            L.append(f"- {v}: B results incomplete — no decision"); continue
        c1 = rb["mean"] >= MIN_RESP and rb["lo"] > 0 and rb["pos_seeds"] == rb["n_seeds"]
        c2 = diff["lo"] > 0
        c3 = spec is not None and spec > 0
        c4 = all(x["mean"] >= -TOL for x in q)
        verdict[v] = c1 and c2 and c3 and c4
        L.append(f"- {v}: (1) response {efmt(rb)} {rb['pos_seeds']}/{rb['n_seeds']} {'PASS' if c1 else 'FAIL'}; "
                 f"(2) B − A {efmt(diff)} {'PASS' if c2 else 'FAIL'}; (3) specificity {spec if spec is not None else '–'} {'PASS' if c3 else 'FAIL'}; "
                 f"(4) centroid quality B − A {qs} {'PASS' if c4 else 'FAIL'} → **{'STEERS' if verdict[v] else 'does not steer'}**")
    if verdict:
        L.append(f"- **B shows stronger intrinsic steering: {'YES' if any(verdict.values()) else 'NO'}** ({', '.join(k for k, x in verdict.items() if x) or 'neither U1 nor U2'})")
        J["decision"] = verdict
    open(out / "EXP10_tables_stochastic_vs_averaged_preference_training_heldout_and_test.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L[-4:])); print("->", out)


if __name__ == "__main__":
    main()
