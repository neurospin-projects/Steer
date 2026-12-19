"""Experiment 37 -- analysis. Reads <root>/{prep,calib,eval,simplex,dep,downstream,diag,encoder} and writes <root>/summary.

PRESPECIFIED CRITERIA (written 2026-12-19, before any Exp37 result). Accessibility = full-label linear probe (the Exp28/29
protocol); Trifeature primary set = held-out 3000, the 200-image test set is always reported next to it.
Trifeature factors: shape (R) <- fused shared head R^ = norm((r1 + r2)/2); deformation (U1) <- h1; texture (U2) <- h2
(the encoder outputs; heads reported separately). "Seed-robust" = the mean satisfies the rule AND >= 2 of 3 seeds do.
  SELECTIVE_f   conditional model: acc_f(own vertex) - acc_f(centroid) >= 2 pp AND Spearman(acc_f, lambda_f) over the
                15-point grid >= 0.5, seed-robust.  (f = R, U1, U2; all three diagonals are judged.)
  OFFDIAG_OK    for every f, acc_f(own vertex) - max over the other two vertices of acc_f >= 0 (no factor peaks at a
                foreign vertex), seed-robust.
  BETTER_THAN_REF  own-vertex-minus-centroid of factor f exceeds BOTH references A (STEER V2.0) and B (NoCLUB) by >= 2 pp.
  CONTROL_BEAT  acc_f(own vertex, conditional) - acc_f(matched preference-independent model of the SAME objective) >= 2 pp.
  RECOVERY_f    (acc_f(own vertex) - acc_f(centroid)) / (acc_f(fixed specialist f) - acc_f(fixed centroid model)), same
                objective; >= 0.5 counts as recovered (undefined when the specialist gap < 1 pp).
  COLLAPSE      a unique head with effective rank < 50 % of reference B's, or > 25 % dead dimensions, or its
                unique contrastive loss within 1 % of chance (ln(2B - 1)).
  QUALITY_LOSS  Trifeature: centroid accessibility of any factor < reference B - 2 pp; MultiBench: fused fixed test accuracy
                at the centroid < reference B - 1 pp on the task mean (paired seeds).
  RESIDUAL_SPECIFIC  the true-residual arm beats BOTH the distillation and the shuffled-pair controls on the own-vertex unique
                accessibility (Trifeature) / own-vertex objective specialisation (MultiBench) by >= 2 pp.
  COV_SEPARATES  mean ridge R^2 (r_k <- u_k) at the centroid lower than reference B by >= 0.10 without COLLAPSE.
  SHARED_PRESERVED (asym vs sym)  shared-factor accessibility at the centroid of the asymmetric arm >= the symmetric arm - 1 pp.
  OBJ_SPEC_k    conditional model: its own unique objective improves (decreases) from the centroid to the own vertex by >= 2 %
                relative, seed-robust; compared with the same objective's fixed specialists.
A variant SUCCEEDS on a dataset only if: >= 1 SELECTIVE unique factor (U1 or U2) with BETTER_THAN_REF, OFFDIAG_OK,
CONTROL_BEAT for that factor, no COLLAPSE, no QUALITY_LOSS (and on MultiBench: OBJ_SPEC for >= 1 unique objective).
    python3 steer_v2/exp37_unique_objectives/analyze37.py --root <exp37 output dir>
"""
import argparse
import collections
import glob
import json
import os
import re

import numpy as np
from scipy.stats import spearmanr

GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)]
KEY = lambda l: "(" + ",".join(f"{x:.3f}" for x in l) + ")"                     # noqa: E731  (simplex_diagnostics lam_key)
V = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0)}; CEN = (1 / 3, 1 / 3, 1 / 3)
FACT = {"R": ("fusedR", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}
HEADF = {"R": ("r1", "R"), "U1": ("u1", "U1"), "U2": ("u2", "U2")}
TRIF_ARMS = {"A STEER V2.0": "exp27_cond_d9600unifullexcl", "B NoCLUB": "exp29_cond_unifullexcl_club0", "Residual": "exp37_cond_res",
             "Residual: distill control": "exp37_cond_distill", "Residual: shuffled control": "exp37_cond_resshuf",
             "Cov weak": "exp37_cond_covweak", "Cov moderate": "exp37_cond_covmoderate", "Cov strong": "exp37_cond_covstrong"}
TRIF_SPEC = {"A STEER V2.0": "exp29_fixed_unifullexcl", "B NoCLUB": "exp37_fixed_club0", "Residual": "exp37_fixed_res",
             "Residual: distill control": "exp37_fixed_distill", "Residual: shuffled control": "exp37_fixed_resshuf",
             "Cov weak": "exp37_fixed_covweak", "Cov moderate": "exp37_fixed_covmoderate", "Cov strong": "exp37_fixed_covstrong",
             "Cov moderate, trained reference": "exp37_fixed_covrefmoderate"}
REAL_ARMS = {"A STEER V2.0": "V2_exclusive", "B NoCLUB": "V2_exclusive_lc0", "Residual": "V2_res", "Residual: distill control": "V2_distill",
             "Residual: shuffled control": "V2_resshuf", "Cov weak": "V2_covweak", "Cov moderate": "V2_covmoderate", "Cov strong": "V2_covstrong",
             "Cov moderate, symmetric": "V2_covsym"}
REAL_MATCHED = {"A STEER V2.0": "V2_matched", "B NoCLUB": "V2_matched_lc0", "Residual": "S37_res_C", "Cov weak": "S37_covweak_C",
                "Cov moderate": "S37_covmoderate_C", "Cov strong": "S37_covstrong_C"}


def load_dir(d):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]


def ms(x, f="{:.1f}"):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return "—" if not x else (f.format(np.mean(x)) + (" ± " + f.format(np.std(x, ddof=1)) if len(x) > 1 else ""))


def robust(vals, ok):
    vals = [v for v in vals if v is not None]
    return bool(vals) and ok(np.mean(vals)) and sum(ok(v) for v in vals) >= min(2, len(vals))


# ------------------------------------------------------------------ Trifeature
def trif_acc(res, point, rep, factor, split):
    for r in res["acc"].get(point, []):
        if r["rep"] == rep and r["factor"] == factor and r["k"] == 0:
            return 100 * r[split]
    return None


def trifeature(root, out, L, verdict):
    S = {}
    for r in load_dir(os.path.join(root, "simplex")):
        tag = r["diag"]["tag"].replace("_cwes", "")
        S[tag] = r
    if not S:
        L.append("\n(no Trifeature simplex results yet)\n"); return
    base = lambda t: re.sub(r"_s4[234]$", "", t)                                 # noqa: E731
    def runs(prefix):
        return [S[t] for t in S if base(t) == prefix]
    for split in ("heldout", "test"):
        L.append(f"\n## Trifeature -- preference x information response ({split}; full-label linear accessibility, %, mean ± sd over seeds)\n")
        L.append("| arm | info | @R | @U1 | @U2 | @C | own - C | own - best other | span (15) | Spearman with own coordinate | seeds |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for arm, pref in TRIF_ARMS.items():
            rr = runs(pref)
            if not rr:
                continue
            for f, (rep, fac) in FACT.items():
                vals = {pt: [trif_acc(r, KEY(lam), rep, fac, split) for r in rr] for pt, lam in list(V.items()) + [("C", CEN)]}
                own_c = [a_ - c_ for a_, c_ in zip(vals[f], vals["C"]) if a_ is not None and c_ is not None]
                others = [p for p in V if p != f]
                own_o = [vals[f][i] - max(vals[o][i] for o in others) for i in range(len(rr)) if vals[f][i] is not None and all(vals[o][i] is not None for o in others)]
                spans, rhos = [], []
                for r in rr:
                    a_ = [trif_acc(r, KEY(l), rep, fac, split) for l in GRID]
                    if all(x is not None for x in a_):
                        spans.append(max(a_) - min(a_)); rhos.append(spearmanr(a_, [l[list(V).index(f)] for l in GRID])[0])
                L.append(f"| {arm} | {f} | {ms(vals['R'])} | {ms(vals['U1'])} | {ms(vals['U2'])} | {ms(vals['C'])} | {ms(own_c, '{:+.1f}')} | {ms(own_o, '{:+.1f}')} | "
                         f"{ms(spans)} | {ms(rhos, '{:.2f}')} | {len(rr)} |")
                if split == "heldout":
                    verdict["trifeature"].setdefault(arm, {})[f] = dict(own_c=own_c, own_o=own_o, rho=rhos, centroid=vals["C"], own=vals[f])
    # specialists (pinned, at their own preference)
    L.append("\n## Trifeature -- fixed-preference specialists (held-out / test, full linear; each at its training preference)\n")
    L.append("| arm | specialist | shape (R) | deformation (U1) | texture (U2) | u1 head -> U1 | u2 head -> U2 |\n|---|---|---|---|---|---|---|")
    spec = collections.defaultdict(dict)
    for arm, pref in TRIF_SPEC.items():
        for pt in ("R", "U1", "U2", "C"):
            rr = runs(f"{pref}_{pt}") if pref != "exp37_fixed_club0" or pt != "R" else runs("exp29_fixed_unifullexcl_R")   # R vertex identical
            if not rr:
                continue
            lam = KEY(V.get(pt, CEN))
            cell = {f: [trif_acc(r, lam, *FACT[f], "heldout") for r in rr] for f in FACT}
            cellt = {f: [trif_acc(r, lam, *FACT[f], "test") for r in rr] for f in FACT}
            heads = {f: [trif_acc(r, lam, *HEADF[f], "heldout") for r in rr] for f in ("U1", "U2")}
            spec[arm][pt] = cell
            L.append(f"| {arm} | {pt} | {ms(cell['R'])} / {ms(cellt['R'])} | {ms(cell['U1'])} / {ms(cellt['U1'])} | {ms(cell['U2'])} / {ms(cellt['U2'])} | "
                     f"{ms(heads['U1'])} | {ms(heads['U2'])} |")
    verdict["trifeature_spec"] = spec


# ------------------------------------------------------------------ MultiBench (objectives and downstream)
def real(root, out, L, verdict):
    E = [r for r in load_dir(os.path.join(root, "eval")) if r["dataset"] != "trifeature"]
    by = collections.defaultdict(list)
    for r in E:
        by[(r["dataset"], r["model"])].append(r)
    for ds in sorted({k[0] for k in by}):
        L.append(f"\n## {ds} -- objective specialisation (conditional: own vertex vs centroid, % relative decrease; per seed)\n")
        L.append("| arm | own unique objective | U1: own vs C | U2: own vs C | common NT-Xent U1 / U2 | common L_res U1 / U2 | L_cov1 / L_cov2 @C |\n|---|---|---|---|---|---|---|")
        for arm, mk in REAL_ARMS.items():
            rr = by.get((ds, mk), [])
            if not rr:
                continue
            res_own = (rr[0]["exp37"] or {}).get("u_objective") == "residual"
            def rel(r, key, vert):
                o = r["objectives"]; c = o.get(str(tuple(round(x, 4) for x in CEN)), {}).get(key); v = o.get(str(tuple(round(x, 4) for x in V[vert])), {}).get(key)
                return 100 * (c - v) / abs(c) if (c is not None and v is not None and c) else None
            own = ("L_res1", "L_res2") if res_own else ("L_U1_con", "L_U2_con")
            d1 = [rel(r, own[0], "U1") for r in rr]; d2 = [rel(r, own[1], "U2") for r in rr]
            verdict["real"].setdefault(ds, {}).setdefault(arm, {})["obj_spec"] = dict(U1=d1, U2=d2)
            fmt = lambda xs: " ".join(f"{x:+.1f}" for x in xs if x is not None)            # noqa: E731
            cn = (fmt([rel(r, "L_U1_con", "U1") for r in rr]), fmt([rel(r, "L_U2_con", "U2") for r in rr]))
            rs = (fmt([rel(r, "L_res1", "U1") for r in rr]), fmt([rel(r, "L_res2", "U2") for r in rr]))
            cv = [r["objectives"].get(str(tuple(round(x, 4) for x in CEN))) or next(iter(r["objectives"].values())) for r in rr]
            L.append(f"| {arm} | {'residual' if res_own else 'contrastive'} | {fmt(d1)} | {fmt(d2)} | {cn[0]} / {cn[1]} | {rs[0]} / {rs[1]} | "
                     f"{ms([c['L_cov1'] for c in cv], '{:.4f}')} / {ms([c['L_cov2'] for c in cv], '{:.4f}')} |")
    # downstream: fused fixed test at the centroid and at the validation-chosen preference, per task
    D = load_dir(os.path.join(root, "downstream"))
    acc = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in D:
        for c in r["cells"]:
            if c["block"] == "landscape" and c["rep"] == "fixed":
                acc[(r["dataset"], r["task"], r["model"])][tuple(round(x, 3) for x in c["lam"])][r["seed"]] = (c["val_acc"], c["test_acc"])
    for ds in sorted({k[0] for k in acc}):
        L.append(f"\n## {ds} -- fixed fused representation, test accuracy (mean of seeds): centroid / validation-chosen preference\n")
        tasks = sorted({k[1] for k in acc if k[0] == ds})
        L.append("| arm | " + " | ".join(tasks) + " |\n|---|" + "---|" * len(tasks))
        for arm, mk in {**REAL_ARMS, **{f"matched: {k}": v for k, v in REAL_MATCHED.items()}}.items():
            cells = []
            for t in tasks:
                P = acc.get((ds, t, mk))
                if not P:
                    cells.append("—"); continue
                cen = P.get(tuple(round(x, 3) for x in CEN)) or next(iter(P.values()))
                val = {p: np.mean([v[0] for v in s.values()]) for p, s in P.items()}; b = max(val, key=val.get)
                cells.append(f"{np.mean([v[1] for v in cen.values()]):.2f} / {np.mean([v[1] for v in P[b].values()]):.2f}")
                verdict["real"].setdefault(ds, {}).setdefault(arm, {})[f"fused_C_{t}"] = {s: v[1] for s, v in cen.items()}
            L.append(f"| {arm} | " + " | ".join(cells) + " |")


def dependence(root, L, verdict):
    rows = collections.defaultdict(list)
    for r in load_dir(os.path.join(root, "dep")):
        name = r.get("model") or r.get("run")
        pts = r["points"]
        p = pts.get("C") or pts.get("pinned") or next(iter(pts.values()))
        def g(pair, key):
            e = p["pairs"].get(pair, {}); x = e.get(key, {})
            return x.get("ridge_r2") if isinstance(x, dict) else None
        er = {k: p["collapse"][k]["erank"] for k in ("u1", "u2", "r1", "r2") if k in p.get("collapse", {})}
        rows[(r.get("dataset", "trifeature"), re.sub(r"_s4[234]$", "", name))].append(dict(r1u1=g("r1~u1", "r1<-u1"), r2u2=g("r2~u2", "r2<-u2"),
                                                                                          cka1=p["pairs"].get("r1~u1", {}).get("lin_cka"), cka2=p["pairs"].get("r2~u2", {}).get("lin_cka"), **er))
    if not rows:
        return
    L.append("\n## Head dependence and collapse at the centroid (test split; ridge R^2 r_k <- u_k, linear CKA, effective rank)\n")
    L.append("| dataset | model | R^2 r1<-u1 | R^2 r2<-u2 | CKA r1~u1 | CKA r2~u2 | erank u1 | erank u2 | erank r1 | erank r2 | seeds |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for (ds, m), v in sorted(rows.items()):
        f = lambda k: ms([x.get(k) for x in v], "{:.2f}")                                # noqa: E731
        L.append(f"| {ds} | {m} | {f('r1u1')} | {f('r2u2')} | {f('cka1')} | {f('cka2')} | {f('u1')} | {f('u2')} | {f('r1')} | {f('r2')} | {len(v)} |")
        verdict["dep"][(ds, m)] = v


def prep_tables(root, L):
    for f in sorted(glob.glob(os.path.join(root, "prep", "prep_*.json"))):
        r = json.load(open(f))
        L.append(f"\n## Residual targets -- {r['dataset']} (teacher {os.path.basename(r['teacher'])}; gate {r['gate']})\n")
        L.append("| direction | chosen | valid R^2 ridge / MLP | held-out R^2 true / shuffled-pair | train out-of-fold R^2 |\n|---|---|---|---|---|")
        for k, p in r["predictors"].items():
            ho = [s for s in p["eval"] if s != "valid"]
            L.append(f"| t{3 - int(k)} -> t{k} | {p['chosen']} | {p['ridge_valid_r2']:.3f} / {p['mlp_valid_r2']:.3f} | "
                     + "; ".join(f"{s} {p['eval'][s]['true']['r2']:.3f} / {p['eval'][s]['shuffled']['r2']:.3f}" for s in ho) + f" | {p['train_oof']['true']['r2']:.3f} |")
        L.append("\n| representation | " + " | ".join(next(iter(r["probe_accessibility"].values())).keys()) + " |")
        L.append("|---|" + "---|" * len(next(iter(r["probe_accessibility"].values()))))
        for name, d in r["probe_accessibility"].items():
            L.append(f"| {name} | " + " | ".join(" / ".join(f"{100 * v:.1f}" for s, v in x.items() if s not in ("C", "valid")) for x in d.values()) + " |")
        L.append("\nlearnability / leftover cross-modal predictability (R^2): " + "; ".join(f"{k}: " + ", ".join(f"{s} {v:.3f}" for s, v in d.items()) for k, d in r["learnability"].items()))
        L.append("\ntargets: " + "; ".join(f"{k}: {v['matching']}, retained var {v['retained_variance']:.3f}, erank {v['erank_target']:.1f}, dead {v['dead_dims']}" for k, v in r["targets"].items()))
    for f in sorted(glob.glob(os.path.join(root, "calib", "calib_*.json"))):
        r = json.load(open(f))
        L.append(f"\ncovariance calibration {r['dataset']} (reference {r['reference']}): median rho = ||grad L_cov|| / ||grad L_U|| = {r['median_rho']:.4g} "
                 f"-> gamma weak / moderate / strong = " + " / ".join(f"{v:.4g}" for v in r["gamma"].values())
                 + (f"; at initialisation rho = {r['init']['median_rho']:.4g}" if r.get("init") else ""))


def decide(verdict, L):
    L.append("\n# Prespecified readings (header of analyze37.py)\n")
    T = verdict["trifeature"]
    ref = {f: {k: np.mean(T[k][f]["own_c"]) for k in ("A STEER V2.0", "B NoCLUB") if k in T and f in T[k] and T[k][f]["own_c"]} for f in FACT}
    for arm, F_ in T.items():
        parts = []
        for f, d in F_.items():
            sel = robust(d["own_c"], lambda x: x >= 2) and robust(d["rho"], lambda x: x >= 0.5)
            better = bool(ref[f]) and len(ref[f]) == 2 and np.mean(d["own_c"]) >= max(ref[f].values()) + 2 if d["own_c"] else False
            offd = robust(d["own_o"], lambda x: x >= 0)
            parts.append(f"{f}: SELECTIVE {'yes' if sel else 'no'}, BETTER_THAN_REF {'yes' if better else 'no'}, OFFDIAG_OK {'yes' if offd else 'no'} "
                         f"(own-C {np.mean(d['own_c']) if d['own_c'] else float('nan'):+.1f})")
        L.append(f"- Trifeature {arm}: " + "; ".join(parts))
    for ds, A in verdict["real"].items():
        for arm, d in A.items():
            if "obj_spec" in d:
                o = d["obj_spec"]
                L.append(f"- {ds} {arm}: OBJ_SPEC U1 {'yes' if robust(o['U1'], lambda x: x >= 2) else 'no'}, U2 {'yes' if robust(o['U2'], lambda x: x >= 2) else 'no'}")
    L.append("\nCONTROL_BEAT, RECOVERY, COLLAPSE, QUALITY_LOSS, RESIDUAL_SPECIFIC, COV_SEPARATES and SHARED_PRESERVED are read from the tables above in the report "
             "(their inputs are all tabulated; thresholds in the header).")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
    out = os.path.join(a.root, "summary"); os.makedirs(out, exist_ok=True)
    L = ["# Experiment 37 -- tables\n"]; verdict = dict(trifeature={}, real={}, dep={}, trifeature_spec={})
    prep_tables(a.root, L)
    trifeature(a.root, out, L, verdict)
    real(a.root, out, L, verdict)
    dependence(a.root, L, verdict)
    decide(verdict, L)
    open(os.path.join(out, "EXP37_tables.md"), "w").write("\n".join(L))
    print("->", os.path.join(out, "EXP37_tables.md"))


if __name__ == "__main__":
    main()
