"""Experiment 38 -- analysis (Trifeature only). Reads <root>/eval/*.json (eval38) and the runs' train_log.json; writes
<root>/summary/EXP38_tables.md.

PRIMARY CHECKPOINT (prespecified): the FINAL weights (epoch 200) for every arm and reference -- the schedule arms change the
unique objective mid-training, so the component-wise early-stopping rule would compare different objectives; references'
cwes epochs are 196, i.e. practically final. Primary set held-out 3000, the 200-image test set reported next to it.
Factors: shape (R), deformation (U1), texture (U2).  Levels: ENCODER (h1 -> U1, h2 -> U2, fused R^ -> R), RESIDUAL
(e1 -> U1, e2 -> U2), HEAD (u1 -> U1, u2 -> U2).  "Seed-robust" = mean AND >= 2 of 3 seeds.
PRESPECIFIED CRITERIA (written 2026-12-20, before any Exp38 result):
  SELECTIVE_f(level)  own vertex - centroid >= 2 pp AND Spearman(acc, lambda_f) over the 15-point grid >= 0.5, seed-robust
  OFFDIAG_OK          own vertex - best other vertex >= 0 for U1 and U2 at the HEAD level, seed-robust
  BETTER_STEERING     HEAD-level own - centroid exceeds NoCLUB (exp29 club0) by >= 2 pp for U1 or U2
  PRESERVES_UNIQUE    HEAD-level own-vertex accuracy (u1 @ U1 -> deformation, u2 @ U2 -> texture) >= Exp37 residual + 2 pp
                      AND >= NoCLUB - 2 pp (competitive own-vertex accuracy)
  REDUCES_SHARED      shape accessibility from u1 and from u2 at the centroid lower than NoCLUB by >= 10 pp
  NONCOLLAPSED        erank(u_k) >= 50 % of NoCLUB's and ||e_k|| / ||h_k|| >= 0.10 at the centroid, both modalities
  QUALITY_LOSS        centroid accessibility of any factor at the ENCODER level < NoCLUB - 2 pp
  ENCODER_ORIGIN      steering originates in the conditioned encoder if ENCODER-level SELECTIVE holds for that factor;
                      'pathway only' if HEAD-level SELECTIVE holds but ENCODER-level does not
  PREDICTOR_OK        trained predictor held-out R^2 >= posthoc ridge R^2 - 0.05 (converged) at the centroid, both modalities
  SUCCESS             PRESERVES_UNIQUE & REDUCES_SHARED & NONCOLLAPSED & BETTER_STEERING & OFFDIAG_OK & no QUALITY_LOSS
  (controllability beyond a preference-independent residual model is NOT decidable: that control is outside the revised scope)
    python3 steer_v2/exp38_residual_pathway/analyze38.py --root <exp38 output dir>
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
KEY = lambda l: "(" + ",".join(f"{x:.3f}" for x in l) + ")"                     # noqa: E731
V = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0)}; CEN = (1 / 3, 1 / 3, 1 / 3)
ARMS = {"STEER V2.0 (CLUB)": "exp27_cond_d9600unifullexcl", "NoCLUB (Exp29)": "exp29_cond_unifullexcl_club0",
        "A  NoCLUB + shadow predictor": "exp38_cond_noresid", "B  immediate": "exp38_cond_immediate", "C  delayed": "exp38_cond_delayed",
        "D  progressive": "exp38_cond_progressive", "Exp37 residual distillation": "exp37_cond_res", "Exp37 cov weak": "exp37_cond_covweak"}
LEVELS = {"encoder": {"R": "fusedR", "U1": "h1", "U2": "h2"}, "residual": {"R": "fusedR", "U1": "e1", "U2": "e2"}, "head": {"R": "fusedR", "U1": "u1", "U2": "u2"}}


def ms(x, f="{:.1f}"):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return "—" if not x else (f.format(np.mean(x)) + (" ± " + f.format(np.std(x, ddof=1)) if len(x) > 1 else ""))


def robust(vals, ok):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return bool(vals) and ok(np.mean(vals)) and sum(ok(v) for v in vals) >= min(2, len(vals))


def acc(r, lam, rep, f, split="heldout"):
    p = r["points"].get(KEY(lam))
    if p is None:
        return None
    x = p["acc"].get(f"{rep}|{f}")
    return None if x is None else 100 * x[split]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--ckpts", default=None); a = ap.parse_args()
    E = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.root, "eval", "*.json")))]
    by = collections.defaultdict(list)
    for r in E:
        by[(re.sub(r"_s4[234]$", "", r["run"]), r["which"])].append(r)
    L = ["# Experiment 38 -- tables (Trifeature)\n"]; verdict = {}
    for split in ("heldout", "test"):
        for lev, reps in LEVELS.items():
            L.append(f"\n## Preference x information response, {lev} level ({split}; full linear accessibility %, mean ± sd over seeds; final weights)\n")
            L.append("| arm | info (rep) | @R | @U1 | @U2 | @C | own - C | own - best other | span (15) | Spearman | seeds |\n|---|---|---|---|---|---|---|---|---|---|---|")
            for arm, pref in ARMS.items():
                rr = by.get((pref, "final"), [])
                if not rr or (lev != "encoder" and not any(r["has_predictor"] for r in rr) and lev == "residual"):
                    continue
                for f, rep in reps.items():
                    if lev == "residual" and not rr[0]["has_predictor"]:
                        continue
                    vals = {pt: [acc(r, l, rep, f, split) for r in rr] for pt, l in list(V.items()) + [("C", CEN)]}
                    oc = [x - c for x, c in zip(vals[f], vals["C"]) if x is not None and c is not None]
                    oth = [p for p in V if p != f]
                    oo = [vals[f][i] - max(vals[o][i] for o in oth) for i in range(len(rr)) if vals[f][i] is not None and all(vals[o][i] is not None for o in oth)]
                    sp, rh = [], []
                    for r in rr:
                        xs = [acc(r, l, rep, f, split) for l in GRID]
                        if all(x is not None for x in xs):
                            sp.append(max(xs) - min(xs)); rh.append(spearmanr(xs, [l[list(V).index(f)] for l in GRID])[0] if np.std(xs) > 0 else np.nan)
                    L.append(f"| {arm} | {f} ({rep}) | {ms(vals['R'])} | {ms(vals['U1'])} | {ms(vals['U2'])} | {ms(vals['C'])} | {ms(oc, '{:+.1f}')} | "
                             f"{ms(oo, '{:+.1f}')} | {ms(sp)} | {ms(rh, '{:.2f}')} | {len(rr)} |")
                    if split == "heldout":
                        verdict.setdefault(arm, {}).setdefault(lev, {})[f] = dict(oc=oc, oo=oo, rho=rh, own=vals[f], C=vals["C"])
    # components (section 6 / 14) at the centroid and own vertices
    L.append("\n## Information in each component (held-out %, final weights): shape / deformation / texture\n")
    L.append("| arm | point | h1 | r1 | P1(r1) | e1 | u1 | u1 bypass | h2 | r2 | P2(r2) | e2 | u2 | u2 bypass |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, pref in ARMS.items():
        rr = by.get((pref, "final"), [])
        for pt, l in (("C", CEN), ("U1", V["U1"]), ("U2", V["U2"])):
            def cell(rep):
                v = [[acc(r, l, rep, f) for r in rr] for f in ("R", "U1", "U2")]
                if all(all(x is None for x in vv) for vv in v):
                    v = [[100 * r["controls"].get(KEY(l), {}).get(f"{rep}|{f}", {}).get("heldout", np.nan) if r["controls"].get(KEY(l), {}).get(f"{rep}|{f}") else None for r in rr] for f in ("R", "U1", "U2")]
                return " / ".join(ms(vv, "{:.0f}") for vv in v)
            if rr:
                L.append(f"| {arm} | {pt} | " + " | ".join(cell(x) for x in ("h1", "r1", "P1", "e1", "u1", "u1_bypass", "h2", "r2", "P2", "e2", "u2", "u2_bypass")) + " |")
    L.append("\n## Predictor and pathway controls at the centroid (held-out %, shape / deformation / texture) and predictor audit (held-out R^2 of h from r)\n")
    L.append("| arm | e1 trained | e1 posthoc ridge | e1 shuffled | e1 rand-proj | e1 R-heavy ref | e2 trained | e2 posthoc | e2 shuffled | e2 rand-proj | e2 R-heavy ref | R^2 trained / posthoc / shuffled (m1; m2) | ||e||/||h|| m1, m2 | erank u1, u2 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, pref in ARMS.items():
        rr = by.get((pref, "final"), [])
        if not rr:
            continue
        k = KEY(CEN)
        def c(rep):
            return " / ".join(ms([100 * r["controls"][k][f"{rep}|{f}"]["heldout"] if f"{rep}|{f}" in r["controls"].get(k, {}) else
                                  (acc(r, CEN, rep, f) if rep in ("e1", "e2") else None) for r in rr], "{:.0f}") for f in ("R", "U1", "U2"))
        au = lambda mm, key: ms([r["predictor_audit"][k][mm][key] for r in rr if r["predictor_audit"].get(k) and r["predictor_audit"][k][mm][key] is not None], "{:.2f}")   # noqa: E731
        geo = lambda key: ms([r["geometry"][k].get(key) for r in rr if r["geometry"].get(k)], "{:.2f}")        # noqa: E731
        eru = lambda u: ms([r["geometry"][k][u]["erank"] for r in rr if r["geometry"].get(k) and u in r["geometry"][k]])   # noqa: E731
        L.append(f"| {arm} | {c('e1')} | {c('e1_posthoc')} | {c('e1_shuffled')} | {c('e1_randproj')} | {c('e1_Rheavy_ref')} | {c('e2')} | {c('e2_posthoc')} | "
                 f"{c('e2_shuffled')} | {c('e2_randproj')} | {c('e2_Rheavy_ref')} | {au('m1', 'trained_heldout_r2')} / {au('m1', 'posthoc_heldout_r2')} / {au('m1', 'shuffled_heldout_r2')}; "
                 f"{au('m2', 'trained_heldout_r2')} / {au('m2', 'posthoc_heldout_r2')} / {au('m2', 'shuffled_heldout_r2')} | {geo('m1_resid_ratio')}, {geo('m2_resid_ratio')} | {eru('u1')}, {eru('u2')} |")
        verdict.setdefault(arm, {})["geo"] = dict(ratio=[r["geometry"][k].get("m1_resid_ratio") for r in rr] + [r["geometry"][k].get("m2_resid_ratio") for r in rr],
                                                   eru1=[r["geometry"][k]["u1"]["erank"] for r in rr if r["geometry"].get(k)], eru2=[r["geometry"][k]["u2"]["erank"] for r in rr if r["geometry"].get(k)],
                                                   shape_u=[acc(r, CEN, "u1", "R") for r in rr] + [acc(r, CEN, "u2", "R") for r in rr],
                                                   r2=[(r["predictor_audit"][k][mm]["trained_heldout_r2"], r["predictor_audit"][k][mm]["posthoc_heldout_r2"]) for r in rr for mm in ("m1", "m2")
                                                       if r["predictor_audit"].get(k) and r["predictor_audit"][k][mm]["trained_heldout_r2"] is not None])
    # training stages (light evaluations) + train_log pathway diagnostics
    L.append("\n## Training stages (held-out %, centroid / own vertex): deformation from h1, e1, u1; texture from h2, e2, u2; shape from u1\n")
    L.append("| arm | stage | def h1 C/U1 | def e1 C/U1 | def u1 C/U1 | tex h2 C/U2 | tex e2 C/U2 | tex u2 C/U2 | shape from u1 @C | R^2 trained / posthoc (m1) | ||e1||/||h1|| |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, pref in ARMS.items():
        if not pref.startswith("exp38"):
            continue
        stages = sorted({w for (p_, w) in by if p_ == pref}, key=lambda w: 999 if w == "final" else int(w[2:]))
        for w in stages:
            rr = by[(pref, w)]
            two = lambda rep, f, l1, l2: f"{ms([acc(r, l1, rep, f) for r in rr], '{:.0f}')}/{ms([acc(r, l2, rep, f) for r in rr], '{:.0f}')}"   # noqa: E731
            k = KEY(CEN)
            L.append(f"| {arm} | {w} | {two('h1', 'U1', CEN, V['U1'])} | {two('e1', 'U1', CEN, V['U1'])} | {two('u1', 'U1', CEN, V['U1'])} | {two('h2', 'U2', CEN, V['U2'])} | "
                     f"{two('e2', 'U2', CEN, V['U2'])} | {two('u2', 'U2', CEN, V['U2'])} | {ms([acc(r, CEN, 'u1', 'R') for r in rr], '{:.0f}')} | "
                     f"{ms([r['predictor_audit'].get(k, {}).get('m1', {}).get('trained_heldout_r2') for r in rr], '{:.2f}')} / "
                     f"{ms([r['predictor_audit'].get(k, {}).get('m1', {}).get('posthoc_heldout_r2') for r in rr], '{:.2f}')} | {ms([r['geometry'].get(k, {}).get('m1_resid_ratio') for r in rr], '{:.2f}')} |")
    if a.ckpts:
        L.append("\n## Per-epoch pathway log (train_log.json, mean over seeds, centroid validation images): alpha, predictor train / val MSE, R^2 of h from P(r), ||e||/||h|| (m1; m2)\n")
        L.append("| arm | epoch | alpha | pred train MSE | val MSE m1; m2 | R^2 m1; m2 | ratio m1; m2 |\n|---|---|---|---|---|---|---|")
        for arm, pref in ARMS.items():
            if not pref.startswith("exp38"):
                continue
            logs = [json.load(open(f)) for f in glob.glob(os.path.join(a.ckpts, f"{pref}_s4[234]", "train_log.json"))]
            if not logs:
                continue
            for ep in (1, 10, 20, 30, 40, 50, 60, 80, 100, 150, 200):
                rows = [lg[ep - 1]["resid"] for lg in logs if len(lg) >= ep and "resid" in lg[ep - 1]]
                if not rows:
                    continue
                g = lambda f: np.mean([f(x) for x in rows])                                           # noqa: E731
                L.append(f"| {arm} | {ep} | {g(lambda x: x['alpha_end']):.2f} | {g(lambda x: x['pred_train_mse']):.3f} | {g(lambda x: x['m1']['pred_val_mse']):.3f}; {g(lambda x: x['m2']['pred_val_mse']):.3f} | "
                         f"{g(lambda x: x['m1']['r2_h_from_pred']):.2f}; {g(lambda x: x['m2']['r2_h_from_pred']):.2f} | {g(lambda x: x['m1']['resid_ratio']):.2f}; {g(lambda x: x['m2']['resid_ratio']):.2f} |")
    # gradients
    L.append("\n## Gradients (final, routed, with the trained pathway): norm and base share of L_U1 / L_U2 at the centroid; cos(L_Uk, L_R) on shared base; aggregate vs centroid\n")
    L.append("| arm | |g U1| (base share) | |g U2| (base share) | cos(U1, R) | cos(U2, R) | agg vs centroid |\n|---|---|---|---|---|---|")
    for arm, pref in ARMS.items():
        rr = [r for r in by.get((pref, "final"), []) if r.get("gradients")]
        if rr:
            g = lambda f: ms([f(r["gradients"]) for r in rr], "{:.3f}")                                 # noqa: E731
            L.append(f"| {arm} | {g(lambda x: x['C']['terms']['U1']['norm'])} ({g(lambda x: x['C']['terms']['U1']['share']['base'])}) | "
                     f"{g(lambda x: x['C']['terms']['U2']['norm'])} ({g(lambda x: x['C']['terms']['U2']['share']['base'])}) | {g(lambda x: x['C']['cos_U_vs_R_on_base']['U1'])} | "
                     f"{g(lambda x: x['C']['cos_U_vs_R_on_base']['U2'])} | {g(lambda x: x['aggregate_vs_centroid_median_cos'])} |")
    # readings
    L.append("\n# Prespecified readings (header of analyze38.py)\n")
    ref, e37 = verdict.get("NoCLUB (Exp29)", {}), verdict.get("Exp37 residual distillation", {})
    for arm in ("A  NoCLUB + shadow predictor", "B  immediate", "C  delayed", "D  progressive"):
        v = verdict.get(arm)
        if not v or "head" not in v:
            continue
        sel = {lev: {f: robust(v[lev][f]["oc"], lambda x: x >= 2) and robust(v[lev][f]["rho"], lambda x: x >= 0.5) for f in ("U1", "U2")} for lev in ("encoder", "head") if lev in v}
        better = any(ref.get("head") and np.mean(v["head"][f]["oc"]) >= np.mean(ref["head"][f]["oc"]) + 2 for f in ("U1", "U2"))
        offd = all(robust(v["head"][f]["oo"], lambda x: x >= 0) for f in ("U1", "U2"))
        pres = all(e37.get("head") and ref.get("head") and np.mean(v["head"][f]["own"]) >= np.mean(e37["head"][f]["own"]) + 2
                   and np.mean(v["head"][f]["own"]) >= np.mean(ref["head"][f]["own"]) - 2 for f in ("U1", "U2"))
        red = bool(ref.get("geo")) and np.nanmean(v["geo"]["shape_u"]) <= np.nanmean(ref["geo"]["shape_u"]) - 10
        nonc = bool(ref.get("geo")) and np.mean(v["geo"]["eru1"]) >= 0.5 * np.mean(ref["geo"]["eru1"]) and np.mean(v["geo"]["eru2"]) >= 0.5 * np.mean(ref["geo"]["eru2"]) \
            and all(x is not None and x >= 0.1 for x in v["geo"]["ratio"])
        ql = any(ref.get("encoder") and np.mean(v["encoder"][f]["C"]) < np.mean(ref["encoder"][f]["C"]) - 2 for f in ("R", "U1", "U2"))
        pok = all(t >= p - 0.05 for t, p in v["geo"]["r2"]) if v["geo"]["r2"] else None
        origin = {f: ("encoder" if sel.get("encoder", {}).get(f) else ("pathway only" if sel.get("head", {}).get(f) else "none")) for f in ("U1", "U2")}
        L.append(f"- {arm}: SELECTIVE encoder {sel.get('encoder')} head {sel.get('head')}; BETTER_STEERING {better}; OFFDIAG_OK {offd}; PRESERVES_UNIQUE {pres}; "
                 f"REDUCES_SHARED {red}; NONCOLLAPSED {nonc}; QUALITY_LOSS {ql}; PREDICTOR_OK {pok}; origin {origin}; "
                 f"SUCCESS {bool(pres and red and nonc and better and offd and not ql)}")
    os.makedirs(os.path.join(a.root, "summary"), exist_ok=True)
    fp = os.path.join(a.root, "summary", "EXP38_tables.md"); open(fp, "w").write("\n".join(L)); print("->", fp)


if __name__ == "__main__":
    main()
