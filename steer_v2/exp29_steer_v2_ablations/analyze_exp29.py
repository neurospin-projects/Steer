"""Exp29 analysis — STEER V2 methodological ablations A (loss weighting), B (independent specialists), C (CLUB), D1 (dense
simplex), from simplex_diagnostics.py JSONs (one per checkpoint, cwes) and the checkpoint configs. Reads only.

ARMS
  A1 exp29_cond_unifull_uniform         conditioned encoder, uniform loss, unrestricted routing
  A2 exp27_cond_d9600unifull            conditioned encoder, preference loss, unrestricted        (= Exp27 C)
  A3 exp29_cond_unifullexcl_uniform     conditioned encoder, uniform loss, exclusive routing
  A4 exp27_cond_d9600unifullexcl        conditioned encoder, preference loss, exclusive (= Exp27 D, the reference)
  C1 exp29_cond_unifullexcl_club0       A4 without CLUB (no CLUB term, no critic)                 (C2 = A4)
  S_<p> exp29_fixed_unifullexcl_<p>     independent fixed-preference specialist, D recipe, p in R U1 U2 C Rh U1h U2h
  P_<p> exp29_off_unifull_<p>           independent PLAIN specialist (no adapters), loss weighted by p, p in R U1 U2 C
                                        (P_C = preference-independent STEER, ablation E1; S_C = matched-capacity
                                        preference-independent model, ablation E2)

PRIMARY MEASURES (held-out 3000, encoder h, seed level, 3 seeds; test 200 reported alongside):
  R1 = R<-M1 k=1, R2 = R<-M2 k=1 (full-label R saturates), U1 = U1<-M1 full, U2 = U2<-M2 full; information = MLP I_LB.
  selectivity(f) = own vertex - max(nonpreferred vertices); tolerances: R one-shot 5 pp (own: 3 pp), U 3 pp (own: 2 pp).
  Differences between arms: mean over seeds with a seed-bootstrap 95 % interval (unpaired, 3 vs 3; 4,000 resamples).

PRESPECIFIED DECISIONS (2026-12-15, before any Exp29 result)
  A. preference weighting under exclusive routing (A4 vs A3):
     NECESSARY     A4 - A3 selectivity >= tolerance with CI > 0 in >= 2 of the 4 measures, and no own-vertex loss of A4
                   beyond the own tolerance in any measure
     REMOVABLE     for all 4 measures: A3 own >= A4 own - own tolerance AND A3 selectivity >= A4 selectivity - tolerance
     otherwise     MIXED (reported per factor)
     The same rule is reported for unrestricted routing (A2 vs A1) and for routing under uniform loss (A3 vs A1).
     Q5 "exclusive routing alone sufficient": A3 selectivity >= tolerance (absolute) for all 4 measures.
     Q6 mixed preferences: at the four mixed points (centroid, Rh, U1h, U2h) mean accuracy of every factor whose
     coordinate is >= 0.25, A3 - A4 >= +2 pp with CI > 0 -> uniform weights help mixed preferences.
  B. amortisation gap G(p, f) = specialist(p) - conditional A4 at p, for each factor f at each specialist preference:
     MATCHES       |G| <= own tolerance, or G < 0
     SPECIALIST BETTER   G > own tolerance with CI > 0;  CONDITIONAL BETTER  G < -own tolerance with CI < 0
     Reported for adapter specialists (S) and plain specialists (P). Q5 shared knowledge: A4 >= S at a vertex by more
     than the own tolerance. Data-matched: same 9,600 pairs, 200 epochs, 3,600 optimiser updates; compute is NOT
     matched (A4: 15 preference passes per update; a specialist: 1) and is reported separately.
  C. CLUB (C1 vs A4):
     NECESSARY     removing it lowers selectivity by >= tolerance (CI < 0) in >= 1 measure, OR raises unwanted head
                   accessibility (R from u1 / u2 at the U vertices, U1 from r1 / U2 from r2 at the R vertex) by >= 5 pp
                   with CI > 0
     REMOVABLE     none of the above AND own-vertex accuracy within the own tolerance for all 4 measures AND own-vertex
                   MLP I_LB within 0.1 bits for U1 and U2
     otherwise     MIXED
  E (partial, from B's runs). encoder conditioning vs preference-independent models: A4 vs P_C and S_C at every
     vertex: CONDITIONING HELPS factor f iff A4(own vertex of f) - max(P_C, S_C) >= own tolerance with CI > 0.

    python3 steer_v2/exp29_steer_v2_ablations/analyze_exp29.py --dir <diag jsons> --ckpts <checkpoints> --out <dir>
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp28_steer_v2_reference"))
from analyze_exp28 import acc, info, name_of, lk, V, FI, ms, ternary_xy   # noqa: E402

SEEDS = (42, 43, 44)
COND = {"A1": "exp29_cond_unifull_uniform", "A2": "exp27_cond_d9600unifull", "A3": "exp29_cond_unifullexcl_uniform",
        "A4": "exp27_cond_d9600unifullexcl", "C1": "exp29_cond_unifullexcl_club0"}
SPEC_P = {"R": (1, 0, 0), "U1": (0, 1, 0), "U2": (0, 0, 1), "C": (1 / 3, 1 / 3, 1 / 3), "Rh": (0.5, 0.25, 0.25), "U1h": (0.25, 0.5, 0.25), "U2h": (0.25, 0.25, 0.5)}
SPEC = {**{f"S_{p}": f"exp29_fixed_unifullexcl_{p}" for p in SPEC_P}, **{f"P_{p}": f"exp29_off_unifull_{p}" for p in ("R", "U1", "U2", "C")}}
MEAS = [("R", "m1", 1, "R←M1 one-shot", 5, 3), ("R", "m2", 1, "R←M2 one-shot", 5, 3), ("U1", "m1", 0, "U1←M1 full", 3, 2), ("U2", "m2", 0, "U2←M2 full", 3, 2)]
ALLF = [("R", "m1", 1, "R←M1 1-shot"), ("R", "m2", 1, "R←M2 1-shot"), ("R", "fusedR", 0, "R←fused full"), ("U1", "m1", 0, "U1←M1"), ("U1", "m1", 25, "U1←M1 k=25"),
        ("U2", "m2", 0, "U2←M2"), ("U2", "m2", 25, "U2←M2 k=25")]
RNG = np.random.default_rng(0)


def boot(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0 or np.isnan(a).all() or np.isnan(b).all():
        return dict(mean=np.nan, lo=np.nan, hi=np.nan)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    bs = [RNG.choice(a, len(a)).mean() - RNG.choice(b, len(b)).mean() for _ in range(4000)]
    return dict(mean=float(a.mean() - b.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))


def fd(d):
    return "–" if np.isnan(d["mean"]) else f"{d['mean']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]"


def load(d, fams):
    D = {}
    for f, pre in fams.items():
        D[f] = {s: json.load(open(os.path.join(d, f"{pre}_s{s}_cwes.json"))) for s in SEEDS if os.path.exists(os.path.join(d, f"{pre}_s{s}_cwes.json"))}
    return D


def seed_vals(D, f, point, rep, fac, k, split="heldout"):
    return [acc(r, point, rep, fac, k, split) for r in D[f].values()]


def selectivity(r, fac, rep, k):
    own = acc(r, V[fac], rep, fac, k)
    return own - max(acc(r, V[g], rep, fac, k) for g in ("R", "U1", "U2") if g != fac)


def arm_rows(D, f):
    out = {}
    for fac, rep, k, nm, tol, otol in MEAS:
        rs = list(D[f].values())
        out[nm] = dict(own=[acc(r, V[fac], rep, fac, k) for r in rs], sel=[selectivity(r, fac, rep, k) for r in rs],
                       C=[acc(r, V[fac], rep, fac, k) - acc(r, V["C"], rep, fac, k) for r in rs],
                       off=[acc(r, V[fac], rep, fac, k) - acc(r, V["off"], rep, fac, k) for r in rs],
                       I=[info(r, V[fac], rep, fac) for r in rs],
                       rho=[spearmanr([tuple(v["lam"])[FI[fac]] for p, v in r["points"].items() if v["kind"] == "pref"],
                                      [info(r, p, rep, fac) for p, v in r["points"].items() if v["kind"] == "pref"]).correlation for r in rs],
                       test=[acc(r, V[fac], rep, fac, k, "test") for r in rs])
    return out


def decide_pair(Rx, Ry, X, Y, L):
    """X vs Y: per-measure deltas; returns (n_sel_gain, own_ok, equiv_all)."""
    L += [f"| measure | own {X} / {Y} | Δ own | selectivity {X} / {Y} | Δ selectivity | I_LB own {X} / {Y} |", "|---|---|---|---|---|---|"]
    gain, own_ok, equiv = 0, True, True
    for fac, rep, k, nm, tol, otol in MEAS:
        a, b = Rx[nm], Ry[nm]
        do, dsl = boot(a["own"], b["own"]), boot(a["sel"], b["sel"])
        gain += dsl["mean"] >= tol and dsl["lo"] > 0
        own_ok = own_ok and do["mean"] >= -otol
        equiv = equiv and (-do["mean"] <= otol) and (-dsl["mean"] <= tol)
        L.append(f"| {nm} | {np.nanmean(a['own']):.1f} / {np.nanmean(b['own']):.1f} | {fd(do)} | {np.nanmean(a['sel']):+.1f} / {np.nanmean(b['sel']):+.1f} | {fd(dsl)} | "
                 f"{np.nanmean(a['I']):.2f} / {np.nanmean(b['I']):.2f} |")
    return gain, own_ok, equiv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--ckpts", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = {**load(a.dir, COND), **load(a.dir, SPEC)}
    cfg = {f: {s: json.load(open(os.path.join(a.ckpts, f"{pre}_s{s}", "config.json"))) for s in SEEDS
               if os.path.exists(os.path.join(a.ckpts, f"{pre}_s{s}", "config.json"))} for f, pre in {**COND, **SPEC}.items()}
    L = ["# EXP29 — STEER V2 ablations: loss weighting (A), independent specialists (B), CLUB (C), dense simplex (D1), preference-independent controls (E1/E2)", "",
         "Held-out 3000 [test 200 where shown]; cwes checkpoints; 3 seeds; Δ = mean difference with a seed-bootstrap 95 % interval. Rules fixed before results (see the script header).", "",
         "Seeds found: " + ", ".join(f"{f} {len(D[f])}" for f in D), ""]
    R = {f: arm_rows(D, f) for f in COND if D.get(f)}
    # ---- overview table
    L += ["## 1. Conditional arms: primary measures (seed mean (sd))", "",
          "| arm | weighting | routing | CLUB | " + " | ".join(f"{m[3]} own / sel / own−C" for m in MEAS) + " |", "|---|---|---|---|" + "---|" * len(MEAS)]
    meta = {"A1": ("uniform", "unrestricted", "0.5"), "A2": ("preference", "unrestricted", "0.5"), "A3": ("uniform", "exclusive", "0.5"),
            "A4": ("preference", "exclusive", "0.5"), "C1": ("preference", "exclusive", "0")}
    for f in R:
        L.append(f"| {f} | {' | '.join(meta[f])} | " + " | ".join(f"{np.nanmean(R[f][m[3]]['own']):.1f} / {np.nanmean(R[f][m[3]]['sel']):+.1f} / {np.nanmean(R[f][m[3]]['C']):+.1f}" for m in MEAS) + " |")
    L += ["", "Test 200 own vertex: " + "; ".join(f"{f} " + ", ".join(f"{np.nanmean(R[f][m[3]]['test']):.1f}" for m in MEAS) for f in R), ""]
    L += ["### Information at the own vertex (MLP I_LB bits) and Spearman(I_LB, λ_f) over the preference points", "",
          "| arm | " + " | ".join(m[3] for m in MEAS) + " |", "|---|" + "---|" * len(MEAS)]
    for f in R:
        L.append(f"| {f} | " + " | ".join(f"{np.nanmean(R[f][m[3]]['I']):.2f} (ρ {np.nanmean(R[f][m[3]]['rho']):+.2f})" for m in MEAS) + " |")
    # ---- full response matrices for the conditional arms (vertices, centroid, mixed, off)
    pts = [V["R"], V["U1"], V["U2"], V["C"], lk((0.5, 0.25, 0.25)), lk((0.25, 0.5, 0.25)), lk((0.25, 0.25, 0.5)), lk((0.5, 0.5, 0.0)), lk((0.5, 0.0, 0.5)), lk((0.0, 0.5, 0.5)), "adapter_off"]
    L += ["", "## 2. Preference responses (held-out; seed means)", ""]
    for f in R:
        L += [f"### {f}", "", "| λ | " + " | ".join(x[3] for x in ALLF) + " | R from u1 / u2 | U1 from r1 / U2 from r2 |", "|---|" + "---|" * (len(ALLF) + 2)]
        for p in pts:
            g = lambda rep, fac, k: np.nanmean(seed_vals(D, f, p, rep, fac, k))   # noqa: E731
            L.append(f"| {p} | " + " | ".join(f"{g(r_, fa, k):.1f}" for fa, r_, k, _ in ALLF) + f" | {g('u1', 'R', 0):.1f} / {g('u2', 'R', 0):.1f} | {g('r1', 'U1', 0):.1f} / {g('r2', 'U2', 0):.1f} |")
        L.append("")
    J = {}
    # ---- A
    L += ["## 3. Ablation A — preference-weighted loss", "",
          "Gradient coefficients (forward mix scales adapter k by λ_k; loss weight w_k): ∂(w_k L_k)/∂θ_k = w_k λ_k ∂L_k/∂ΔW_k. Exclusive + preference weights: λ_k²; "
          "exclusive + uniform: λ_k / 3. Σ_k w_k = 1 in both, so the objective scale is matched; AdamW normalises each coordinate, so what changes is the RELATIVE "
          "weight of the 15 preferences inside each update (λ_k² emphasises vertex-near preferences).", ""]
    for X, Y, nm in (("A4", "A3", "preference vs uniform weighting, EXCLUSIVE routing"), ("A2", "A1", "preference vs uniform weighting, UNRESTRICTED routing"),
                     ("A3", "A1", "exclusive vs unrestricted routing, UNIFORM weighting"), ("A4", "A2", "exclusive vs unrestricted routing, PREFERENCE weighting")):
        if X not in R or Y not in R:
            L += [f"### {X} vs {Y}: incomplete", ""]; continue
        L += [f"### {X} vs {Y} ({nm})", ""]
        gain, own_ok, equiv = decide_pair(R[X], R[Y], X, Y, L)
        if X == "A4" and Y in ("A3", "A1") or X == "A2":
            v = "NECESSARY" if gain >= 2 and own_ok else "REMOVABLE" if equiv_rev(R[Y], R[X]) else "MIXED"
            L += ["", f"- **{X} vs {Y}: selectivity gains {gain}/4, own-vertex quality {'kept' if own_ok else 'NOT kept'} → preference weighting {v}**", ""]
        else:
            L += ["", f"- **{X} vs {Y}: selectivity gains {gain}/4, own-vertex quality {'kept' if own_ok else 'NOT kept'}**", ""]
        J[f"A|{X}-{Y}"] = dict(gain=gain, own_ok=own_ok)
    if "A3" in R:
        ok = all(np.nanmean(R["A3"][m[3]]["sel"]) >= m[4] for m in MEAS)
        L += [f"- Q5 exclusive routing alone (A3) selective on all 4 measures: **{'YES' if ok else 'NO'}** (" + ", ".join(f"{m[3]} {np.nanmean(R['A3'][m[3]]['sel']):+.1f}" for m in MEAS) + ")"]
    if "A3" in R and "A4" in R:
        mixed = [V["C"], lk((0.5, 0.25, 0.25)), lk((0.25, 0.5, 0.25)), lk((0.25, 0.25, 0.5))]
        cells, better = [], 0
        for fac, rep, k, nm, tol, otol in MEAS:
            d = boot([np.nanmean([acc(r, p, rep, fac, k) for p in mixed]) for r in D["A3"].values()],
                     [np.nanmean([acc(r, p, rep, fac, k) for p in mixed]) for r in D["A4"].values()])
            better += d["mean"] >= 2 and d["lo"] > 0
            cells.append(f"{nm} {fd(d)}")
        L += [f"- Q6 mixed preferences (mean over C, Rh, U1h, U2h), A3 − A4: " + "; ".join(cells) + f" → uniform weights help mixed preferences in **{better}/4** measures", ""]
    # ---- B
    L += ["## 4. Ablation B — independent specialists vs the conditional model (A4 = D)", "",
          "G = specialist − conditional at the specialist's preference (+ = specialist better). Data-matched (same pairs, epochs, 3,600 updates); compute NOT matched (§6).", "",
          "| specialist | preference | " + " | ".join(f"{x[3]} spec / cond / G" for x in ALLF if x[2] in (0, 1)) + " |", "|---|---|" + "---|" * len([x for x in ALLF if x[2] in (0, 1)])]
    for sname, sp in SPEC.items():
        if not D.get(sname) or "A4" not in D:
            continue
        p = lk(SPEC_P[sname.split("_", 1)[1]])
        cells = []
        for fac, rep, k, nm in [x for x in ALLF if x[2] in (0, 1)]:
            sv, cv = seed_vals(D, sname, p, rep, fac, k), seed_vals(D, "A4", p, rep, fac, k)
            g = boot(sv, cv)
            cells.append(f"{np.nanmean(sv):.1f} / {np.nanmean(cv):.1f} / {g['mean']:+.1f}")
        L.append(f"| {sname} | {p} | " + " | ".join(cells) + " |")
    L += ["", "### Verdicts on the primary measures (own-tolerance rule)", "", "| specialist | " + " | ".join(m[3] for m in MEAS) + " |", "|---|" + "---|" * len(MEAS)]
    for sname in SPEC:
        if not D.get(sname) or "A4" not in D:
            continue
        p = lk(SPEC_P[sname.split("_", 1)[1]])
        cells = []
        for fac, rep, k, nm, tol, otol in MEAS:
            g = boot(seed_vals(D, sname, p, rep, fac, k), seed_vals(D, "A4", p, rep, fac, k))
            v = "SPECIALIST BETTER" if g["mean"] > otol and g["lo"] > 0 else "CONDITIONAL BETTER" if g["mean"] < -otol and g["hi"] < 0 else "matches"
            cells.append(f"{v} ({fd(g)})")
            J[f"B|{sname}|{nm}"] = v
        L.append(f"| {sname} | " + " | ".join(cells) + " |")
    # ---- C
    L += ["", "## 5. Ablation C — CLUB under exclusive routing (C1 = no CLUB vs A4)", ""]
    if "C1" in R and "A4" in R:
        gain, own_ok, equiv = decide_pair(R["C1"], R["A4"], "C1", "A4", L)
        sel_drop = sum(boot(R["C1"][m[3]]["sel"], R["A4"][m[3]]["sel"])["mean"] <= -m[4] and boot(R["C1"][m[3]]["sel"], R["A4"][m[3]]["sel"])["hi"] < 0 for m in MEAS)
        unw, ucells = 0, []
        for rep, fac, pt, nm in (("u1", "R", V["U1"], "R from u1 @U1"), ("u2", "R", V["U2"], "R from u2 @U2"), ("r1", "U1", V["R"], "U1 from r1 @R"), ("r2", "U2", V["R"], "U2 from r2 @R"),
                                 ("u1", "R", V["C"], "R from u1 @C"), ("r1", "U1", V["C"], "U1 from r1 @C")):
            d = boot(seed_vals(D, "C1", pt, rep, fac, 0), seed_vals(D, "A4", pt, rep, fac, 0))
            unw += d["mean"] >= 5 and d["lo"] > 0 and "@C" not in nm
            ucells.append(f"{nm}: {np.nanmean(seed_vals(D, 'C1', pt, rep, fac, 0)):.1f} vs {np.nanmean(seed_vals(D, 'A4', pt, rep, fac, 0)):.1f} ({fd(d)})")
        dI = [boot(R["C1"][m[3]]["I"], R["A4"][m[3]]["I"])["mean"] for m in MEAS if m[0] != "R"]
        have_heads = not np.isnan(np.nanmean(seed_vals(D, "C1", V["U1"], "u1", "R", 0) + seed_vals(D, "A4", V["U1"], "u1", "R", 0)))
        nec = sel_drop >= 1 or unw >= 1
        rem = not nec and own_ok and all(abs(x) <= 0.1 for x in dI) and have_heads
        if not have_heads and not nec:
            L.append("- cross-head accessibility missing (pre-Exp29 diagnostics): CLUB verdict INCOMPLETE")
        L += ["", "Unwanted head accessibility (C1 vs A4): " + "; ".join(ucells), "",
              f"- **CLUB {'NECESSARY' if nec else 'REMOVABLE' if rem else 'MIXED' if have_heads else 'INCOMPLETE'}** (selectivity drops {sel_drop}, unwanted-accessibility rises {unw}, own quality {'kept' if own_ok else 'NOT kept'}, ΔI_LB U1 / U2 {dI[0]:+.2f} / {dI[1]:+.2f} bits)", ""]
        J["C"] = "NECESSARY" if nec else "REMOVABLE" if rem else "MIXED" if have_heads else "INCOMPLETE"
    # ---- E (partial)
    L += ["## 6. Preference-independent controls (E1 = P_C plain, E2 = S_C matched capacity) vs the conditional encoder at each vertex", "",
          "| measure | A4 at own vertex | P_C (E1) | S_C (E2) | A4 − best control | verdict |", "|---|---|---|---|---|---|"]
    for fac, rep, k, nm, tol, otol in MEAS:
        if "A4" not in D or not (D.get("P_C") or D.get("S_C")):
            continue
        own = seed_vals(D, "A4", V[fac], rep, fac, k)
        ctr = {c: seed_vals(D, c, lk(SPEC_P["C"]), rep, fac, k) for c in ("P_C", "S_C") if D.get(c)}
        best = max(ctr, key=lambda c: np.nanmean(ctr[c]))
        g = boot(own, ctr[best])
        L.append(f"| {nm} | {np.nanmean(own):.1f} | {np.nanmean(ctr.get('P_C', [np.nan])):.1f} | {np.nanmean(ctr.get('S_C', [np.nan])):.1f} | {fd(g)} ({best}) | "
                 f"{'CONDITIONING HELPS' if g['mean'] >= otol and g['lo'] > 0 else 'no benefit'} |")
    # ---- compute
    L += ["", "## 7. Training cost (actual)", "", "| model | preference passes per update | optimiser updates | preference passes total | minutes (mean) | GPU-hours (3 seeds) | trainable params (enc+heads) | adapter params |",
          "|---|---|---|---|---|---|---|---|"]
    for f in list(COND) + list(SPEC):
        cs = list(cfg.get(f, {}).values())
        if not cs:
            continue
        c0 = cs[0]; n = sum(v for k_, v in c0["n_params"].items() if not k_.startswith("club"))
        st = c0.get("steps", 3600); he = c0.get("head_evals", 0)
        L.append(f"| {f} | {he / max(st, 1):.0f} | {st} | {he:,} | {np.mean([c['minutes'] for c in cs]):.0f} | {sum(c['minutes'] for c in cs) / 60:.1f} | {n:,} | {c0.get('n_adapter_params', 0):,} |")
    sp_tot = sum(np.mean([c["minutes"] for c in cfg[f].values()]) for f in SPEC if f.startswith("S_") and cfg.get(f))
    if cfg.get("A4"):
        L += ["", f"- One conditional model: {np.mean([c['minutes'] for c in cfg['A4'].values()]):.0f} min; the seven adapter specialists together: {sp_tot:.0f} min (one seed each)."]
    # ---- D1 dense
    if "A4" in D and any(v["kind"] == "dense" for v in next(iter(D["A4"].values()))["points"].values()):
        r0 = next(iter(D["A4"].values()))
        P = {k: tuple(v["lam"]) for k, v in r0["points"].items() if v["kind"] in ("pref", "dense")}
        L += ["", "## 8. Ablation D1 — dense simplex (A4; seed means; every evaluated preference)", "", "| λ (R, U1, U2) | R←M1 1-shot | R←M2 1-shot | U1←M1 | U2←M2 | I(U1) | I(U2) |", "|---|---|---|---|---|---|---|"]
        for p in sorted(P, key=lambda k: (-P[k][0], -P[k][1])):
            g = lambda rep, fac, k: np.nanmean(seed_vals(D, "A4", p, rep, fac, k))   # noqa: E731
            L.append(f"| {p} | {g('m1', 'R', 1):.1f} | {g('m2', 'R', 1):.1f} | {g('m1', 'U1', 0):.1f} | {g('m2', 'U2', 0):.1f} | "
                     f"{np.nanmean([info(r, p, 'm1', 'U1') for r in D['A4'].values()]):.2f} | {np.nanmean([info(r, p, 'm2', 'U2') for r in D['A4'].values()]):.2f} |")
        # dependence of each factor's response on the other coordinates: spread of accuracy at fixed λ_f
        L += ["", "**Dependence on the other coordinates** (A4): for each λ_f, accuracy range over points sharing that λ_f", "", "| factor | " + " | ".join(f"λ_f = {x:g}" for x in (0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)) + " |", "|---|" + "---|" * 8]
        for fac, rep, k, nm, tol, otol in MEAS:
            cells = []
            for x in (0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875):
                vals = [np.nanmean(seed_vals(D, "A4", p, rep, fac, k)) for p, l in P.items() if abs(l[FI[fac]] - x) < 1e-6]
                cells.append(f"{min(vals):.0f}–{max(vals):.0f} (n {len(vals)})" if vals else "–")
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
        try:
            figures_dense(D["A4"], P, a.out)
        except Exception as e:
            print("dense figure failed:", e)
    open(os.path.join(a.out, "EXP29_tables_ablations_A_B_C_D1_E.md"), "w").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(a.out, "decisions.json"), "w"), indent=1)
    print("\n".join(L[:60])); print("->", a.out)


def equiv_rev(Rlow, Rhigh):
    """REMOVABLE test: the simpler arm (Rlow) is within tolerance of the full arm (Rhigh) on all 4 measures."""
    for fac, rep, k, nm, tol, otol in MEAS:
        if np.nanmean(Rlow[nm]["own"]) < np.nanmean(Rhigh[nm]["own"]) - otol or np.nanmean(Rlow[nm]["sel"]) < np.nanmean(Rhigh[nm]["sel"]) - tol:
            return False
    return True


def figures_dense(DA, P, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    xs, ys = zip(*[ternary_xy(l) for l in P.values()])
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    for j, (fac, rep, k, nm, _, _) in enumerate(MEAS):
        z = [np.nanmean([acc(r, p, rep, fac, k) for r in DA.values()]) for p in P]
        c = ax[j].tricontourf(mtri.Triangulation(xs, ys), z, levels=14, cmap="viridis"); ax[j].scatter(xs, ys, s=5, c="w")
        fig.colorbar(c, ax=ax[j], shrink=0.7); ax[j].set_aspect("equal"); ax[j].axis("off"); ax[j].set_title(f"A4 (D): {nm}", fontsize=8)
        ax[j].text(-0.05, -0.06, "R", fontsize=8); ax[j].text(1.0, -0.06, "U1", fontsize=8); ax[j].text(0.47, 0.9, "U2", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "EXP29_D1_dense_ternary.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
