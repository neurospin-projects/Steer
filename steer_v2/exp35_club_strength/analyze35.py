"""Experiment 35 -- analysis. Reads clubgrad/, dep/, synth/, encoder/, downstream/, diag/ and the schedule file.

PRESPECIFIED CRITERIA (written 2026-12-19, before any Exp35 result existed; reference beta on MultiBench = 0.25, the
Exp31 value; on Trifeature 0.5). "Mixed preferences" = centroid + the three mixed points.
  CLUB_NEGLIGIBLE   median gamma_Uk over the U-adapter and base-weight groups of modality k, at mixed preferences, final
                    checkpoint of the reference model, < 0.05.         CLUB_SUBSTANTIAL: the same median >= 0.20.
  LEAKAGE           at the centroid of the reference model, ridge R^2 (r_k <- u_k) minus its shuffled control >= 0.30 for
                    either modality, or linear CKA(r_k, u_k) >= 0.50.
  MORE_THAN_TRIF    the real dataset's R^2 (r_k <- u_k) at the centroid exceeds Trifeature D's by >= 0.10 (mean over k).
  CRITIC_UNRELIABLE (any) dependent-control pair AUC < 0.80; independent-control CLUB estimate >= half the real estimate;
                    the two critic seeds disagree by > 50 % on the CLUB estimate; or pair AUC < 0.55 while ridge
                    R^2 (r_k <- u_k) >= 0.30 (decoders see a dependence the critic misses).
  CLUB_REDUCES      mean R^2 (r_k <- u_k) at the centroid decreases with beta (Spearman <= -0.8 over the beta grid) and
                    beta = 5 is >= 0.10 lower than the reference.
  SPECIALISES_MORE  the own-vertex-minus-centroid relative improvement of L_U1 or L_U2 (unweighted, conditional model)
                    increases with beta (Spearman >= 0.8) AND is >= 2 % in 3/3 seeds at some beta > reference.
  STEERING_IMPROVES fixed-representation downstream: the mean validation span over the 15 preferences increases by >= 1 pp
                    at some beta > reference AND the own-vertex accessibility of the requested component (u1 / u2 linear
                    accuracy at its own vertex minus at the centroid) increases, without QUALITY_LOSS.
  QUALITY_LOSS      consensus test accuracy of the fused fixed representation drops >= 1 pp vs the reference (paired seeds),
                    or the effective rank of u1 / u2 drops >= 30 %, or a head has dead dimensions.
  COND_SPECIFIC     the leakage reduction (or objective specialisation) at a given beta is >= 0.10 (resp. 2 %) larger for the
                    conditional model than for the matched preference-independent model at the same beta.
  VERTEX_ISSUE      at the pure U vertices of the conditional reference, cos(CLUB gradient, U-objective gradient) <= -0.3 in
                    the U adapters, together with Exp34's specialist observation (U objective better without CLUB).
  SIGNAL_SHORTAGE   the U-vertex share of the U adapters' lambda^2-weighted signal (schedule) < 0.10.
Cases: A = NEGLIGIBLE & LEAKAGE & CLUB_REDUCES & (SPECIALISES_MORE or STEERING_IMPROVES) & no QUALITY_LOSS;
       B = SUBSTANTIAL & not LEAKAGE & not SPECIALISES_MORE;  C = CLUB_REDUCES & not SPECIALISES_MORE & not STEERING_IMPROVES;
       D = (SPECIALISES_MORE or STEERING_IMPROVES) & QUALITY_LOSS;  E = CRITIC_UNRELIABLE;  F = VERTEX_ISSUE;
       G = Exp34 recovery < 0.5 for the specialised objectives and no beta raises it to >= 0.5.
    python3 steer_v2/exp35_club_strength/analyze35.py --root <exp35 output dir> [--exp34 <exp34 summary dir>]
"""
import argparse
import collections
import glob
import json
import os
import re

import numpy as np
from scipy.stats import spearmanr

BETAS = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0)
CTRL = (0.0, 0.25, 1.0, 5.0)
MIXED = ("C", "R-heavy", "U1-heavy", "U2-heavy")
K = lambda l: tuple(round(x, 4) for x in l)                       # noqa: E731
V = {"R": K((1, 0, 0)), "U1": K((0, 1, 0)), "U2": K((0, 0, 1))}; CEN = K((1 / 3, 1 / 3, 1 / 3))


def load(d):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]


def beta_of(model):
    if model in ("V2_exclusive", "V2_matched"):
        return 0.25
    m = re.search(r"_lc([0-9.]+)", model)
    return float(m.group(1)) if m else None


def ms(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return "—" if not x else (f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}" if len(x) > 1 else f"{x[0]:.3f}")


def gradient_tables(CG, out):
    lines = ["# Phase B -- effective CLUB gradient (raw gradients, routing applied; median over groups of a kind, mean over seeds)\n",
             "gamma_k = ||beta * CLUB_k gradient|| / ||routed SSL gradient of the group||. For beta = 0 models the CLUB gradient is "
             "computed but multiplied by 0, so gamma = 0 by construction; their unweighted CLUB norm is still reported.\n",
             "| dataset | model | beta | stage | point | group kind | gamma U1 | gamma U2 | CLUB share | cos(c1, gU1) | cos(c2, gU2) | cos(c1, gR) | cos(c2, gR) | CLUB tensors reached |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in CG:
        stage = "final" if "_at_e" not in r.get("model", "") and "@" not in r["model"] else r["model"].split("@")[-1]
        for pn, p in r["points"].items():
            for g, v in p["groups"].items():
                kind = g.split(":")[-1] if ":" in g else g
                mod = g.split(":")[0] if ":" in g else "head"
                k = (r["dataset"], r["model"].split("@")[0], r["beta"], stage, pn, f"{mod}:{kind}")
                for key, val in (("g1", v["gamma"]["U1"]), ("g2", v["gamma"]["U2"]), ("sh", v["club_share"]), ("c1u", v["cos"]["c1~gU1"]),
                                 ("c2u", v["cos"]["c2~gU2"]), ("c1r", v["cos"]["c1~gR"]), ("c2r", v["cos"]["c2~gR"]), ("nz", v["club_nonzero_tensor_frac"])):
                    if val is not None:
                        agg[k][key].append(val)
    f = lambda x: "—" if not x else f"{np.median(x):.3f}"                                    # noqa: E731
    for k, v in sorted(agg.items(), key=lambda t: (t[0][0], t[0][2], str(t[0][3]), t[0][4], t[0][5])):
        lines.append("| " + " | ".join(str(x) for x in k) + " | " + " | ".join(f(v[x]) for x in ("g1", "g2", "sh", "c1u", "c2u", "c1r", "c2r", "nz")) + " |")
    open(os.path.join(out, "EXP35_tables_club_gradients.md"), "w").write("\n".join(lines))
    # criterion inputs: reference model, final, mixed points, U adapters + base W of the matching modality
    gam = collections.defaultdict(list); vert_cos = collections.defaultdict(list)
    for r in CG:
        if "@" in r["model"]:
            continue
        for pn, p in r["points"].items():
            for g, v in p["groups"].items():
                if ":" not in g:
                    continue
                mod, kind = g.split(":")[0], g.split(":")[-1]
                kk = "U1" if mod == "M1" else "U2"
                if kind in ("Uadapter", "W") and pn in MIXED and v["gamma"][kk] is not None:
                    gam[(r["dataset"], r["model"], r["beta"])].append(v["gamma"][kk])
                if kind == "Uadapter" and pn == kk:
                    c = v["cos"]["c1~gU1" if kk == "U1" else "c2~gU2"]
                    if c is not None:
                        vert_cos[(r["dataset"], r["model"])].append(c)
    return {k: float(np.median(v)) for k, v in gam.items()}, {k: float(np.median(v)) for k, v in vert_cos.items()}


def dependence_tables(DP, SY, out):
    lines = ["# Phase C -- head dependence (test split; mean over seeds). R2 = cross-validated decoder R^2 (shuffled-pair control in brackets)\n",
             "| dataset | model | beta | point | linCKA r1~u1 / r2~u2 | rbfCKA r1~u1 / r2~u2 | ridge R2 r1<-u1 [shuf] | ridge R2 r2<-u2 [shuf] | MLP R2 r1<-u1 / r2<-u2 | HSIC z r1~u1 / r2~u2 | u1<-h2 / u2<-h1 (ridge) | linCKA r1~r2 / u1~u2 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    def take(ds, model, beta, pts):
        for pn, p in pts.items():
            k = (ds, model, beta, pn); P = p["pairs"]
            for nm, val in (("c1", P["r1~u1"]["lin_cka"]), ("c2", P["r2~u2"]["lin_cka"]), ("k1", P["r1~u1"]["rbf_cka"]), ("k2", P["r2~u2"]["rbf_cka"]),
                            ("p1", P["r1~u1"]["r1<-u1"]["ridge_r2"]), ("s1", P["r1~u1"]["r1<-u1"]["ridge_r2_shuffled"]),
                            ("p2", P["r2~u2"]["r2<-u2"]["ridge_r2"]), ("s2", P["r2~u2"]["r2<-u2"]["ridge_r2_shuffled"]),
                            ("m1", P["r1~u1"]["r1<-u1"]["mlp_r2"]), ("m2", P["r2~u2"]["r2<-u2"]["mlp_r2"]),
                            ("z1", P["r1~u1"]["hsic"]["z"]), ("z2", P["r2~u2"]["hsic"]["z"]),
                            ("x1", p["cross"]["u1<-h2"]["ridge_r2"]), ("x2", p["cross"]["u2<-h1"]["ridge_r2"]),
                            ("rr", P["r1~r2"]["lin_cka"]), ("uu", P["u1~u2"]["lin_cka"])):
                rows[k][nm].append(val)
    for r in DP:
        take(r["dataset"], r["model"], beta_of(r["model"]), r["points"])
    for r in SY:
        take("trifeature_v2", r["run"].rsplit("_s", 1)[0], r.get("lam_club"), r["points"])
    m = lambda v, k: np.mean(v[k]) if v[k] else float("nan")                                 # noqa: E731
    for k, v in sorted(rows.items(), key=lambda t: (t[0][0], str(t[0][1]), t[0][3])):
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {m(v,'c1'):.2f} / {m(v,'c2'):.2f} | {m(v,'k1'):.2f} / {m(v,'k2'):.2f} | {m(v,'p1'):.2f} [{m(v,'s1'):.2f}] | "
                     f"{m(v,'p2'):.2f} [{m(v,'s2'):.2f}] | {m(v,'m1'):.2f} / {m(v,'m2'):.2f} | {m(v,'z1'):.0f} / {m(v,'z2'):.0f} | {m(v,'x1'):.2f} / {m(v,'x2'):.2f} | {m(v,'rr'):.2f} / {m(v,'uu'):.2f} |")
    # critic reliability
    lines.append("\n# Section 15 -- CLUB critic reliability (fresh critics; Trifeature also the TRAINED critic)\n")
    lines.append("| dataset | model | point | pair | CLUB val (seed0 / seed1) | bs 128 vs 512 | train / val InfoNCE loss | pair AUC val | control indep. CLUB / AUC | control dep. CLUB / AUC | trained critic CLUB / AUC |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    crit = {}
    def ctake(ds, model, pts):
        for pn in ("C",):
            if pn not in pts:
                pn = next(iter(pts))
            for pair, c in pts[pn]["critic"].items():
                s0, s1 = c["seed0"], c["seed1"]; ci, cd = c["control_independent"], c["control_dependent"]; tc = c.get("trained_critic")
                lines.append(f"| {ds} | {model} | {pn} | {pair} | {s0['club_val_bs128']:.3f} / {s1['club_val_bs128']:.3f} | {s0['club_val_bs128']:.3f} vs {s0['club_val_bs512']:.3f} | "
                             f"{s0['train_infonce_loss']:.3f} / {s0['val_infonce_loss']:.3f} | {s0['pair_auc_val']:.3f} | {ci['club']:.3f} / {ci['pair_auc']:.3f} | {cd['club']:.3f} / {cd['pair_auc']:.3f} | "
                             + (f"{tc['club_val_bs128']:.3f} / {tc['pair_auc_val']:.3f}" if tc else "not stored") + " |")
                crit.setdefault((ds, model), []).append(dict(est=np.mean([s0["club_val_bs128"], s1["club_val_bs128"]]), seeds=(s0["club_val_bs128"], s1["club_val_bs128"]),
                                                            auc=s0["pair_auc_val"], ind=ci["club"], dep_auc=cd["pair_auc"]))
    for r in DP:
        ctake(r["dataset"], r["model"], r["points"])
    for r in SY:
        ctake("trifeature_v2", r["run"], r["points"])
    # collapse
    lines.append("\n# Section 16 -- collapse controls at the centroid (mean over seeds): effective rank / mean pairwise cosine / dead dims\n")
    lines.append("| dataset | model | r1 | r2 | u1 | u2 | R | fused |\n|---|---|---|---|---|---|---|---|")
    col = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in DP:
        p = r["points"].get("C") or next(iter(r["points"].values()))
        for h, c in p["collapse"].items():
            col[(r["dataset"], r["model"])][h].append((c["erank"], c["pairwise_cos"], c["dead_dims"]))
    for k, v in sorted(col.items()):
        lines.append(f"| {k[0]} | {k[1]} | " + " | ".join("—" if not v[h] else f"{np.mean([x[0] for x in v[h]]):.1f} / {np.mean([x[1] for x in v[h]]):.2f} / {max(x[2] for x in v[h])}"
                                                    for h in ("r1", "r2", "u1", "u2", "R", "fused")) + " |")
    open(os.path.join(out, "EXP35_tables_dependence_critic_collapse.md"), "w").write("\n".join(lines))
    return rows, crit, col


def objective_tables(EN, out):
    lines = ["# Phase F (section 23) -- raw unweighted objectives of the conditional models vs beta (own vertex vs centroid)\n",
             "| dataset | model | beta | L_R @R / @C | L_U1 @U1 / @C | L_U2 @U2 / @C | rel. impr. U1 / U2 (% per seed) | CLUB_v / CLUB_t @C |", "|---|---|---|---|---|---|---|---|"]
    spec = {}
    by = collections.defaultdict(dict)
    for r in EN:
        by[(r["dataset"], r["model"])][r["seed"]] = {K(o["lam"]): o for o in r["objectives"]}
    for (ds, model), S in sorted(by.items()):
        b = beta_of(model)
        if b is None:
            continue
        cond = all(V["U1"] in O for O in S.values())
        if not cond:
            O = {s: next(iter(o.values())) for s, o in S.items()}
            lines.append(f"| {ds} | {model} | {b} | (pinned) {ms([o['L_R'] for o in O.values()])} | {ms([o['L_U1'] for o in O.values()])} | {ms([o['L_U2'] for o in O.values()])} | — | "
                         f"{ms([o.get('CLUB_v') for o in O.values()])} / {ms([o.get('CLUB_t') for o in O.values()])} |")
            continue
        rel = {k: [100 * (O[CEN][f"L_{k}"] - O[V[k]][f"L_{k}"]) / O[CEN][f"L_{k}"] for O in S.values()] for k in ("U1", "U2")}
        spec[(ds, model)] = dict(beta=b, rel=rel)
        g = lambda k, p: [O[p][k] for O in S.values()]                                          # noqa: E731
        lines.append(f"| {ds} | {model} | {b} | {ms(g('L_R', V['R']))} / {ms(g('L_R', CEN))} | {ms(g('L_U1', V['U1']))} / {ms(g('L_U1', CEN))} | {ms(g('L_U2', V['U2']))} / {ms(g('L_U2', CEN))} | "
                     f"{' '.join(f'{x:+.1f}' for x in rel['U1'])} / {' '.join(f'{x:+.1f}' for x in rel['U2'])} | {ms(g('CLUB_v', CEN))} / {ms(g('CLUB_t', CEN))} |")
    open(os.path.join(out, "EXP35_tables_objectives_vs_beta.md"), "w").write("\n".join(lines))
    return spec


def downstream_tables(DS, out):
    """fixed-representation spans, own-vertex accessibility, consensus quality, incremental information (accuracy)."""
    from collections import defaultdict
    cells = defaultdict(lambda: defaultdict(dict))        # cells[(ds,task,model)][(rep, lamkey)][seed] = (val, test)
    for r in DS:
        for c in r["cells"]:
            rep = "fused" if (c["block"] == "landscape" and c["rep"] == "fixed") else (c["rep"] if c["block"] == "components" else None)
            if rep:
                cells[(r["dataset"], r["task"], r["model"])][(rep, K(c["lam"]))][r["seed"]] = (c["val_acc"], c["test_acc"])
    lines = ["# Phase F -- fixed-representation downstream vs beta (no adaptive read-out). span = max - min of the mean validation curve over the 15 preferences\n",
             "| dataset | task | model | beta | fused val span | fused test @C | u1 @U1 - @C | u2 @U2 - @C | dU1 = (R+u1) - R | dU2 = (R+u2) - R | matched-dim dU1 = (R+u1) - (R+r1) | dR = fused - (u1+u2) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for (ds, t, model), D in sorted(cells.items()):
        b = beta_of(model)
        if b is None:
            continue
        fused = {l: v for (rep, l), v in D.items() if rep == "fused"}
        span = None
        if len(fused) > 2:
            mv = {l: np.mean([x[0] for x in v.values()]) for l, v in fused.items() if l != CEN}
            span = max(mv.values()) - min(mv.values()) if mv else None
        at = lambda rep, l, i=1: np.mean([x[i] for x in D.get((rep, l), {}).values()]) if (rep, l) in D else float("nan")   # noqa: E731
        lc = CEN if (("fused", CEN) in D) else next((l for (rep, l) in D if rep == "fused"), CEN)
        row = dict(span=span, fused_c=at("fused", lc), a_u1=at("u1", V["U1"]) - at("u1", lc), a_u2=at("u2", V["U2"]) - at("u2", lc),
                   dU1=at("R+u1", lc) - at("R_fused", lc), dU2=at("R+u2", lc) - at("R_fused", lc), dU1m=at("R+u1", lc) - at("R+r1", lc),
                   dR=at("fused", lc) - at("u1+u2", lc))
        summ[(ds, t, model)] = dict(beta=b, **row, fused_c_seeds={s: x[1] for s, x in fused.get(lc, {}).items()})
        f = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.2f}"       # noqa: E731
        lines.append(f"| {ds} | {t} | {model} | {b} | {f(span)} | {row['fused_c']:.2f} | {f(row['a_u1'])} | {f(row['a_u2'])} | {f(row['dU1'])} | {f(row['dU2'])} | {f(row['dU1m'])} | {f(row['dR'])} |")
    open(os.path.join(out, "EXP35_tables_downstream_vs_beta.md"), "w").write("\n".join(lines))
    return summ


def decide(gam, vert_cos, rows, crit, col, spec, summ, sched, out):
    lines = ["# Prespecified decision (criteria in the header of analyze35.py)\n", "| dataset | criterion | value | holds |", "|---|---|---|---|"]
    verdict = {}
    for ds, ref in (("mosei_multitask", "V2_exclusive"), ("avmnist", "V2_exclusive")):
        h = {}
        g = gam.get((ds, ref, 0.25)); h["CLUB_NEGLIGIBLE"] = (g is not None and g < 0.05, g); h["CLUB_SUBSTANTIAL"] = (g is not None and g >= 0.20, g)
        rc = rows.get((ds, ref, 0.25, "C"), {})
        lk = (np.mean(rc["p1"]) - np.mean(rc["s1"]), np.mean(rc["p2"]) - np.mean(rc["s2"]), np.mean(rc["c1"]), np.mean(rc["c2"])) if rc else None
        h["LEAKAGE"] = (lk is not None and (max(lk[0], lk[1]) >= 0.30 or max(lk[2], lk[3]) >= 0.50), lk)
        tri = [rows[k] for k in rows if k[0] == "trifeature_v2" and "club0" not in str(k[1]) and k[3] == "C"]
        if rc and tri:
            d_ = np.mean([np.mean(rc["p1"]), np.mean(rc["p2"])]) - np.mean([np.mean(t["p1"] + t["p2"]) for t in tri])
            h["MORE_THAN_TRIF"] = (d_ >= 0.10, d_)
        cr = crit.get((ds, ref), [])
        unrel = any(c["dep_auc"] < 0.80 or c["ind"] >= 0.5 * max(c["est"], 1e-9) or abs(c["seeds"][0] - c["seeds"][1]) > 0.5 * max(abs(c["est"]), 1e-9) for c in cr)
        if rc and cr:
            unrel = unrel or any(c["auc"] < 0.55 for c in cr) and max(np.mean(rc["p1"]), np.mean(rc["p2"])) >= 0.30
        h["CRITIC_UNRELIABLE"] = (unrel, [(round(c["est"], 3), round(c["auc"], 3), round(c["ind"], 3)) for c in cr])
        lb = [(b, np.mean(rows[(ds, f"V2_exclusive_lc{b:g}" if b != 0.25 else ref, b, "C")]["p1"] + rows[(ds, f"V2_exclusive_lc{b:g}" if b != 0.25 else ref, b, "C")]["p2"]))
              for b in BETAS if (ds, f"V2_exclusive_lc{b:g}" if b != 0.25 else ref, b, "C") in rows]
        if len(lb) >= 3:
            rho = spearmanr([x[0] for x in lb], [x[1] for x in lb])[0]; ref_v = dict(lb).get(0.25); b5 = dict(lb).get(5.0)
            h["CLUB_REDUCES"] = (rho <= -0.8 and ref_v is not None and b5 is not None and ref_v - b5 >= 0.10, dict(rho=rho, curve=lb))
        sp = sorted([(v["beta"], v["rel"]) for (d, m), v in spec.items() if d == ds and m.startswith("V2_exclusive")], key=lambda t: t[0])
        if len(sp) >= 3:
            ok = False; info = {}
            for k in ("U1", "U2"):
                means = [np.mean(r[k]) for _, r in sp]; rho = spearmanr([b for b, _ in sp], means)[0]
                pos = any(b > 0.25 and len(r[k]) == 3 and all(x >= 2 for x in r[k]) for b, r in sp)
                info[k] = dict(rho=rho, means=dict(zip([b for b, _ in sp], [round(x, 2) for x in means])))
                ok = ok or (rho >= 0.8 and pos)
            h["SPECIALISES_MORE"] = (ok, info)
        ss = {m: v for (d, t, m), v in summ.items() if d == ds}
        ql, st = False, False
        refq = [v for (d, t, m), v in summ.items() if d == ds and m == ref]
        for (d, t, m), v in summ.items():
            if d != ds or not m.startswith("V2_exclusive") or v["beta"] <= 0.25:
                continue
            r0 = summ.get((d, t, ref))
            if not r0:
                continue
            seeds = set(v["fused_c_seeds"]) & set(r0["fused_c_seeds"])
            if seeds and np.mean([v["fused_c_seeds"][s] - r0["fused_c_seeds"][s] for s in seeds]) <= -1:
                ql = True
            if v["span"] is not None and r0["span"] is not None and v["span"] - r0["span"] >= 1 and (v["a_u1"] > r0["a_u1"] or v["a_u2"] > r0["a_u2"]):
                st = True
        for (d, m), c in col.items():
            if d == ds and m.startswith("V2_exclusive") and beta_of(m) and beta_of(m) > 0.25:
                r0 = col.get((d, ref), {})
                for hh in ("u1", "u2"):
                    if c[hh] and r0.get(hh) and np.mean([x[0] for x in c[hh]]) <= 0.7 * np.mean([x[0] for x in r0[hh]]) or any(x[2] > 0 for x in c.get(hh, [])):
                        ql = True
        h["QUALITY_LOSS"] = (ql, None); h["STEERING_IMPROVES"] = (st and not ql, None)
        vc = vert_cos.get((ds, ref)); h["VERTEX_ISSUE"] = (vc is not None and vc <= -0.3, vc)
        sh = (sched or {}).get(ds, {}).get("per_epoch", [{}])[-1]
        u = min(sh.get("u1_vertex_share_of_u1_adapter_signal", 1), sh.get("u2_vertex_share_of_u2_adapter_signal", 1)) if sh else None
        h["SIGNAL_SHORTAGE"] = (u is not None and u < 0.10, u)
        for k, (v, val) in h.items():
            lines.append(f"| {ds} | {k} | {json.dumps(val, default=lambda o: round(float(o), 3)) if val is not None else ''} | {'YES' if v else 'no'} |")
        H = {k: v for k, (v, _) in h.items()}
        cases = [c for c, cond in (("A", H.get("CLUB_NEGLIGIBLE") and H.get("LEAKAGE") and H.get("CLUB_REDUCES") and (H.get("SPECIALISES_MORE") or H.get("STEERING_IMPROVES")) and not H.get("QUALITY_LOSS")),
                                   ("B", H.get("CLUB_SUBSTANTIAL") and not H.get("LEAKAGE") and not H.get("SPECIALISES_MORE")),
                                   ("C", H.get("CLUB_REDUCES") and not H.get("SPECIALISES_MORE") and not H.get("STEERING_IMPROVES")),
                                   ("D", (H.get("SPECIALISES_MORE") or H.get("STEERING_IMPROVES")) and H.get("QUALITY_LOSS")),
                                   ("E", H.get("CRITIC_UNRELIABLE")), ("F", H.get("VERTEX_ISSUE"))) if cond]
        verdict[ds] = cases
        lines.append(f"| {ds} | **cases** | {', '.join(cases) or 'none of A-F'} (G is judged with Exp34's recovery in the report) | |")
    open(os.path.join(out, "EXP35_tables_decision.md"), "w").write("\n".join(lines))
    return verdict


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "summary"); os.makedirs(out, exist_ok=True)
    CG, DP, SY = load(os.path.join(a.root, "clubgrad")), load(os.path.join(a.root, "dep")), load(os.path.join(a.root, "synth"))
    EN, DS = load(os.path.join(a.root, "encoder")), load(os.path.join(a.root, "downstream"))
    sf = next(iter(glob.glob(os.path.join(a.root, "**", "vertex_signal_schedule.json"), recursive=True)), None)
    sched = json.load(open(sf)) if sf else None
    print(f"clubgrad {len(CG)} dep {len(DP)} synth {len(SY)} encoder {len(EN)} downstream {len(DS)} schedule {'yes' if sched else 'no'}")
    gam, vc = gradient_tables(CG, out) if CG else ({}, {})
    rows, crit, col = dependence_tables(DP, SY, out) if (DP or SY) else ({}, {}, {})
    spec = objective_tables(EN, out) if EN else {}
    summ = downstream_tables(DS, out) if DS else {}
    print(decide(gam, vc, rows, crit, col, spec, summ, sched, out))
    print("->", out)


if __name__ == "__main__":
    main()
