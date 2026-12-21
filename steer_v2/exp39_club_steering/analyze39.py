"""Experiment 39 -- analysis (MOSEI multitask + UR-FUNNY). Reads <root>/{downstream,obj,dep,critic} and the runs' train_log.json;
writes <root>/summary/EXP39_tables.md. Rules = EXP39_PROTOCOL.md (prespecified 2026-12-20). Final weights; test split at
validation-selected points; mean over 3 seeds; "consistent" = same sign in >= 2/3 seeds. Missing runs are reported, not imputed.
    python3 steer_v2/exp39_club_steering/analyze39.py --root <exp39 dir> --ckpt <exp39 checkpoints dir>
"""
import argparse
import collections
import glob
import json
import os

import numpy as np

ARMS = ["A", "B", "G", "P", "NB", "E", "E0", "F01", "F05", "K", "FK", "X"]
M = {a: f"V2_e39{a}" for a in ARMS}
STEM = {"A": "exclusive_pref_lc0.25", "B": "exclusive_pref_lc0", "G": "exclusive_pref_lc0.25", "P": "exclusive_pref_lc0.75",
        "NB": "exclusive_pref_lc0.25", "E": "exclusive_pref_lc0.25", "E0": "exclusive_pref_lc0.25", "F01": "exclusive_pref_lc0.25",
        "F05": "exclusive_pref_lc0.25", "K": "exclusive_pref_lc0.25", "FK": "exclusive_pref_lc0.25", "X": "fixedC_lc0.25"}
SNAP30 = {"mosei_multitask": "e060", "humor": "e030"}
K = lambda l: tuple(round(float(x), 3) for x in l)                                         # noqa: E731
V = {"R": K((1, 0, 0)), "U1": K((0, 1, 0)), "U2": K((0, 0, 1))}
CEN = K((1 / 3, 1 / 3, 1 / 3))


def mean(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else float("nan")


def fm(x, d=2, sign=False):
    return "—" if x is None or not np.isfinite(x) else (f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def consistent(vals, pred):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return bool(v) and pred(np.mean(v)) and sum(pred(x) for x in v) >= min(2, len(v))


def downstream(root):
    """per (ds, task, model): per seed dict(valsel_test, fused_c, span, uk own - C, Rfused @C / @R)."""
    out = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(root, "downstream", "*.json")):
        r = json.load(open(f))
        cells = collections.defaultdict(dict)
        for c in r.get("cells", []):
            rep = "fused" if (c["block"] == "landscape" and c["rep"] == "fixed") else (c["rep"] if c["block"] == "components" else None)
            if rep:
                cells[rep][K(c["lam"])] = (c["val_acc"] / 100, c["test_acc"] / 100)   # stored in %
        if "fused" not in cells:
            continue
        fu = cells["fused"]
        sel = max(fu, key=lambda l: fu[l][0])
        lc = CEN if CEN in fu else min(fu, key=lambda l: sum((a - 1 / 3) ** 2 for a in l))
        g = lambda rep, l: cells.get(rep, {}).get(l, (np.nan, np.nan))[1]                    # noqa: E731
        vals = [v[0] for l, v in fu.items()]
        out[(r["dataset"], r["task"], r["model"])][r["seed"]] = dict(
            valsel=fu[sel][1], fused_c=fu[lc][1], span_val=max(vals) - min(vals), max_val=max(vals), min_val=min(vals),
            u1=g("u1", V["U1"]) - g("u1", lc), u2=g("u2", V["U2"]) - g("u2", lc), R=g("R_fused", V["R"]) - g("R_fused", lc),
            Rc=g("R_fused", lc), u1c=g("u1", lc), u2c=g("u2", lc))
    return out


def objectives(root):
    """per (ds, model): per seed {lam: {L_R, L_U1, L_U2}}."""
    out = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(root, "obj", "*.json")):
        r = json.load(open(f))
        out[(r["dataset"], r["model"])][r["seed"]] = {K(map(float, k.split(","))): v for k, v in r["objectives"].items()}
    return out


def dependence(root):
    out = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(root, "dep", "*.json")):
        r = json.load(open(f)); p = r["points"].get("C") or next(iter(r["points"].values()))
        P, col = p["pairs"], p["collapse"]
        out[(r["dataset"], r["model"])][r["seed"]] = dict(
            erank_u1=col["u1"]["erank"], erank_u2=col["u2"]["erank"], dead_u1=col["u1"]["dead_dims"], dead_u2=col["u2"]["dead_dims"],
            r2_1=P["r1~u1"]["r1<-u1"]["ridge_r2"], r2_2=P["r2~u2"]["r2<-u2"]["ridge_r2"], cka1=P["r1~u1"]["lin_cka"], cka2=P["r2~u2"]["lin_cka"],
            hz1=P["r1~u1"]["hsic"]["z"], hz2=P["r2~u2"]["hsic"]["z"], erank_r1=col["r1"]["erank"], erank_r2=col["r2"]["erank"])
    return out


def critic(root):
    """per (ds, model incl. @snapshot): per seed dict(auc_orig, infonce_orig, auc_fresh, cos_refit_U1 / U2) (mean over modalities)."""
    out = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(root, "critic", "*.json")):
        r = json.load(open(f)); name = os.path.basename(f)[:-5]
        ds, model, s = name.split("__")[0], name.split("__")[1], int(name.split("__")[2][1:])
        a_, i_, fr, cs = [], [], [], {"U1": [], "U2": []}
        for mod, d in r["modalities"].items():
            A0 = d["pooled"]["A_then_B"][0]; a_.append(A0["pair_auc"]); i_.append(A0["val_infonce"])
            fr.append(d["pooled"]["C_fresh"][-1]["pair_auc"])
            for g in ("U1", "U2"):
                cs[g] += [x["C_conv"]["cos_A"] for x in d.get("gradients", {}).get(g, {}).values() if isinstance(x, dict) and "C_conv" in x and x["C_conv"].get("cos_A") is not None]
        out[(ds, model)][s] = dict(auc_orig=mean(a_), infonce_orig=mean(i_), auc_fresh=mean(fr), cos_U1=float(np.median(cs["U1"])) if cs["U1"] else np.nan,
                                   cos_U2=float(np.median(cs["U2"])) if cs["U2"] else np.nan)
    return out


def logs(ck):
    out = collections.defaultdict(dict)
    for ds in ("mosei_multitask", "humor"):
        for a in ARMS:
            for s in (42, 43, 44):
                f = os.path.join(ck, ds, f"steerv2_{STEM[a]}_e39{a}_seed{s}", "train_log.json")
                if not os.path.exists(f):
                    continue
                L = json.load(open(f)); tail = L[int(0.8 * len(L)):]
                g = lambda k: mean([r.get(k, np.nan) for r in tail])                       # noqa: E731
                out[(ds, a)][s] = dict(minutes=L[-1]["minutes"], beta1=g("beta_eff_1"), beta2=g("beta_eff_2"), rad1=g("ratio_ad_1"), rad2=g("ratio_ad_2"),
                                       upd1=g("upd_ratio_ad_1"), upd2=g("upd_ratio_ad_2"), rbase1=g("ratio_base_1"), rbase2=g("ratio_base_2"),
                                       epochs=len(L))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--ckpt", required=True); a = ap.parse_args()
    DS, OB, DP, CR, LG = downstream(a.root), objectives(a.root), dependence(a.root), critic(a.root), logs(a.ckpt)
    lines = ["# Experiment 39 -- tables (MOSEI multitask, UR-FUNNY). Final weights; test at validation-selected preference; mean over seeds", ""]
    datasets = ("mosei_multitask", "humor")
    tasks = {d: sorted({t for (dd, t, m) in DS if dd == d}) for d in datasets}
    # ---- downstream
    for d in datasets:
        lines += [f"## {d} -- downstream (fixed fused representation; n seeds in brackets)", "",
                  "| arm | " + " | ".join(f"{t} val-sel / @C" for t in tasks[d]) + " | mean val-sel | span (val) | u1 @U1-C | u2 @U2-C | R̂ @R-C | R̂ @C |",
                  "|---|" + "---|" * (len(tasks[d]) + 6)]
        for arm, mdl in list(M.items()) + [("V2_exclusive (V1 ann.)", "V2_exclusive"), ("V2_matched", "V2_matched")]:
            row, vs = [], []
            agg = collections.defaultdict(list)
            for t in tasks[d]:
                S = DS.get((d, t, mdl), {})
                if not S:
                    row.append("—"); continue
                v = mean([x["valsel"] for x in S.values()]); vs.append(v)
                row.append(f"{100 * v:.2f} / {100 * mean([x['fused_c'] for x in S.values()]):.2f} ({len(S)})")
                for k in ("span_val", "u1", "u2", "R", "Rc"):
                    agg[k] += [x[k] for x in S.values()]
            lines.append(f"| {arm} | " + " | ".join(row) + f" | {fm(100 * mean(vs)) if vs else '—'} | {fm(100 * mean(agg['span_val']))} | {fm(100 * mean(agg['u1']), sign=True)} | "
                         f"{fm(100 * mean(agg['u2']), sign=True)} | {fm(100 * mean(agg['R']), sign=True)} | {fm(100 * mean(agg['Rc']))} |")
        lines.append("")
    # ---- raw objectives
    lines += ["## Raw unweighted SSL objectives (held-out views): relative improvement at the own vertex vs the centroid, % (per seed) and monotonicity", "",
              "| dataset | arm | L_R @R vs C | L_U1 @U1 vs C | L_U2 @U2 vs C | monotone R / U1 / U2 (seeds) |", "|---|---|---|---|---|---|"]
    resp = {}
    for d in datasets:
        for arm, mdl in M.items():
            S = OB.get((d, mdl), {})
            if not S or arm == "X":
                continue
            rel, mono = {}, {}
            for f, key in (("R", "L_R"), ("U1", "L_U1"), ("U2", "L_U2")):
                rel[f] = [100 * (O[CEN][key] - O[V[f]][key]) / O[CEN][key] for O in S.values() if CEN in O and V[f] in O]
                oth = [g for g in V if g != f]
                mono[f] = sum(1 for O in S.values() if O[V[f]][key] < O[CEN][key] < min(O[V[g]][key] for g in oth))
            resp[(d, arm)] = rel
            lines.append(f"| {d} | {arm} | " + " | ".join(" ".join(f"{x:+.1f}" for x in rel[f]) for f in ("R", "U1", "U2")) +
                         f" | {mono['R']}/{len(S)} {mono['U1']}/{len(S)} {mono['U2']}/{len(S)} |")
    # specialist gap (B2 matched specialists)
    lines += ["", "Specialist gap closed (own-vertex improvement / specialist improvement over the matched centroid), mean over seeds:", ""]
    for d in datasets:
        for f, key, sp in (("U1", "L_U1", "B2_matched_U1"), ("U2", "L_U2", "B2_matched_U2"), ("R", "L_R", "B2_matched_R")):
            Ssp, Sc = OB.get((d, sp), {}), OB.get((d, "V2_matched"), {})
            if not Ssp or not Sc:
                continue
            gap = mean([next(iter(Sc[s].values()))[key] - next(iter(Ssp[s].values()))[key] for s in Ssp if s in Sc])
            parts = []
            for arm in ARMS:
                S = OB.get((d, M[arm]), {})
                if S and arm != "X":
                    parts.append(f"{arm} {mean([O[CEN][key] - O[V[f]][key] for O in S.values()]) / gap:+.2f}" if gap else f"{arm} n/a")
            lines.append(f"- {d} {f}: specialist gap {gap:+.4f}; closed: " + ", ".join(parts))
    # ---- dependence / collapse / logs / critic
    lines += ["", "## Head dependence and collapse at the centroid (test; mean over seeds)", "",
              "| dataset | arm | ridge R² r1<-u1 / r2<-u2 | linCKA r1~u1 / r2~u2 | HSIC z 1 / 2 | erank u1 / u2 | dead u1 / u2 (max) | erank r1 / r2 |", "|---|---|---|---|---|---|---|---|"]
    for d in datasets:
        for arm, mdl in M.items():
            S = DP.get((d, mdl), {})
            if not S:
                continue
            g = lambda k: mean([x[k] for x in S.values()])                                     # noqa: E731
            lines.append(f"| {d} | {arm} | {g('r2_1'):.2f} / {g('r2_2'):.2f} | {g('cka1'):.2f} / {g('cka2'):.2f} | {g('hz1'):.0f} / {g('hz2'):.0f} | "
                         f"{g('erank_u1'):.1f} / {g('erank_u2'):.1f} | {max(x['dead_u1'] for x in S.values())} / {max(x['dead_u2'] for x in S.values())} | {g('erank_r1'):.1f} / {g('erank_r2'):.1f} |")
    lines += ["", "## Training-time CLUB control (last 20 % of epochs, mean over seeds) and wall time", "",
              "| dataset | arm | beta_eff 1 / 2 | raw CLUB/SSL on U adapters 1 / 2 | AdamW-preconditioned 1 / 2 | base ratio 1 / 2 | minutes |", "|---|---|---|---|---|---|---|"]
    for d in datasets:
        for arm in ARMS:
            S = LG.get((d, arm), {})
            if not S:
                continue
            g = lambda k: mean([x[k] for x in S.values()])                                     # noqa: E731
            lines.append(f"| {d} | {arm} | {fm(g('beta1'), 4)} / {fm(g('beta2'), 4)} | {fm(g('rad1'), 3)} / {fm(g('rad2'), 3)} | {fm(g('upd1'), 3)} / {fm(g('upd2'), 3)} | "
                         f"{fm(g('rbase1'), 3)} / {fm(g('rbase2'), 3)} | {g('minutes'):.0f} |")
    lines += ["", "## Critic reliability (online trained critic as saved; refit = converged fresh critic)", "",
              "| dataset | arm | checkpoint | paired-vs-shuffled AUC online | InfoNCE online | AUC refit | cos(online, refit CLUB grad) U1 / U2 |", "|---|---|---|---|---|---|---|"]
    for d in datasets:
        for arm in ARMS:
            for ck in (M[arm], f"{M[arm]}@{SNAP30[d]}"):
                S = CR.get((d, ck), {})
                if not S:
                    continue
                g = lambda k: mean([x[k] for x in S.values()])                                 # noqa: E731
                lines.append(f"| {d} | {arm} | {'final' if '@' not in ck else ck.split('@')[1]} | {g('auc_orig'):.3f} | {g('infonce_orig'):.3f} | {g('auc_fresh'):.3f} | "
                             f"{fm(g('cos_U1'), 2)} / {fm(g('cos_U2'), 2)} |")
    # ---- prespecified rules
    lines += ["", "# Prespecified readings (EXP39_PROTOCOL.md)", ""]

    def task_vals(d, arm, key):
        return {t: [x[key] for x in DS.get((d, t, M[arm]), {}).values()] for t in tasks[d]}
    for d in datasets:
        lines.append(f"## {d}")
        have = lambda arm: any(DS.get((d, t, M[arm])) for t in tasks[d])                     # noqa: E731
        # rule 1 shared degradation
        Rc = {arm: mean([x["Rc"] for t in tasks[d] for x in DS.get((d, t, M[arm]), {}).values()]) for arm in ARMS}
        gapAB = 100 * (Rc["B"] - Rc["A"])
        deg = gapAB > 1.0
        nb_rec = (100 * (Rc["NB"] - Rc["A"]) / gapAB) if deg and gapAB else float("nan")
        lines.append(f"- Rule 1 (shared): R̂@C B {100 * Rc['B']:.2f} vs A {100 * Rc['A']:.2f} -> {'DEGRADED' if deg else 'not degraded'} (gap {gapAB:+.2f} pp)"
                     + (f"; NB recovers {nb_rec:.0f} % -> {'PROTECTS' if nb_rec >= 50 else 'does not protect'}" if deg else ""))
        # rule 2 weighting: P vs G (same budget), A vs G (same beta)
        def spec(arm):
            r = resp.get((d, arm), {})
            return {f: r.get(f, []) for f in ("U1", "U2")}
        for x, y, lab in (("P", "G", "same budget"), ("A", "G", "same beta")):
            sx, sy = spec(x), spec(y)
            dd = {f: [a_ - b_ for a_, b_ in zip(sx[f], sy[f])] for f in ("U1", "U2")}
            dsu = {f: mean([v["u1" if f == "U1" else "u2"] for t in tasks[d] for v in DS.get((d, t, M[x]), {}).values()]) -
                      mean([v["u1" if f == "U1" else "u2"] for t in tasks[d] for v in DS.get((d, t, M[y]), {}).values()]) for f in ("U1", "U2")}
            cdrop = 100 * (mean([v for vv in task_vals(d, y, "fused_c").values() for v in vv]) - mean([v for vv in task_vals(d, x, "fused_c").values() for v in vv]))
            better = all(consistent(dd[f], lambda z: z > 0) for f in ("U1", "U2")) and all(dsu[f] > 0 for f in ("U1", "U2")) and cdrop <= 1.0
            lines.append(f"- Rule 2 ({x} vs {y}, {lab}): raw-objective own-C diff U1 {fm(mean(dd['U1']), 1, True)} U2 {fm(mean(dd['U2']), 1, True)} (%), "
                         f"u_k downstream own-C diff U1 {fm(100 * dsu['U1'], 2, True)} U2 {fm(100 * dsu['U2'], 2, True)} pp, centroid drop {cdrop:+.2f} pp -> "
                         f"{'PREFERENCE WEIGHTING BETTER' if better else 'not better'}")
        # rule 3 progressive E vs A; rule 6 critic
        def valsel(arm):
            return mean([v for vv in task_vals(d, arm, "valsel").values() for v in vv])
        for x, y, nm in (("E", "A", "Rule 3 progressive"), ("E", "E0", "Rule 4 warm-up (downstream part)"), ("K", "A", "Rule 6 critic-only"), ("FK", "F05", "Rule 6 critic under cap"),
                         ("F01", "E", "Rule 5 cap 0.1 vs uncapped"), ("F05", "E", "Rule 5 cap 0.5 vs uncapped"), ("NB", "A", "backbone protection")):
            if not (have(x) and have(y)):
                lines.append(f"- {nm}: {x} vs {y}: MISSING downstream ({'x' if not have(x) else 'y'})"); continue
            dv = 100 * (valsel(x) - valsel(y))
            sx, sy = spec(x), spec(y)
            ds_ = {f: mean(sx[f]) - mean(sy[f]) for f in ("U1", "U2")}
            lines.append(f"- {nm}: {x} vs {y}: val-selected test {dv:+.2f} pp; raw own-C diff U1 {fm(ds_['U1'], 1, True)} U2 {fm(ds_['U2'], 1, True)} % -> "
                         f"{'PREFERABLE' if dv >= 0.5 or all(v > 0 for v in ds_.values()) else 'not preferable'}")
        # rule 4 critic reliability at 30 % and final
        for ck in ("", f"@{SNAP30[d]}"):
            e, e0 = CR.get((d, M["E"] + ck), {}), CR.get((d, M["E0"] + ck), {})
            if e and e0:
                da = [e[s]["auc_orig"] - e0[s]["auc_orig"] for s in e if s in e0]
                dc = [np.nanmean([e[s]["cos_U1"], e[s]["cos_U2"]]) - np.nanmean([e0[s]["cos_U1"], e0[s]["cos_U2"]]) for s in e if s in e0]
                lines.append(f"- Rule 4 critic ({'final' if not ck else ck[1:]}): E - E0 online AUC {fm(mean(da), 3, True)}, refit agreement {fm(mean(dc), 2, True)} -> "
                             f"{'warm-up helps' if consistent(da, lambda z: z > 0) and consistent(dc, lambda z: z > 0) else 'no consistent help'}")
        # rule 5 collapse
        Bdp = DP.get((d, M["B"]), {})
        eB = (mean([x["erank_u1"] for x in Bdp.values()]), mean([x["erank_u2"] for x in Bdp.values()]))
        coll = []
        for arm in ARMS:
            S = DP.get((d, M[arm]), {})
            if S and (mean([x["erank_u1"] for x in S.values()]) < 0.5 * eB[0] or mean([x["erank_u2"] for x in S.values()]) < 0.5 * eB[1]):
                coll.append(arm)
        lines.append(f"- Rule 5 collapse (erank < 50 % of B {eB[0]:.1f} / {eB[1]:.1f}): {coll or 'none'}")
        # rule 7 objective response
        for arm in ARMS:
            if (d, arm) in resp:
                r = resp[(d, arm)]
                ok = {f: consistent(r[f], lambda z: z > 0) for f in ("R", "U1", "U2")}
                lines.append(f"- Rule 7 {arm}: own objective improves at own vertex R {ok['R']} U1 {ok['U1']} U2 {ok['U2']}")
        # rule 8 spans; rule 9 F05 vs X; rule 10 competitive
        for arm in ARMS:
            if not have(arm) or arm in ("B",):
                continue
            sp = 100 * (mean([v for vv in task_vals(d, arm, "span_val").values() for v in vv]) - mean([v for vv in task_vals(d, "B", "span_val").values() for v in vv]))
            mx = 100 * (mean([v for vv in task_vals(d, arm, "max_val").values() for v in vv]) - mean([v for vv in task_vals(d, "B", "max_val").values() for v in vv]))
            comp = all(100 * (mean(task_vals(d, arm, "valsel")[t]) - mean(task_vals(d, "B", "valsel")[t])) >= -1.0 for t in tasks[d] if task_vals(d, arm, "valsel")[t])
            lines.append(f"- {arm}: span vs B {sp:+.2f} pp, max vs B {mx:+.2f} pp -> {'span from degradation' if sp > 0 and mx < 0 else 'ok'}; "
                         f"Rule 10 competitive (every task within 1 pp of B): {comp}")
        if have("F05") and have("X"):
            sx = DS
            f05 = {f: mean([v["u1" if f == "U1" else "u2"] for t in tasks[d] for v in DS.get((d, t, M["F05"]), {}).values()]) for f in ("U1", "U2")}
            xsd = {f: np.std([v["u1c" if f == "U1" else "u2c"] for t in tasks[d] for v in DS.get((d, t, M["X"]), {}).values()], ddof=1) for f in ("U1", "U2")}
            lines.append(f"- Rule 9 F05 vs X: F05 u own-C U1 {100 * f05['U1']:+.2f} U2 {100 * f05['U2']:+.2f} pp vs X seed SD {100 * xsd['U1']:.2f} / {100 * xsd['U2']:.2f} -> "
                         f"{'controllability credited' if all(f05[f] > xsd[f] for f in f05) else 'not credited'}")
        lines.append("")
    os.makedirs(os.path.join(a.root, "summary"), exist_ok=True)
    fp = os.path.join(a.root, "summary", "EXP39_tables.md"); open(fp, "w").write("\n".join(lines) + "\n"); print("->", fp)


if __name__ == "__main__":
    main()
